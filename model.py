import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from batch import prepare_action_batch


class ProjectionHead(nn.Module):
    def __init__(self, hidden_dim, embedding_dim):
        super().__init__()

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, x):
        x = x.to(self.head[0].weight.dtype)
        return F.normalize(self.head(x), dim=-1)


class DecisionModel(nn.Module):
    def __init__(
        self,
        model_name="Qwen/Qwen3.5-0.8B",
        embedding_dim=1024,
        freeze_encoder=True,
        pooling="last",
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
        )

        config = self.encoder.config

        if hasattr(config, "text_config"):
            hidden_dim = config.text_config.hidden_size
        else:
            hidden_dim = config.hidden_size

        self.state_head = ProjectionHead(hidden_dim, embedding_dim)

        self.action_head = ProjectionHead(hidden_dim, embedding_dim)

        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

        self.freeze_encoder = freeze_encoder
        self.pooling = pooling

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

            self.encoder.eval()

    def train(self, mode=True):
        super().train(mode)

        if self.freeze_encoder:
            self.encoder.eval()

        return self

    def encode(self, inputs):
        outputs = self.encoder(
            **inputs,
            return_dict=True,
        )

        hidden = outputs.last_hidden_state
        mask = inputs["attention_mask"]

        return self.pool(hidden, mask)

    def pool(self, hidden, attention_mask):
        if self.pooling == "last":
            indices = attention_mask.sum(dim=1) - 1

            batch_indices = torch.arange(
                hidden.size(0),
                device=hidden.device,
            )

            return hidden[batch_indices, indices]

        if self.pooling == "mean":
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)

            return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        raise ValueError(f"Unknown pooling: {self.pooling}")

    def encode_state(self, inputs):
        if self.freeze_encoder:
            with torch.no_grad():
                hidden = self.encode(inputs)
        else:
            hidden = self.encode(inputs)

        return self.state_head(hidden)

    def encode_action(self, inputs):
        if self.freeze_encoder:
            with torch.no_grad():
                hidden = self.encode(inputs)
        else:
            hidden = self.encode(inputs)

        return self.action_head(hidden)

    def get_scale(self):
        return self.logit_scale.clamp(max=math.log(100)).exp()

    def forward(self, state_inputs, action_inputs):
        state_emb = self.encode_state(state_inputs)
        action_emb = self.encode_action(action_inputs)

        if state_emb.shape != action_emb.shape:
            raise ValueError(
                f"Embedding shapes must match: "
                f"{state_emb.shape} != {action_emb.shape}"
            )

        scores = (state_emb * action_emb).sum(dim=-1)

        return scores * self.get_scale()

    def decide(self, state_inputs, questions, tokenizer):
        results = {}

        state_emb = self.encode_state(state_inputs)

        for name, question in questions.items():
            q_type = question["type"]
            instructions = question["instructions"]

            if q_type == "noul":
                criteria = {
                    "yes": "YES",
                    "no": "NO",
                }

            elif q_type == "choice":
                criteria = question["criteria"]

            elif q_type == "score":
                criteria = {
                    str(i): value for i, value in enumerate(question["criteria"])
                }

            else:
                raise ValueError(f"Unknown question type: {q_type}")

            keys = list(criteria.keys())

            texts = [
                f"Question: {instructions}\nOption: {key}\nDescription: {criteria[key]}"
                for key in keys
            ]

            candidate_inputs = prepare_action_batch(
                tokenizer,
                texts,
            )

            candidate_inputs = {
                k: v.to(state_emb.device) for k, v in candidate_inputs.items()
            }

            action_emb = self.encode_action(candidate_inputs)

            logits = self.get_scale() * (state_emb @ action_emb.T)

            probs = F.softmax(logits.float(), dim=-1)

            if q_type == "noul":
                results[name] = {
                    "answer": probs[:, 0] > 0.5,
                    "probability": probs[:, 0],
                }

            elif q_type == "choice":
                idx = probs.argmax(dim=-1)

                results[name] = {
                    "choice": [keys[i] for i in idx.tolist()],
                    "probabilities": probs,
                }

            elif q_type == "score":
                values = torch.arange(
                    len(keys),
                    device=probs.device,
                    dtype=probs.dtype,
                )

                results[name] = {
                    "score": (probs * values).sum(-1),
                    "probabilities": probs,
                }

        return results


def contrastive_loss(logits):
    assert logits.ndim == 2
    assert logits.shape[0] == logits.shape[1]

    labels = torch.arange(
        logits.size(0),
        device=logits.device,
    )

    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def candidate_loss(model, batch, device):
    state_inputs = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch["state_inputs"].items()
    }

    action_inputs = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch["action_inputs"].items()
    }

    targets = batch["targets"].to(device)
    candidate_counts = batch["candidate_counts"]

    state_emb = model.encode_state(state_inputs)
    action_emb = model.encode_action(action_inputs)

    scale = model.get_scale()

    scores = (state_emb * action_emb).sum(dim=-1) * scale

    losses = []
    offset = 0

    for count, target in zip(candidate_counts, targets):
        candidate_scores = scores[offset : offset + count]

        losses.append(
            F.cross_entropy(
                candidate_scores.unsqueeze(0),
                target.unsqueeze(0),
            )
        )

        offset += count

    return torch.stack(losses).mean()
