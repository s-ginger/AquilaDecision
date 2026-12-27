import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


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
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
        )

        config = self.encoder.config

        if hasattr(config, "text_config"):
            hidden_dim = config.text_config.hidden_size
        else:
            hidden_dim = config.hidden_size

        self.state_head = ProjectionHead(hidden_dim, embedding_dim)

        self.action_head = ProjectionHead(hidden_dim, embedding_dim)

        self.logit_scale = nn.Parameter(torch.tensor(1 / 0.07).log())

        self.freeze_encoder = freeze_encoder

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

            self.encoder.eval()

    def encode(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        hidden = outputs.last_hidden_state

        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)

        pooled = (hidden * mask).sum(dim=1)

        pooled = pooled / mask.sum(dim=1).clamp(min=1)

        return pooled

    def encode_state(self, input_ids, attention_mask):
        if self.freeze_encoder:
            with torch.no_grad():
                hidden = self.encode(input_ids, attention_mask)
        else:
            hidden = self.encode(input_ids, attention_mask)

        return self.state_head(hidden)

    def encode_actions(self, input_ids, attention_mask):
        if self.freeze_encoder:
            with torch.no_grad():
                hidden = self.encode(input_ids, attention_mask)
        else:
            hidden = self.encode(input_ids, attention_mask)

        return self.action_head(hidden)

    def forward(
        self,
        state_ids,
        state_mask,
        action_ids,
        action_mask,
    ):

        state_emb = self.encode_state(state_ids, state_mask)

        action_emb = self.encode_actions(action_ids, action_mask)

        scale = self.logit_scale.exp().clamp(max=100)

        logits = scale * (state_emb @ action_emb.T)

        return logits


def contrastive_loss(logits):
    batch_size = logits.shape[0]

    labels = torch.arange(
        batch_size,
        device=logits.device,
    )

    loss_sa = F.cross_entropy(logits, labels)

    loss_as = F.cross_entropy(logits.T, labels)

    return (loss_sa + loss_as) / 2
