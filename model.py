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
            dtype=torch.bfloat16,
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

    def encode(self, inputs):
        outputs = self.encoder(
             **inputs,
            output_hidden_state=True,
        )

        hidden = outputs.last_hidden_state

        mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)

        pooled = (hidden * mask).sum(dim=1)

        pooled = pooled / mask.sum(dim=1).clamp(min=1)

        return pooled

    def encode_state(self, state_inputs):
        if self.freeze_encoder:
            with torch.no_grad():
                hidden = self.encode(state_inputs)
        else:
            hidden = self.encode(state_inputs)

        return self.state_head(hidden)

    def encode_action(self, action_inputs):
        if self.freeze_encoder:
            with torch.no_grad():
                hidden = self.encode(action_inputs)
        else:
            hidden = self.encode(action_inputs)

        return self.action_head(hidden)

    def forward(self, state_inputs, action_inputs):
        state_emb = self.encode_state(state_inputs)
        action_emb = self.encode_action(action_inputs)

        scale = self.logit_scale.exp()

        return scale * (state_emb @ action_emb.T)

def contrastive_loss(logits):
    batch_size = logits.shape[0]

    labels = torch.arange(
        batch_size,
        device=logits.device,
    )

    loss_sa = F.cross_entropy(logits, labels)
    loss_as = F.cross_entropy(logits.T, labels)

    return (loss_sa + loss_as) / 2
