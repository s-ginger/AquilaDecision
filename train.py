import argparse
from pathlib import Path

from transformers import AutoTokenizer
from data import DecisionDataset
from model import DecisionModel, contrastive_loss
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from safetensors.torch import save_model
from argparse import ArgumentParser

parser = ArgumentParser()

parser.add_argument(
    "--epochs",
    type=int,
    default=10,
    help="epochs count",
)

parser.add_argument(
    "--model_name",
    type=str,
    default="Qwen/Qwen3.5-0.8B",
    help="encoder name from hugging face",
)

parser.add_argument(
    "--device",
    type=str,
    default="cuda:0" if torch.cuda.is_available() else "cpu",
    help="device name",
)

parser.add_argument(
    "--freeze_encoder",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="freeze encoder or not",
)

parser.add_argument(
    "--save_path",
    type=str,
    default="./",
    help="path to save model",
)

args = parser.parse_args()

args = parser.parse_args()

device = args.device
save_path = Path(args.save_path) / Path("model.safetensors")
model_name = args.model_name
freeze_encoder = args.freeze_encoder
epochs = args.epochs

example_data = [
    {"state": "Password field is empty", "action": "Enter password"},
    {"state": "User is logged in", "action": "Open dashboard"},
    {"state": "Dashboard is open", "action": "Click settings"},
    {"state": "Settings page is open", "action": "Change user preferences"},
    {"state": "File is selected", "action": "Upload file"},
]

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = DecisionModel(model_name, freeze_encoder=freeze_encoder).to(device)

dataset = DecisionDataset(example_data, tokenizer)

dataloader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    drop_last=True,
)

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=0.01
)

for epoch in range(epochs):
    model.train()

    if model.freeze_encoder:
        model.encoder.eval()

    total_loss = 0

    for batch in dataloader:
        state_ids = batch["state_ids"].to(device)
        state_mask = batch["state_mask"].to(device)

        action_ids = batch["action_ids"].to(device)
        action_mask = batch["action_mask"].to(device)

        logits = model(state_ids, state_mask, action_ids, action_mask)

        loss = contrastive_loss(logits)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)

    print(f"Epoch {epoch + 1}/{epochs} | Loss: {avg_loss:.4f}")


save_model(model, str(save_path))
