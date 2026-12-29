import argparse
from pathlib import Path
from transformers import AutoProcessor, AutoTokenizer
from batch import prepare_action_batch, prepare_state_batch
from data import DecisionDataset
from model import DecisionModel, contrastive_loss
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from safetensors.torch import save_model
from argparse import ArgumentParser
from PIL import Image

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
    {
        "state": "Password field is empty",
        "action": "Enter password",
        "image": None,
    },
    {
        "state": "User is logged in",
        "action": "Open dashboard",
        "image": None,
    },
    {
        "state": "Is blue box?",
        "action": "Yes",
        "image": Image.open("example_data/blue.jpg").convert("RGB"),
    },
    {
        "state": "Is red box?",
        "action": "Not",
        "image": Image.open("example_data/blue.jpg").convert("RGB"),
    },
    {
        "state": "Is red box?",
        "action": "Yes",
        "image": Image.open("example_data/red.jpg").convert("RGB"),
    },
    {
        "state": "Is blue box?",
        "action": "Yes",
        "image": Image.open("example_data/red.jpg").convert("RGB"),
    },
    {
        "state": "Is it box?",
        "action": "Yes",
        "image": Image.open("example_data/red.jpg").convert("RGB"),
    },
    {
        "state": "Is it box?",
        "action": "Yes",
        "image": Image.open("example_data/blue.jpg").convert("RGB"),
    },
]

tokenizer = AutoTokenizer.from_pretrained(model_name)
processor = AutoProcessor.from_pretrained(model_name)

model = DecisionModel(model_name, freeze_encoder=freeze_encoder).to(device)

dataset = DecisionDataset(example_data)

def collate_fn(batch):
    states = [item["state"] for item in batch]
    actions = [item["action"] for item in batch]
    images = [item.get("image") for item in batch]

    state_inputs = prepare_state_batch(
        processor,
        states,
        images,
    )

    action_inputs = prepare_action_batch(
        processor,
        actions,
    )

    return state_inputs, action_inputs

dataloader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    drop_last=True,
    collate_fn=collate_fn
)

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=0.01
)

for epoch in range(epochs):
    model.train()
    model.encoder.eval()

    total_loss = 0

    for state_inputs, action_inputs in dataloader:

        state_inputs = {
            k: v.to(device)
            for k, v in state_inputs.items()
        }

        action_inputs = {
            k: v.to(device)
            for k, v in action_inputs.items()
        }

        logits = model(state_inputs, action_inputs)

        loss = contrastive_loss(logits)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)

    print(f"Epoch {epoch + 1}/{epochs} | Loss: {avg_loss:.4f}")


save_path.parent.mkdir(parents=True, exist_ok=True)

save_model(model, str(save_path))
