from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from transformers import AutoTokenizer
from safetensors.torch import load_model
from model import DecisionModel
from argparse import ArgumentParser

parser = ArgumentParser()

parser.add_argument(
    "--device",
    type=str,
    default="cuda:0" if torch.cuda.is_available() else "cpu",
    help="device name",
)

parser.add_argument(
    "--model_name",
    type=str,
    default="Qwen/Qwen3.5-0.8B",
    help="encoder name from hugging face",
)

parser.add_argument(
    "--load_path",
    type=str,
    default="./",
    help="path to model",
)

args = parser.parse_args()

load_path = Path(args.load_path) / Path("model.safetensors")
model_name = args.model_name
device = args.device

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = DecisionModel(model_name).to(device)

load_model(model, str(load_path))

model.eval()

actions = [
    "Close browser",
    "Enter password",
    "Open dashboard",
    "Delete account",
    "You stupid nigga",
]

state = "Password field is empty"

with torch.no_grad():
    state_tokens = tokenizer(
        state,
        return_tensors="pt",
        padding=True,
    ).to(device)

    action_tokens = tokenizer(
        actions,
        return_tensors="pt",
        padding=True,
    ).to(device)

    state_emb = model.encode_state(
        state_tokens["input_ids"],
        state_tokens["attention_mask"],
    )

    action_emb = model.encode_actions(
        action_tokens["input_ids"],
        action_tokens["attention_mask"],
    )

    scores = state_emb @ action_emb.T

    best_idx = scores.argmax(dim=-1).item()

    print("Best action:", actions[best_idx])

    print("Scores:", scores.cpu().tolist())
