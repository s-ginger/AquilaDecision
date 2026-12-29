
from pathlib import Path
from argparse import ArgumentParser

import torch
import torch.nn.functional as F
from transformers import AutoProcessor
from safetensors.torch import load_model

from model import DecisionModel
from batch import prepare_state_batch, prepare_action_batch
from PIL import Image

parser = ArgumentParser()

parser.add_argument(
    "--device",
    type=str,
    default="cuda:0" if torch.cuda.is_available() else "cpu",
)

parser.add_argument(
    "--model_name",
    type=str,
    default="Qwen/Qwen3.5-0.8B",
)

parser.add_argument(
    "--load_path",
    type=str,
    default="./vit",
)

args = parser.parse_args()

device = torch.device(args.device)
load_path = Path(args.load_path) / "model.safetensors"

processor = AutoProcessor.from_pretrained(args.model_name)

model = DecisionModel(args.model_name).to(device)
load_model(model, str(load_path))
model.eval()

# state = "Password field is empty"
state = "Is Blue box?"

# actions = [
#     "Close browser",
#     "Enter password",
#     "Open dashboard",
#     "Delete account",
#     "Cancel",
# ]

actions = [
    "Yes",
    "Not",
]

red = Image.open("example_data/red.jpg").convert("RGB")
blue = Image.open("example_data/blue.jpg").convert("RGB")

# Подготовка входов тем же способом, что и при обучении
state_inputs = prepare_state_batch(
    processor,
    [state, state],
    [red, blue],
)

action_inputs = prepare_action_batch(
    processor,
    actions,
)

state_inputs = {
    k: v.to(device) for k, v in state_inputs.items()
}

action_inputs = {
    k: v.to(device) for k, v in action_inputs.items()
}

with torch.no_grad():
    logits = model(state_inputs, action_inputs)
    probabilities = F.softmax(logits, dim=-1)

for i, color in enumerate(["Red", "Blue"]):
    scores = probabilities[i]
    best_idx = scores.argmax().item()

    print(f"\n{color} box:")
    print("Best action:", actions[best_idx]) # type: ignore

    for action, score in zip(actions, scores.tolist()):
        print(f"{action}: {score:.4f}")

