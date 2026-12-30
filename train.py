import argparse
import json
from pathlib import Path

import torch
import torch.optim as optim

from PIL import Image
from safetensors.torch import save_model
from torch.utils.data import DataLoader
from transformers import AutoProcessor

from batch import prepare_action_batch, prepare_state_batch
from data import DecisionDataset
from model import DecisionModel, candidate_loss, contrastive_loss


def parse_args():
    parser = argparse.ArgumentParser(description="Train DecisionModel")

    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen3.5-0.8B",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )

    parser.add_argument(
        "--freeze_encoder",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument(
        "--save_path",
        type=str,
        default="./outputs",
    )

    return parser.parse_args()


def load_data():
    return [
        # NOUL: проверка наличия синего объекта
        {
            "state": "A blue box is visible.",
            "question": "Is there a blue box?",
            "type": "noul",
            "candidates": ["Yes", "No"],
            "target": 0,
            "image": Image.open("example_data/blue.jpg").convert("RGB"),
        },
        {
            "state": "A red box is visible.",
            "question": "Is there a blue box?",
            "type": "noul",
            "candidates": ["Yes", "No"],
            "target": 1,
            "image": Image.open("example_data/red.jpg").convert("RGB"),
        },
        {
            "state": "A red box is visible.",
            "question": "Is there a red box?",
            "type": "noul",
            "candidates": ["Yes", "No"],
            "target": 0,
            "image": Image.open("example_data/red.jpg").convert("RGB"),
        },
        {
            "state": "A blue box is visible.",
            "question": "Is there a red box?",
            "type": "noul",
            "candidates": ["Yes", "No"],
            "target": 1,
            "image": Image.open("example_data/blue.jpg").convert("RGB"),
        },
        # CHOICE: выбор действия
        {
            "state": "The user is logged in.",
            "question": "What should the agent do next?",
            "type": "choice",
            "candidates": [
                "Open the dashboard.",
                "Enter the password.",
                "Delete the account.",
                "Close the browser.",
            ],
            "target": 0,
            "image": None,
        },
        {
            "state": "The password field is empty.",
            "question": "What should the agent do next?",
            "type": "choice",
            "candidates": [
                "Submit the form.",
                "Enter the password.",
                "Delete the account.",
                "Open the dashboard.",
            ],
            "target": 1,
            "image": None,
        },
        {
            "state": "A confirmation dialog is open.",
            "question": "What should the agent do?",
            "type": "choice",
            "candidates": [
                "Confirm the operation.",
                "Cancel the operation.",
                "Close the browser.",
            ],
            "target": 1,
            "image": None,
        },
        # SCORE: оценка качества действия
        {
            "state": "The user is logged in.",
            "question": "How appropriate is this action?",
            "type": "score",
            "candidates": [
                "Very inappropriate",
                "Inappropriate",
                "Neutral",
                "Appropriate",
                "Very appropriate",
            ],
            "target": 4,
            "image": None,
        },
        {
            "state": "The password field is empty.",
            "question": "How appropriate is this action?",
            "type": "score",
            "candidates": [
                "Very inappropriate",
                "Inappropriate",
                "Neutral",
                "Appropriate",
                "Very appropriate",
            ],
            "target": 4,
            "image": None,
        },
        {
            "state": "The user is not logged in.",
            "question": "How appropriate is opening the dashboard?",
            "type": "score",
            "candidates": [
                "Very inappropriate",
                "Inappropriate",
                "Neutral",
                "Appropriate",
                "Very appropriate",
            ],
            "target": 0,
            "image": None,
        },
    ]


def make_collate_fn(processor):
    def collate_fn(batch):
        states = []
        images = []
        candidate_texts = []
        candidate_counts = []
        targets = []

        for item in batch:
            candidates = item["candidates"]

            candidate_counts.append(len(candidates))
            targets.append(item["target"])

            for candidate in candidates:
                states.append(item["state"])
                images.append(item.get("image"))

                candidate_texts.append(
                    f"Question: {item['question']}\nCandidate: {candidate}"
                )

        state_inputs = prepare_state_batch(
            processor,
            states,
            images,
        )

        action_inputs = prepare_action_batch(
            processor,
            candidate_texts,
        )

        return {
            "state_inputs": state_inputs,
            "action_inputs": action_inputs,
            "candidate_counts": candidate_counts,
            "targets": torch.tensor(
                targets,
                dtype=torch.long,
            ),
        }

    return collate_fn


def move_to_device(batch, device):
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def train_epoch(model, dataloader, optimizer, device):
    model.train()

    total_loss = 0.0

    for batch in dataloader:
        optimizer.zero_grad(set_to_none=True)

        loss = candidate_loss(
            model,
            batch,
            device,
        )

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss: {loss.item()}")

        loss.backward()
        optimizer.step()

        total_loss += loss.detach().item()

    return total_loss / max(len(dataloader), 1)


def save_checkpoint(model, processor, args):
    save_dir = Path(args.save_path)
    save_dir.mkdir(parents=True, exist_ok=True)

    save_model(
        model,
        str(save_dir / "model.safetensors"),
    )

    processor.save_pretrained(save_dir / "processor")

    config = {
        "model_name": args.model_name,
        "freeze_encoder": args.freeze_encoder,
        "embedding_dim": model.state_head.head[-1].out_features,
        "pooling": model.pooling,
    }

    with open(
        save_dir / "config.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            config,
            file,
            indent=4,
        )

    print(f"Model saved to {save_dir}")


def main():
    args = parse_args()

    device = torch.device(args.device)

    print(f"Device: {device}")
    print(f"Model: {args.model_name}")

    processor = AutoProcessor.from_pretrained(args.model_name)
    processor.tokenizer.padding_side = "right"

    model = DecisionModel(
        model_name=args.model_name,
        freeze_encoder=args.freeze_encoder,
    ).to(device)

    dataset = DecisionDataset(load_data())

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        collate_fn=make_collate_fn(processor),
        pin_memory=device.type == "cuda",
    )

    optimizer = optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters(),
        ),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    for epoch in range(args.epochs):
        avg_loss = train_epoch(
            model,
            dataloader,
            optimizer,
            device,
        )

        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"| Loss: {avg_loss:.4f} "
            f"| Scale: {model.get_scale().item():.2f}"
        )

    save_checkpoint(
        model,
        processor,
        args,
    )


if __name__ == "__main__":
    main()
