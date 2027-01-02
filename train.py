import argparse
import json
from pathlib import Path
from datasets import load_dataset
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
    ds = load_dataset("tasksource/tasksource-jev-typed-decisions")

    train = ds["train"][:]

    def transform(example):
        target = example["target"]

        return {
            "state": example["state"],
            "question": example["question"],
            "type": example["kind"],
            "candidates": example["options"],
            "target": target.index(1.0),
            "image": None,
        }

    res = [
        transform({key: value[i] for key, value in train.items()})
        for i in range(len(train["state"]))
        if 1.0 in train["target"][i]
    ]

    return res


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
