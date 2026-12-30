
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from PIL import Image
from safetensors.torch import load_model
from transformers import AutoProcessor

from model import DecisionModel
from batch import prepare_state_batch, prepare_action_batch


def parse_args():
    parser = argparse.ArgumentParser()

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
        default="./outputs",
    )

    return parser.parse_args()


def move_to_device(inputs, device):
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }


def predict(
    model,
    processor,
    states,
    questions,
    candidates,
    images,
    device,
):
    # Повторяем каждый State для каждого кандидата.
    expanded_states = []
    expanded_images = []
    candidate_texts = []

    for state, question, image, options in zip(
        states,
        questions,
        images,
        candidates,
    ):
        for candidate in options:
            expanded_states.append(state)
            expanded_images.append(image)

            candidate_texts.append(
                f"Question: {question}\n"
                f"Candidate: {candidate}"
            )

    state_inputs = prepare_state_batch(
        processor,
        expanded_states,
        expanded_images,
    )

    action_inputs = prepare_action_batch(
        processor,
        candidate_texts,
    )

    state_inputs = move_to_device(state_inputs, device)
    action_inputs = move_to_device(action_inputs, device)

    with torch.inference_mode():
        state_emb = model.encode_state(state_inputs)
        action_emb = model.encode_action(action_inputs)

        scores = (
            state_emb * action_emb
        ).sum(dim=-1) * model.get_scale()

    results = []
    offset = 0

    for options in candidates:
        count = len(options)

        candidate_scores = scores[offset:offset + count]
        probabilities = F.softmax(
            candidate_scores.float(),
            dim=-1,
        )

        best_idx = probabilities.argmax().item()

        results.append({
            "scores": candidate_scores.cpu(),
            "probabilities": probabilities.cpu(),
            "best_index": best_idx,
            "best_candidate": options[best_idx],
        })

        offset += count

    return results


def main():
    args = parse_args()
    device = torch.device(args.device)

    load_path = Path(args.load_path)

    processor_path = load_path / "processor"
    if not processor_path.exists():
        processor_path = Path(args.model_name)

    processor = AutoProcessor.from_pretrained(
        processor_path
    )
    processor.tokenizer.padding_side = "right"

    model = DecisionModel(
        model_name=args.model_name,
    ).to(device)

    checkpoint = load_path / "model.safetensors"

    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    load_model(model, str(checkpoint))
    model.eval()

    states = [
        "A box is visible.",
        "A box is visible.",
    ]

    questions = [
        "Is there a blue box?",
        "Is there a red box?",
    ]

    candidates = [
        ["Yes", "No"],
        ["Yes", "No"],
    ]

    images = [
        Image.open(
            "example_data/red.jpg"
        ).convert("RGB"),

        Image.open(
            "example_data/blue.jpg"
        ).convert("RGB"),
    ]

    results = predict(
        model=model,
        processor=processor,
        states=states,
        questions=questions,
        candidates=candidates,
        images=images,
        device=device,
    )

    names = ["Red box", "Blue box"]

    for name, options, result in zip(
        names,
        candidates,
        results,
    ):
        print(f"\n{name}")
        print(f"Best candidate: {result['best_candidate']}")

        for candidate, probability in zip(
            options,
            result["probabilities"].tolist(),
        ):
            print(f"{candidate}: {probability:.4f}")


if __name__ == "__main__":
    main()
