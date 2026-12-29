from PIL import Image


def prepare_state_batch(processor, texts, images=None):
    if images is None:
        images = [None] * len(texts)

    assert len(texts) == len(images)

    messages = []

    for text, image in zip(texts, images):
        content = []

        if image is not None:
            content.append(
                {
                    "type": "image",
                    "image": image,
                }
            )

        content.append(
            {
                "type": "text",
                "text": text,
            }
        )

        messages.append(
            [
                {
                    "role": "user",
                    "content": content,
                }
            ]
        )

    return processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    )


def prepare_action_batch(processor, actions):

    messages = []

    for action in actions:
        messages.append(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": action,
                        }
                    ],
                }
            ]
        )

    return processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    )


import torch
import transformers

from transformers import AutoProcessor
from PIL import Image

MODEL_NAME = "Qwen/Qwen3.5-0.8B"

if __name__ == "__main__":
    print("Transformers:", transformers.__version__)

    processor = AutoProcessor.from_pretrained(
        MODEL_NAME,
    )

    texts = [
        "Robot is approaching a red box.",
        "Robot is moving towards a table.",
    ]

    images = None

    batch = prepare_state_batch(
        processor,
        texts,
        images,
    )

    print(batch.keys())

    for key, value in batch.items():
        if torch.is_tensor(value):
            print(key, value.shape, value.dtype)

    images = [
        Image.open("example_data/red.jpg").convert("RGB"),
        Image.open("example_data/blue.jpg").convert("RGB"),
    ]

    batch_image = prepare_state_batch(
        processor,
        texts,
        images,
    )

    for key, value in batch_image.items():
        if torch.is_tensor(value):
            print(key, value.shape, value.dtype)
