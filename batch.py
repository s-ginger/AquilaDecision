from PIL import Image


def prepare_batch(processor, texts, images=None):
    if images is None:
        images = [None] * len(texts)

    assert len(texts) == len(images)

    messages = []

    for text, image in zip(texts, images):
        content = []

        if image is not None:
            content.append({
                "type": "image",
                "image": image,
            })

        content.append({
            "type": "text",
            "text": text,
        })

        messages.append([
            {
                "role": "user",
                "content": content,
            }
        ])

    return processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    )


def prepare_state_batch(processor, states, images=None):
    return prepare_batch(processor, states, images)


def prepare_action_batch(processor, actions):
    return prepare_batch(processor, actions)
