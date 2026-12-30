import torch

class DecisionDataset(torch.utils.data.Dataset):
    def __init__(self, data):
        super().__init__()

        self.data = data

        valid_types = {"noul", "choice", "score"}

        for item in self.data:
            if item["type"] not in valid_types:
                raise ValueError(
                    f"Unknown type: {item['type']}"
                )

            if not item["candidates"]:
                raise ValueError("Candidates cannot be empty")

            if not 0 <= item["target"] < len(item["candidates"]):
                raise ValueError("Invalid target index")

            if item["type"] == "noul":
                if len(item["candidates"]) != 2:
                    raise ValueError(
                        "Noul requires exactly 2 candidates"
                    )

            if item["type"] == "score":
                if len(item["candidates"]) < 2:
                    raise ValueError(
                        "Score requires at least 2 levels"
                    )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        return {
            "state": item["state"],
            "question": item["question"],
            "type": item["type"],
            "candidates": item["candidates"],
            "target": item["target"],
            "image": item.get("image"),
        }
