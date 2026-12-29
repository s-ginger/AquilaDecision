import torch


class DecisionDataset(torch.utils.data.Dataset):
    def __init__(self, data):
        super().__init__()
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        return {
            "state": item["state"],
            "action": item["action"],
            "image": item.get("image"),
        }