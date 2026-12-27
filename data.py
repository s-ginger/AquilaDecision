import torch



class DecisionDataset(torch.utils.data.Dataset):
    def __init__(self, data, tokenizer, max_length=128):
        super(DecisionDataset, self).__init__()
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        state = self.tokenizer(
            item["state"],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        action = self.tokenizer(
            item["action"],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "state_ids": state["input_ids"].squeeze(0),
            "state_mask": state["attention_mask"].squeeze(0),
            "action_ids": action["input_ids"].squeeze(0),
            "action_mask": action["attention_mask"].squeeze(0),
        }




