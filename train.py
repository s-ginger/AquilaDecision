from transformers import AutoTokenizer
from data import DecisionDataset
from model import DecisionModel, contrastive_loss
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from safetensors.torch import save_model

example_data = [
    {"state": "Password field is empty", "action": "Enter password"},
    {"state": "User is logged in", "action": "Open dashboard"},
    {"state": "Dashboard is open", "action": "Click settings"},
    {"state": "Settings page is open", "action": "Change user preferences"},
    {"state": "File is selected", "action": "Upload file"},
]

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

model_name = "Qwen/Qwen3.5-0.8B"

tokenizer = AutoTokenizer.from_pretrained(model_name)


model = DecisionModel().to(device)

dataset = DecisionDataset(example_data, tokenizer)

dataloader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    drop_last=True,
)

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=0.01
)

epochs = 10

for epoch in range(epochs):
    model.train()
    
    if model.freeze_encoder:
        model.encoder.eval()
    
    total_loss = 0
    
    for batch in dataloader:
        state_ids = batch["state_ids"].to(device)
        state_mask = batch["state_mask"].to(device)

        action_ids = batch["action_ids"].to(device)
        action_mask = batch["action_mask"].to(device)
        
        logits = model(
            state_ids,
            state_mask,
            action_ids,
            action_mask
        )
        
        loss = contrastive_loss(logits)
        
        optimizer.zero_grad()
        
        loss.backward()
        
        optimizer.step()
        
        total_loss += loss.item()
        
    avg_loss = total_loss / len(dataloader)

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Loss: {avg_loss:.4f}"
    )

save_model(model, "model.safetensors")

