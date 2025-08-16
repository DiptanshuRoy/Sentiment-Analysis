import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset, DataLoader

# --- 1. Load Dataset ---
csv_path = Path("../data/processed/combined_dataset.csv")
df = pd.read_csv(csv_path)

text = [str(t) if t is not None else "" for t in df['review'].to_list()]
labels = [int(l) for l in df['sentiment'].to_list()]

# --- 2. Dataset & DataLoader ---
class LoadData(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __getitem__(self, idx):
        text_item = self.texts[idx]
        label_item = self.labels[idx]
        encoding = self.tokenizer(
            text_item, padding="max_length", truncation=True,
            max_length=self.max_length, return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label_item, dtype=torch.long)
        }

    def __len__(self):
        return len(self.labels)

tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
dataset = LoadData(text, labels, tokenizer, max_length=128)
dataloader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)

# --- 3. Model & Optimizer ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
model = model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

# --- 4. Training Loop ---
n_epochs = 5
for epoch in range(n_epochs):
    model.train()
    total_loss = 0
    for batch in dataloader:
        optimizer.zero_grad()
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch + 1}/{n_epochs} | Training Loss: {avg_loss:.4f}")

# --- 5. Validation / Evaluation ---
model.eval()
total_loss = 0
correct_predictions = 0

with torch.no_grad():
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        total_loss += outputs.loss.item()
        preds = torch.argmax(outputs.logits, dim=-1)
        correct_predictions += (preds == labels).sum().item()

avg_loss = total_loss / len(dataloader)
accuracy = correct_predictions / len(dataset)
print(f"Validation Loss: {avg_loss:.4f} | Accuracy: {accuracy:.4f}")
