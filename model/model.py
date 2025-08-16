import polars as pl
from pathlib import Path
import torch
from transformers import AutoTokenizer
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn

# Load pre-trained tokenizer
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
pth = Path("../data/processed/combined_dataset.csv")
# Load dataset
df = pl.read_csv(pth)

# Extract text and labels (FIXED: swapped the columns)
text = df['review'].to_list()  # Text data for tokenization
labels = df['sentiment'].to_list()  # Numeric labels (0/1)

# Add data validation to catch issues early
print(f"Sample text: {text[0]}")
print(f"Sample label: {labels[0]}")
print(f"Text type: {type(text[0])}")
print(f"Label type: {type(labels[0])}")

# Ensure text is strings and labels are numeric
text = [str(t) if t is not None else "" for t in text]
labels = [int(l) for l in labels]

# Tokenize
encoding = tokenizer(
    text,
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt"
)

# Custom Dataset
class LoadData(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],  # Added attention mask
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }

    def __len__(self):
        return len(self.labels)

# Create dataset & dataloader
dataset = LoadData(encoding, labels)
dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

# LSTM model
class LstmRNN(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size, output_size, n_layer=3, dropout=0.5):
        super(LstmRNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, n_layer, dropout=dropout, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids, attention_mask=None):
        x = self.embedding(input_ids)
        
        # Apply attention mask if provided (optional enhancement)
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1)
        
        x, _ = self.lstm(x)
        x = self.dropout(x)
        x = self.fc(x[:, -1, :])  # Take last time step
        return x

# Model init
vocab_size = tokenizer.vocab_size
model = LstmRNN(vocab_size, embed_size=128, hidden_size=256, output_size=2)

# Loss & optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Training loop
for epoch in range(3):
    total_loss = 0
    for batch in dataloader:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]

        optimizer.zero_grad()
        outputs = model(input_ids, attention_mask)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} - Loss: {total_loss/len(dataloader):.4f}")

print("Training completed!")