import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# 1. Preparación del Dataset
class EmailDataset(Dataset):
    def __init__(self, emails, labels, tokenizer, max_len):
        self.emails = emails
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.emails)

    def __getitem__(self, index):
        email = self.emails[index]
        label = self.labels[index]
        encoding = self.tokenizer.encode_plus(
            email,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            pad_to_max_length=True,
            return_attention_mask=True,
            return_tensors='pt',
        )
        return {
            'email_text': email,
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

df = pd.read_csv('enron_filtered.csv')
df['label'] = df['category'].map({'trabajo': 0, 'personal': 1, 'social': 2, 'noticias': 3})

train_emails, val_emails, train_labels, val_labels = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42
)

# Parameters
MAX_LEN = 256
BATCH_SIZE = 16
EPOCHS = 3
DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

train_dataset = EmailDataset(train_emails.tolist(), train_labels.tolist(), tokenizer, MAX_LEN)
val_dataset = EmailDataset(val_emails.tolist(), val_labels.tolist(), tokenizer, MAX_LEN)

train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=4)
model = model.to(DEVICE)

optimizer = AdamW(model.parameters(), lr=2e-5)

def train_epoch(model, data_loader, optimizer, device):
    model.train()
    losses = []
    correct_predictions = 0

    for batch in data_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        logits = outputs.logits

        _, preds = torch.max(logits, dim=1)
        correct_predictions += torch.sum(preds == labels)
        losses.append(loss.item())

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    return correct_predictions.double() / len(data_loader.dataset), torch.tensor(losses).mean()

def eval_model(model, data_loader, device):
    model.eval()
    losses = []
    correct_predictions = 0
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            _, preds = torch.max(logits, dim=1)
            correct_predictions += torch.sum(preds == labels)
            losses.append(outputs.loss.item())
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    return correct_predictions.double() / len(data_loader.dataset), torch.tensor(losses).mean(), all_labels, all_preds

for epoch in range(EPOCHS):
    train_acc, train_loss = train_epoch(model, train_dataloader, optimizer, DEVICE)
    val_acc, val_loss, labels, preds = eval_model(model, val_dataloader, DEVICE)

    print(f"Epoch {epoch + 1}")
    print(f"Train Loss: {train_loss}, Train Accuracy: {train_acc}")
    print(f"Validation Loss: {val_loss}, Validation Accuracy: {val_acc}")

# accuracy: 94%
# with noise: 90%
print("Classification Report:")
print(classification_report(labels, preds, target_names=['work', 'personal', 'social', 'news']))
