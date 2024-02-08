import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer
from sklearn.model_selection import train_test_split

class EmailNERDataset(Dataset):
    def __init__(self, sentences, labels, tokenizer, max_len, tag2id):
        self.sentences = sentences
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.tag2id = tag2id

    def __len__(self):
        return len(self.sentences)

data = [
    {"text": "Meeting with John at 3 PM in room 101", "tags": ["O", "O", "B-PER", "O", "O", "B-TIME", "O", "O", "B-LOC"]},
    {"text": "Send report to Alice by Friday", "tags": ["O", "O", "O", "B-PER", "O", "B-DATE"]}
]

df = pd.DataFrame(data)

unique_tags = list(set(tag for tags in df['tags'] for tag in tags))
tag2id = {tag: idx for idx, tag in enumerate(unique_tags)}
id2tag = {idx: tag for tag, idx in tag2id.items()}

train_data, val_data = train_test_split(data, test_size=0.2, random_state=42)

# Parameters
MAX_LEN = 128
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')