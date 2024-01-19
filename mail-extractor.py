import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

class EmailNERDataset(Dataset):
    def __init__(self, sentences, labels):
        self.sentences = sentences
        self.labels = labels

    def __len__(self):
        return len(self.sentences)

data = [
    {"text": "Meeting with John", "tags": ["O", "O", "B-PER"]}
]

df = pd.DataFrame(data)
train_data, val_data = train_test_split(data, test_size=0.2)