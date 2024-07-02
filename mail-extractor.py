import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForTokenClassification
from transformers import AdamW
from seqeval.metrics import classification_report
from sklearn.model_selection import train_test_split
from transformers import get_linear_schedule_with_warmup
import logging
import sys
from sklearn.model_selection import KFold

import random
import nltk
nltk.download('wordnet')
from nltk.corpus import wordnet
import numpy as np
import matplotlib.pyplot as plt

from transformers import AutoTokenizer, AutoModelForTokenClassification

class ComprehensiveNERModel:
    def __init__(self, model_name='bert-base-uncased', num_labels=len(unique_tags)):
        # Support multiple BERT variants
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForTokenClassification.from_pretrained(
            model_name, 
            num_labels=num_labels,
            output_attentions=True,
            output_hidden_states=True
        )
        
        # Optional: Add custom layers for enhanced performance
        self.dropout = torch.nn.Dropout(0.3)
        self.classifier = torch.nn.Linear(self.model.config.hidden_size, num_labels)
    
    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.model(
            input_ids=input_ids, 
            attention_mask=attention_mask
        )
        
        sequence_output = outputs.last_hidden_state
        sequence_output = self.dropout(sequence_output)
        logits = self.classifier(sequence_output)
        
        loss = None
        if labels is not None:
            loss_fct = torch.nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        
        return loss, logits
    
    def predict(self, input_ids, attention_mask):
        with torch.no_grad():
            _, logits = self.forward(input_ids, attention_mask)
            predictions = torch.argmax(logits, dim=2)
        return predictions

# Update model initialization
model = ComprehensiveNERModel()
model = model.to(DEVICE)

def generate_detailed_report(model, val_dataloader, device, id2tag):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in val_dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            predictions = torch.argmax(logits, dim=2)

            for pred, label in zip(predictions, labels):
                pred = [id2tag[p.item()] for p in pred if p != -100]
                label = [id2tag[l.item()] for l in label if l != -100]

                all_preds.append(pred)
                all_labels.append(label)

    # Detailed classification report
    detailed_report = classification_report(all_labels, all_preds, output_dict=True)
    
    # Confusion matrix
    unique_tags = list(set([tag for tags in all_labels + all_preds for tag in tags]))
    cm = confusion_matrix(
        [tag for tags in all_labels for tag in tags],
        [tag for tags in all_preds for tag in tags],
        labels=unique_tags
    )

    # Visualize confusion matrix
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(len(unique_tags))
    plt.xticks(tick_marks, unique_tags, rotation=45)
    plt.yticks(tick_marks, unique_tags)
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.savefig('confusion_matrix.png')
    plt.close()

    # Save detailed report to file
    with open('model_performance_report.txt', 'w') as f:
        f.write("Detailed Classification Report:\n")
        f.write(classification_report(all_labels, all_preds))
        f.write("\n\nDetailed Metrics:\n")
        for tag, metrics in detailed_report.items():
            if isinstance(metrics, dict):
                f.write(f"\n{tag}:\n")
                for metric, value in metrics.items():
                    f.write(f"  {metric}: {value}\n")

    return detailed_report

# Add to main training script
final_report = generate_detailed_report(model, val_dataloader, DEVICE, id2tag)

def synonym_replacement(sentence, p=0.1):
    """Replace words with synonyms"""
    words = sentence.split()
    new_words = words.copy()
    
    for i, word in enumerate(words):
        if random.random() < p:
            synonyms = [syn.lemmas()[0].name() for syn in wordnet.synsets(word)]
            if synonyms:
                new_words[i] = random.choice(synonyms)
    
    return ' '.join(new_words)

def data_augmentation(data, augment_factor=2):
    """Augment training data"""
    augmented_data = data.copy()
    
    for item in data:
        for _ in range(augment_factor):
            augmented_item = item.copy()
            augmented_item['text'] = synonym_replacement(item['text'])
            augmented_data.append(augmented_item)
    
    return augmented_data

# Update data preparation
data = data_augmentation(data)

class EmailNERDataset(Dataset):
    def __init__(self, sentences, labels, tokenizer, max_len, tag2id):
        self.sentences = sentences
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.tag2id = tag2id

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, index):
        sentence = self.sentences[index]
        tags = self.labels[index]

        encoding = self.tokenizer(
            sentence.split(),
            is_split_into_words=True,
            return_offsets_mapping=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors="pt"
        )
        offsets = encoding.pop("offset_mapping")

        labels = [-100] * self.max_len
        for i, offset in enumerate(offsets[0]):
            if offset[0] == 0 and offset[1] != 0:
                labels[i] = self.tag2id.get(tags[i], -100)

        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(labels, dtype=torch.long)
        }

data = [
    {"text": "Meeting with John at 3 PM in room 101", "tags": ["O", "O", "B-PER", "O", "O", "B-TIME", "O", "O", "B-LOC"]},
    {"text": "Send report to Alice by Friday", "tags": ["O", "O", "O", "B-PER", "O", "B-DATE"]},
    {"text": "Conference call with David next week", "tags": ["O", "O", "O", "B-PER", "O", "B-DATE"]}
]

df = pd.DataFrame(data)

unique_tags = list(set(tag for tags in df['tags'] for tag in tags))
tag2id = {tag: idx for idx, tag in enumerate(unique_tags)}
id2tag = {idx: tag for tag, idx in tag2id.items()}

train_data, val_data = train_test_split(data, test_size=0.2, random_state=42)

# Parameters
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 3
DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

train_dataset = EmailNERDataset(
    [d["text"] for d in train_data],
    [d["tags"] for d in train_data],
    tokenizer,
    MAX_LEN,
    tag2id
)

val_dataset = EmailNERDataset(
    [d["text"] for d in val_data],
    [d["tags"] for d in val_data],
    tokenizer,
    MAX_LEN,
    tag2id
)

train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

model = BertForTokenClassification.from_pretrained('bert-base-uncased', num_labels=len(unique_tags))
model = model.to(DEVICE)

optimizer = AdamW(model.parameters(), lr=2e-5)

num_training_steps = len(train_dataloader) * EPOCHS
lr_scheduler = get_linear_schedule_with_warmup(
    optimizer, 
    num_warmup_steps=int(0.1 * num_training_steps),
    num_training_steps=num_training_steps
)

def train_epoch(model, data_loader, optimizer, device):
    model.train()
    total_loss = 0
    try:
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
    except Exception as e:
        logger.error(f"Error during training epoch: {e}")
        raise
    
    return total_loss / len(data_loader)


def eval_model(model, data_loader, device, id2tag):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            predictions = torch.argmax(logits, dim=2)

            for pred, label in zip(predictions, labels):
                pred = [id2tag[p.item()] for p in pred if p != -100]
                label = [id2tag[l.item()] for l in label if l != -100]

                all_preds.append(pred)
                all_labels.append(label)

    print("Evaluation Metrics:")
    print(classification_report(all_labels, all_preds))


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('ner_model.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def train_epoch(model, data_loader, optimizer, device):
    model.train()
    total_loss = 0
    try:
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
    except Exception as e:
        logger.error(f"Error during training epoch: {e}")
        raise
    
    return total_loss / len(data_loader)

# Add error handling in main training loop
try:
    for epoch in range(EPOCHS):
        train_loss = train_epoch(model, train_dataloader, optimizer, DEVICE)
        logger.info(f"Epoch {epoch + 1}, Train Loss: {train_loss}")
except Exception as e:
    logger.error(f"Training failed: {e}")

    # Improve tag handling
def create_tag_mappings(data):
    # Extract unique tags, considering B-, I-, O prefixes
    unique_tags = set()
    for item in data:
        unique_tags.update(item['tags'])
    
    # Create more comprehensive tag mappings
    tag2id = {tag: idx for idx, tag in enumerate(sorted(unique_tags))}
    id2tag = {idx: tag for tag, idx in tag2id.items()}
    
    return tag2id, id2tag

# Update tag mapping creation
tag2id, id2tag = create_tag_mappings(data)


# Hyperparameter optimization
LEARNING_RATES = [1e-5, 2e-5, 5e-5]
BATCH_SIZES = [8, 16, 32]
MAX_LENS = [64, 128, 256]

def find_best_hyperparameters(data):
    best_score = 0
    best_config = {}
    
    for lr in LEARNING_RATES:
        for batch_size in BATCH_SIZES:
            for max_len in MAX_LENS:
                # Set parameters
                BATCH_SIZE = batch_size
                MAX_LEN = max_len
                
                # Recreate model and dataset
                optimizer = AdamW(model.parameters(), lr=lr)
                
                # Training and evaluation
                train_dataset = EmailNERDataset(
                    [d["text"] for d in train_data],
                    [d["tags"] for d in train_data],
                    tokenizer,
                    MAX_LEN,
                    tag2id
                )
                
                # Perform cross-validation and track performance
                # Note: This is a simplified version
                current_score = evaluate_model(model, train_dataset)
                
                if current_score > best_score:
                    best_score = current_score
                    best_config = {
                        'lr': lr,
                        'batch_size': batch_size,
                        'max_len': max_len
                    }
    
    return best_config


def cross_validate(data, k_folds=5):
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    fold_scores = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(data), 1):
        train_data = [data[i] for i in train_idx]
        val_data = [data[i] for i in val_idx]
        
        # Prepare datasets
        train_dataset = EmailNERDataset(
            [d["text"] for d in train_data],
            [d["tags"] for d in train_data],
            tokenizer,
            MAX_LEN,
            tag2id
        )
        
        val_dataset = EmailNERDataset(
            [d["text"] for d in val_data],
            [d["tags"] for d in val_data],
            tokenizer,
            MAX_LEN,
            tag2id
        )
        
        # Train and evaluate
        model = train_model(train_dataset)
        score = evaluate_model(model, val_dataset)
        
        fold_scores.append(score)
        print(f"Fold {fold} Score: {score}")
    
    print(f"Cross-Validation Average Score: {np.mean(fold_scores)}")

class EarlyStopping:
    def __init__(self, patience=3, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
    
    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        
        self.counter += 1
        if self.counter >= self.patience:
            return True
        return False

# In training loop
early_stopper = EarlyStopping(patience=3, min_delta=0.01)

for epoch in range(EPOCHS):
    train_loss = train_epoch(model, train_dataloader, optimizer, DEVICE)
    val_loss = evaluate_validation_loss(model, val_dataloader)
    
    if early_stopper(val_loss):
        print("Early stopping triggered")
        break

eval_model(model, val_dataloader, DEVICE, id2tag)