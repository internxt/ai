#%%
from transformers import RobertaModel
import torch.nn as nn

class RobertaForSpamClassification(nn.Module):
    def __init__(self, max_size=128,nlayers : int = 12):
        super().__init__()
        assert nlayers <= 12 and nlayers > 0 
        self.roberta = RobertaModel.from_pretrained("roberta-base")
        self.roberta.encoder.layer = self.roberta.encoder.layer[:nlayers]
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Sequential(nn.Conv1d(max_size,1,3,padding=1),
                                        nn.GELU(),
                                        nn.Flatten(),
                                        nn.Linear(self.roberta.config.hidden_size, 2))

    def forward(self, input_ids, attention_mask):
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask,)
        cls_output = outputs.last_hidden_state  
        x = self.dropout(cls_output)
        logits = self.classifier(x)
        return logits
