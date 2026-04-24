from transformers import DistilBertForSequenceClassification, DistilBertConfig
import torch
import os

class SentimentModel:
    def __init__(self, model_name='distilbert-base-uncased', num_labels=2, dropout_rate=0.3):
        self.model_name = model_name
        self.num_labels = num_labels
        self.config = DistilBertConfig.from_pretrained(model_name, num_labels=num_labels, seq_classif_dropout=dropout_rate)
        self.model = DistilBertForSequenceClassification.from_pretrained(
            model_name, 
            config=self.config
        )

    def train_step(self, batch, optimizer, device):
        self.model.train()
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = self.model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        return loss.item()

    def evaluate(self, dataloader, device):
        self.model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)

                outputs = self.model(input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                predictions = torch.argmax(logits, dim=-1)
                
                total += labels.size(0)
                correct += (predictions == labels).sum().item()
        
        return correct / total

    def predict(self, encodings, device):
        self.model.eval()
        with torch.no_grad():
            input_ids = encodings['input_ids'].to(device)
            attention_mask = encodings['attention_mask'].to(device)
            outputs = self.model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
            return probabilities

    def save(self, path):
        self.model.save_pretrained(path)

    @classmethod
    def load(cls, path):
        instance = cls()
        instance.model = DistilBertForSequenceClassification.from_pretrained(path)
        return instance
