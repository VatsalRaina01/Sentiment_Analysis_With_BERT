import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from src.preprocessing import TextPreprocessor
from src.model import SentimentModel
from src.data_cleaning import clean_and_relabel_data
from sklearn.metrics import classification_report, f1_score
import os

class SentimentDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: val[idx].clone().detach() for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

def run_training_pipeline(data_path, model_dir='models', epochs=3, batch_size=16):
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Using device: {device}")

    # Clean and re-label data first
    cleaned_path = 'swiggy_cleaned.csv'
    clean_and_relabel_data(data_path, cleaned_path)

    # Load data
    data = pd.read_csv(cleaned_path)
    data = data.dropna(subset=['Review'])
    
    # Labeling logic (handled by data_cleaning now, but ensuring consistency)
    if 'sentiment' not in data.columns:
        data['sentiment'] = [0] * len(data) # Placeholder if cleaning failed
    
    # Split
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        data['Review'].tolist(), 
        data['sentiment'].tolist(), 
        test_size=0.2, 
        random_state=42, 
        stratify=data['sentiment']
    )
    
    # Preprocessing
    preprocessor = TextPreprocessor()
    train_encodings = preprocessor.transform(train_texts)
    val_encodings = preprocessor.transform(val_texts)
    
    # Datasets & Loaders
    train_dataset = SentimentDataset(train_encodings, train_labels)
    val_dataset = SentimentDataset(val_encodings, val_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    # Model
    model = SentimentModel()
    model.model.to(device)
    
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=5e-5, weight_decay=0.01)
    
    # Training Loop
    for epoch in range(epochs):
        total_loss = 0
        for batch in train_loader:
            loss = model.train_step(batch, optimizer, device)
            total_loss += loss
        
        
        # Detailed Evaluation
        y_true = []
        y_pred = []
        model.model.eval()
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                outputs = model.model(input_ids, attention_mask=attention_mask)
                predictions = torch.argmax(outputs.logits, dim=-1)
                y_true.extend(labels.cpu().numpy())
                y_pred.extend(predictions.cpu().numpy())
        
        f1 = f1_score(y_true, y_pred, average='weighted')
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Accuracy: {acc:.4f} - F1: {f1:.4f}")

    print("\nFinal Classification Report:")
    print(classification_report(y_true, y_pred))
    
    # Save artifacts
    model.save(model_dir)
    preprocessor.save_tokenizer(model_dir)
    
    return acc

if __name__ == "__main__":
    run_training_pipeline('swiggy.csv')
