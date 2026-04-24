import pandas as pd
from textblob import TextBlob
import os

def clean_and_relabel_data(input_path, output_path):
    print(f"Reading data from {input_path}...")
    df = pd.read_csv(input_path)
    df = df.dropna(subset=['Review', 'Avg Rating'])
    
    print("Applying Agreement-based labeling (Rating + Semantic Analysis)...")
    
    def get_text_sentiment(text):
        analysis = TextBlob(str(text))
        return 1 if analysis.sentiment.polarity > 0 else 0

    # 1. Rating-based sentiment
    df['rating_sentiment'] = df['Avg Rating'].apply(lambda x: 1 if x > 3.5 else 0)
    
    # 2. Text-based sentiment
    df['text_sentiment'] = df['Review'].apply(get_text_sentiment)
    
    # 3. Filter for agreement (Robust labels)
    df_clean = df[df['rating_sentiment'] == df['text_sentiment']].copy()
    df_clean['sentiment'] = df_clean['rating_sentiment']
    
    # Keep original columns for output
    columns_to_keep = ['ID', 'Area', 'City', 'Restaurant Price', 'Avg Rating', 'Total Rating', 
                       'Food Item', 'Food Type', 'Delivery Time', 'Review', 'sentiment']
    df_clean = df_clean[columns_to_keep]
    
    df_clean.to_csv(output_path, index=False)
    print(f"Retained {len(df_clean)} high-confidence samples out of {len(df)} total.")
    print(f"Discarded {len(df) - len(df_clean)} samples due to sentiment-rating disagreement.")
    
    print("\nNew Class Distribution:")
    print(df_clean['sentiment'].value_counts(normalize=True))
    
if __name__ == "__main__":
    # You can run this standalone or call it from the pipeline
    clean_and_relabel_data('swiggy.csv', 'swiggy_cleaned.csv')
