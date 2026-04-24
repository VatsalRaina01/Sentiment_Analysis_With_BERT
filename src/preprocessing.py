import re
import pandas as pd
import numpy as np
from transformers import DistilBertTokenizer
import torch
import os

class TextPreprocessor:
    def __init__(self, model_name='distilbert-base-uncased', max_length=128):
        self.max_length = max_length
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)

    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', '', text)
        return text

    def transform(self, texts):
        cleaned_texts = [self.clean_text(t) for t in texts]
        encodings = self.tokenizer(
            cleaned_texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        return encodings

    def save_tokenizer(self, path):
        self.tokenizer.save_pretrained(path)

    @classmethod
    def load(cls, tokenizer_path, max_length=128):
        preprocessor = cls(max_length=max_length)
        preprocessor.tokenizer = DistilBertTokenizer.from_pretrained(tokenizer_path)
        return preprocessor
