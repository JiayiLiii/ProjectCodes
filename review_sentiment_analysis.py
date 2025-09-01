import os
import re
import html
import numpy as np
import pandas as pd
from stanza.server import CoreNLPClient


def preprocess_text(text):

    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+|www\.\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'[^\w\s,.!?\'"-]', '', text)
    text = re.sub(r'([!?.,])\1+', r'\1', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def calculate_corenlp_sentiment(client, text):

    if not isinstance(text, str) or not text.strip():
        return np.nan
    ann = client.annotate(text)
    score_map = {
        "Very negative": 1,
        "Negative": 2,
        "Neutral": 3,
        "Positive": 4,
        "Very positive": 5,
    }
    scores = [score_map.get(s.sentiment, np.nan) for s in ann.sentence]
    return float(np.nanmean(scores)) if len(scores) else np.nan


def process_sentiment_analysis_simplified():

    input_path = "/Users/o4o4/Desktop/code/filtered_english_reviews.csv"
    output_path = "/Users/o4o4/Desktop/code/review_sentiment_analysis.csv"

    df = pd.read_csv(input_path)
    df['processed_review'] = df['review'].apply(preprocess_text)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with CoreNLPClient(
        annotators=['tokenize', 'ssplit', 'sentiment'],
        endpoint='http://localhost:9000',
        timeout=30000,
        start_server=False,
        be_quiet=True
    ) as client:
        df['sentiment_score'] = [
            calculate_corenlp_sentiment(client, txt) for txt in df['processed_review']
        ]

    df.to_csv(output_path, index=False, float_format="%.2f")
    return df


if __name__ == "__main__":
    process_sentiment_analysis_simplified()
