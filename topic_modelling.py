import os
import re
import pandas as pd
import numpy as np
import spacy
from sklearn.feature_extraction.text import CountVectorizer
from bertopic import BERTopic
from hdbscan import HDBSCAN
from umap import UMAP
from nltk.tokenize import word_tokenize
from gensim.models.coherencemodel import CoherenceModel
from gensim.corpora import Dictionary
import nltk

# Environment
os.environ["TOKENIZERS_PARALLELISM"] = "false"
nltk.download("punkt", quiet=True)

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Domain-specific blacklist
master_blacklist = {
    "love", "like", "listen", "have", "use",
    "apple", "deezer", "shazam", "soundcloud", "spotify", "tidal",
    "app", "music", "application", "experience", "platform", "service", "streaming"
}


def preprocess_for_bertopic(text: str, blacklist: set) -> str:
    """Keep nouns/verbs, remove blacklist terms and trivial short tokens (except ai/ui/ad)."""
    short_word_whitelist = {"ai", "ui", "ad"}
    emoji_pattern = re.compile(
        "["
        u"\U0001F600-\U0001F64F"
        u"\U0001F300-\U0001F5FF"
        u"\U0001F680-\U0001F6FF"
        u"\U0001F1E0-\U0001F1FF"
        u"\U00002500-\U00002BEF"
        u"\U00002702-\U000027B0"
        u"\U000024C2-\U0001F251"
        u"\U0001f926-\U0001f937"
        u"\U00010000-\U0010ffff"
        u"\u2640-\u2642"
        u"\u2600-\u2B55"
        u"\u200d"
        u"\u23cf"
        u"\u23e9"
        u"\u231a"
        u"\ufe0f"
        u"\u3030"
        "]+",
        flags=re.UNICODE,
    )
    text = emoji_pattern.sub("", str(text))
    doc = nlp(text)
    words = []
    for token in doc:
        lemma = token.lemma_.lower()
        if token.is_stop:
            continue
        if lemma in blacklist:
            continue
        if len(lemma) <= 2 and lemma not in short_word_whitelist:
            continue
        if token.pos_ in ["NOUN", "PROPN", "VERB"]:
            words.append(lemma)
    return " ".join(words)


def compute_coherence(model: BERTopic, texts_tokenized, dictionary) -> float:
    """Compute c_v coherence from BERTopic topic representations."""
    topics = model.get_topics()
    topic_words = []
    for tid in topics:
        if tid == -1:
            continue
        words = [w for (w, _) in topics[tid] if w in dictionary.token2id]
        topic_words.append(words)
    if not topic_words:
        return 0.0
    cm = CoherenceModel(topics=topic_words, texts=texts_tokenized, dictionary=dictionary, coherence="c_v")
    return cm.get_coherence()


if __name__ == "__main__":
    input_path = "/Users/o4o4/Desktop/Project/data/sentiment/review_sentiment_analysis_simplified.csv"
    out_csv = "/Users/o4o4/Desktop/v4_result/topic/bertopic_result.csv"
    out_model_dir = "/Users/o4o4/Desktop/v4_result/topic/bertopic_model_functional"

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    os.makedirs(out_model_dir, exist_ok=True)

    # Load data
    filtered_reviews = pd.read_csv(input_path)

    # Preprocess
    filtered_reviews["processed_text"] = filtered_reviews["review"].apply(
        lambda t: preprocess_for_bertopic(str(t), master_blacklist)
    )

    # Vectorizer
    vectorizer_model = CountVectorizer(stop_words="english", min_df=2)

    # Tokenization for coherence evaluation
    texts_to_process = filtered_reviews["processed_text"].tolist()
    tokenized_docs = [word_tokenize(doc) for doc in texts_to_process]
    dictionary = Dictionary(tokenized_docs)

    # UMAP/HDBSCAN/BERTopic config
    umap_model = UMAP(n_neighbors=15, n_components=15, min_dist=0.00, metric="cosine", random_state=42)
    cluster_range = [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]


    best_model = None
    best_topics = None
    best_score = -np.inf

    print("Evaluating coherence scores for different min_cluster_size values...\n")

    for size in cluster_range:
        hdbscan_model = HDBSCAN(min_cluster_size=size, min_samples=15, prediction_data=True)
        topic_model = BERTopic(
            language="english",
            calculate_probabilities=False,
            vectorizer_model=vectorizer_model,
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            verbose=False
        )
        topics, _ = topic_model.fit_transform(texts_to_process)
        score = compute_coherence(topic_model, tokenized_docs, dictionary)
        print(f"min_cluster_size = {size:<3} → coherence score = {score:.4f}")
        if score > best_score:
            best_score = score
            best_model = topic_model
            best_topics = topics

    if best_model is None:
        raise RuntimeError("No valid BERTopic model was produced.")

    # Save results and model
    filtered_reviews["bertopic_topic"] = best_topics
    filtered_reviews.to_csv(out_csv, index=False)
    best_model.save(out_model_dir, serialization="safetensors")

    # Visualization (optional)
    topic_info_df = best_model.get_topic_info().sort_values("Topic")
    new_custom_labels = []
    for _, row in topic_info_df.iterrows():
        topic_id = row["Topic"]
        original_name = row["Name"]
        if topic_id == -1:
            new_custom_labels.append(original_name)
        else:
            parts = original_name.split("_", 1)
            new_id = topic_id + 1
            label = f"{new_id}_{parts[1]}" if len(parts) > 1 else f"{new_id}_{original_name}"
            new_custom_labels.append(label)
    best_model.set_topic_labels(new_custom_labels)
    fig_topics = best_model.visualize_topics()
    fig_barchart = best_model.visualize_barchart(top_n_topics=20)
    fig_hierarchy = best_model.visualize_hierarchy(custom_labels=True)
    fig_topics.show()
    fig_barchart.show()
    fig_hierarchy.show()



