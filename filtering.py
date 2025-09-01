import pandas as pd
from langdetect import detect, lang_detect_exception


google_review = pd.read_csv('/Users/o4o4/Desktop/Project/data/google_play_music_reviews.csv')

# Filtering
google_review['date'] = pd.to_datetime(google_review['date'])
google_review = google_review[
    (google_review['date'] >= '2025-01-01') &
    (google_review['review'].str.split().str.len() >= 10)
]

# retain only English reviews
def is_english(text):
    try:
        return detect(str(text)) == 'en'
    except lang_detect_exception.LangDetectException:
        return False

filtered_reviews = google_review[google_review['review'].apply(is_english)].copy()


filtered_reviews.to_csv('/Users/o4o4/Desktop/code/filtered_english_reviews.csv', index=False)
