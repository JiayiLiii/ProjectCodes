import os
import pandas as pd

input_file = "/Users/o4o4/Desktop/code/review_sentiment_analysis.csv"
output_file = "/Users/o4o4/Desktop/code/sentiment/sentiment_by_attribute.csv"

attributes = [
    "Ad Experience", "Feature Access Strategy", "Audio Quality", "Podcast and Audiobook",
    "Subscription and Cancellation Process Experience", "Account Login", "Music Library size",
    "Playlist Functionality", "UI Design and Feature Placement", "System Stability",
    "Regional Availability", "Multi-Device Integration", "Personalized Recommendation",
    "Download Functionality", "Playback Experience", "lyric function", "Network Connectivity Issues"
]

topic_to_attribute = {
    0: "Ad Experience", 1: "Feature Access Strategy", 3: "Audio Quality", 4: "System Stability",
    5: "Podcast and Audiobook", 6: "Subscription and Cancellation Process Experience",
    7: "Account Login", 8: "Music Library size", 9: "Feature Access Strategy",
    10: "UI Design and Feature Placement", 11: "Playlist Functionality", 12: "System Stability",
    13: "Regional Availability", 15: "Multi-Device Integration", 16: "Personalized Recommendation",
    19: "Download Functionality", 20: "Playback Experience", 22: "lyric function",
    23: "Network Connectivity Issues"
}

def expand_and_summarize(input_path: str, output_path: str, attribute_list: list[str]) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.read_csv(input_path)

    if "attribute" not in df.columns and "bertopic_topic" in df.columns:
        df["attribute"] = df["bertopic_topic"].map(topic_to_attribute)

    if "sentiment" not in df.columns and "sentiment_score" in df.columns:
        df = df.rename(columns={"sentiment_score": "sentiment"})

    df = df[df["attribute"].notna()].copy()
    df = df[df["sentiment"].notna()].copy()

    expanded = pd.pivot_table(
        df, index=df.index, columns="attribute", values="sentiment",
        fill_value=0, aggfunc="sum"
    )
    expanded.columns = [f"sentiment_{c}" for c in expanded.columns]
    final_df = pd.concat([df, expanded], axis=1)

    expected_cols = [f"sentiment_{attr}" for attr in attribute_list]
    for col in expected_cols:
        if col not in final_df.columns:
            final_df[col] = 0

    base_cols = df.columns.tolist()
    final_df = final_df.reindex(columns=base_cols + expected_cols)
    final_df.to_csv(output_path, index=False)

    # Average sentiment per attribute (descending)
    means = df.groupby("attribute")["sentiment"].mean().sort_values(ascending=False)
    for attr, val in means.items():
        print(f"{attr}: {val:.3f}")

    # Mean of means
    overall = means.mean()
    print(f"Overall mean of attribute means: {overall:.3f}")


if __name__ == "__main__":
    expand_and_summarize(input_file, output_file, attributes)
