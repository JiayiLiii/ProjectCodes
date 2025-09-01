import os
import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

# Paths and constants
file_to_analyze = "/Users/o4o4/Desktop/code/sentiment/sentiment_by_attribute.csv"
output_dir = "/Users/o4o4/Desktop/code/importance_gain_lgbm_raw/"
os.makedirs(output_dir, exist_ok=True)

RATING_COLUMN = "rating"
FEATURE_PREFIX = "sentiment_"

# Load data
df = pd.read_csv(file_to_analyze)

# Features/target
feature_columns = [c for c in df.columns if c.startswith(FEATURE_PREFIX)]
if not feature_columns:
    raise ValueError(f"No feature columns starting with '{FEATURE_PREFIX}' were found.")
X = df[feature_columns]
y = df[RATING_COLUMN].apply(lambda r: 1 if r >= 4 else 0)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Hyperparameter tuning
param_grid = {
    "learning_rate": [0.01, 0.05, 0.1],
    "n_estimators": [200],
    "num_leaves": [31, 63],
}
base_model = lgb.LGBMClassifier(objective="binary", random_state=42)
grid_search = GridSearchCV(
    estimator=base_model,
    param_grid=param_grid,
    scoring="accuracy",
    cv=5,
    n_jobs=-1,
    verbose=0,
)
grid_search.fit(X_train, y_train)
model = grid_search.best_estimator_

# Evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy:.4f}")

# Confusion matrix
fig, ax = plt.subplots(figsize=(8, 6))
ConfusionMatrixDisplay.from_estimator(
    model, X_test, y_test, ax=ax, cmap="Blues", display_labels=["Low", "High"]
)
plt.title("Confusion Matrix - LightGBM (Tuned)")
plt.savefig(os.path.join(output_dir, "2class_lgbm_tuned_confusion_matrix.png"), bbox_inches="tight")
plt.close()

# SHAP importance (raw values)
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
if isinstance(shap_values, list) and len(shap_values) == 2:
    shap_values_for_analysis = shap_values[1]
else:
    shap_values_for_analysis = shap_values

mean_abs_shap = np.abs(shap_values_for_analysis).mean(axis=0)

# Save and print all SHAP values
importance_df = pd.DataFrame(
    {
        "feature": X_test.columns.str.replace(FEATURE_PREFIX, "topic_", regex=False),
        "mean_abs_shap": mean_abs_shap,
    }
).sort_values("mean_abs_shap", ascending=False)

print("\nAll Features SHAP Importance (Raw Values):")
print(importance_df.to_string(index=False))

importance_csv_path = os.path.join(output_dir, "2class_lgbm_shap_importance_raw.csv")
importance_df.to_csv(importance_csv_path, index=False)

# Plot raw SHAP importance
plot_data_raw = importance_df.sort_values("mean_abs_shap", ascending=True)
fig, ax = plt.subplots(figsize=(10, 8))
bars_raw = ax.barh(plot_data_raw["feature"], plot_data_raw["mean_abs_shap"])
ax.set_title("Feature Importance (Mean Absolute SHAP)")
ax.set_xlabel("Mean Absolute SHAP")
ax.set_ylabel("Feature")
plt.tight_layout()
for bar in bars_raw:
    w = bar.get_width()
    ax.text(w, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", ha="left", va="center")
raw_plot_path = os.path.join(output_dir, "2class_lgbm_shap_raw_importance_plot.png")
plt.savefig(raw_plot_path, bbox_inches="tight")
plt.close()
