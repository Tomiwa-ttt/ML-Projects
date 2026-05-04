# %% [markdown]
# # Sentiment Analysis of Financial News Headlines
# ## This task tests your ability to apply NLP techniques you've learnt to classify a news headline containing financial information into either one of the sentiments (Positive, Negative or Neutral)

# %% [markdown]
# ### Dataset:
# https://raw.githubusercontent.com/subashgandyer/datasets/main/financial_news_headlines_sentiment.csv

# %% [markdown]
# ## Max Marks without Bonus attempted: 80 points
# ## Max Marks with Bonus: 100 points
# - ### Bonus: 20 points

# %% [markdown]
# ### Steps
# - 1. Download the dataset
# - 2. Load the dataset
# - 3. Explore the dataset (Exploratory Data Analysis)
# - 4. Clean the data
# - 5. Apply SMOTE for imbalanced data [Optional] --> Carries Bonus Marks
# - 6. Build a BoW model
# - 7. Build a Tf-Idf model
# - 8. Split train and test data
# - 9. Use one ML Classifying algorithm to classify the finanical news headline data
# - 10. Use another ML classifying algorithm to classify them
# - 11. Plot Confusion matrix 

# %%

import pandas as pd
import numpy as np
import re
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
 
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)
from imblearn.over_sampling import SMOTE
 
warnings.filterwarnings("ignore")

# %% [markdown]
# ## 1. Download the dataset [1 point]

# %%
import urllib.request
import os
 
URL = (
    "https://raw.githubusercontent.com/subashgandyer/datasets/"
    "main/financial_news_headlines_sentiment.csv"
)
LOCAL_FILE = "financial_news_headlines_sentiment.csv"
 
try:
    urllib.request.urlretrieve(URL, LOCAL_FILE)
    print(f"Dataset downloaded successfully from:\n  {URL}")
    print(f"Saved to: {LOCAL_FILE}")
except Exception as e:
    print(f"Download failed ({e}). Using pre-existing local file if available.")
 
if not os.path.exists(LOCAL_FILE):
    raise FileNotFoundError(
        f"'{LOCAL_FILE}' not found. Please download it manually."
    )
 
 
 

# %% [markdown]
# ## 2. Load the dataset [1 point]

# %%
print("STEP 2 – Load the Dataset")
 
# The CSV has no header row; first column = sentiment, second = headline
df = pd.read_csv(LOCAL_FILE, header=None, names=["sentiment", "headline"],
                 encoding="latin-1")
 
print(f"Dataset loaded successfully from: {LOCAL_FILE}")
print(f"Dataset shape: {df.shape}")
print(df.head())
 

# %% [markdown]
# ## 3. Explore the dataset [10 points]

# %%
print("STEP 3 – Exploratory Data Analysis")
 
print("\n--- First 5 rows ---")
print(df.head())
 
print("\n--- Dataset Info ---")
print(df.info())
 
print("\n--- Descriptive Statistics ---")
print(df.describe(include="all"))
 
print("\n--- Sentiment Class Distribution ---")
class_counts = df["sentiment"].value_counts()
print(class_counts)
print(f"\nClass balance (%):\n{(class_counts / len(df) * 100).round(2)}")
 
print("\n--- Missing Values ---")
print(df.isnull().sum())
 
print("\n--- Headline Length Statistics ---")
df["headline_length"] = df["headline"].apply(lambda x: len(str(x).split()))
print(df.groupby("sentiment")["headline_length"].describe())
 
# Plot class distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
 
axes[0].bar(class_counts.index, class_counts.values,
            color=["steelblue", "salmon", "mediumseagreen"])
axes[0].set_title("Sentiment Class Distribution")
axes[0].set_xlabel("Sentiment")
axes[0].set_ylabel("Count")
for i, v in enumerate(class_counts.values):
    axes[0].text(i, v + 10, str(v), ha="center", fontweight="bold")
 
df.groupby("sentiment")["headline_length"].mean().plot(
    kind="bar", ax=axes[1], color=["steelblue", "salmon", "mediumseagreen"],
    rot=0
)
axes[1].set_title("Average Headline Word Count by Sentiment")
axes[1].set_xlabel("Sentiment")
axes[1].set_ylabel("Avg Word Count")
 
plt.tight_layout()
plt.show()
plt.close()

# %% [markdown]
# ## 4. Clean the data [5 points]

# %%
print("STEP 4 – Data Cleaning")
 
def clean_text(text):
    """
    Cleans a headline string:
      - Lowercase
      - Remove special characters / punctuation
      - Remove extra whitespace
      - Strip leading/trailing spaces
    """
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)   # keep only alphanumeric
    text = re.sub(r"\s+", " ", text).strip()    # collapse whitespace
    return text
 
df["clean_headline"] = df["headline"].apply(clean_text)
df["sentiment"] = df["sentiment"].str.strip().str.lower()
 
# Drop duplicates and rows with empty headlines
before = len(df)
df.drop_duplicates(subset=["clean_headline"], inplace=True)
df = df[df["clean_headline"].str.len() > 0]
after = len(df)
print(f"Rows before cleaning: {before}  |  After cleaning: {after}")
print(f"Duplicates removed: {before - after}")
print("\nSentiment distribution after cleaning:")
print(df["sentiment"].value_counts())
 
print("\nSample cleaned headlines:")
print(df[["headline", "clean_headline"]].head(5).to_string(index=False))
 
X = df["clean_headline"]
y = df["sentiment"]
 

# %% [markdown]
# ## 6. BoW model [15 points]

# %%
print("STEP 6 – Bag-of-Words (BoW) Feature Extraction")
 
bow_vectorizer = CountVectorizer(stop_words="english", max_features=5000)
X_bow = bow_vectorizer.fit_transform(X)
print(f"BoW feature matrix shape: {X_bow.shape}")
print(f"Sample BoW features: {bow_vectorizer.get_feature_names_out()[:10].tolist()}")


# %% [markdown]
# ## 7. Tf-idf model [15 points]

# %%

print("STEP 7 – TF-IDF Feature Extraction")
 
tfidf_vectorizer = TfidfVectorizer(stop_words="english", max_features=5000,
                                   ngram_range=(1, 2))
X_tfidf = tfidf_vectorizer.fit_transform(X)
print(f"TF-IDF feature matrix shape: {X_tfidf.shape}")
print(f"Sample TF-IDF features: {tfidf_vectorizer.get_feature_names_out()[:10].tolist()}")

# %% [markdown]
# ## 5. SMOTE (Imbalanced dataset) [OPTIONAL] BONUS [20 points]
# Hint: Use **imblearn** library

# %%
print("\n" + "=" * 60)
print("STEP 5 – SMOTE (Bonus): Handling Class Imbalance")
print("=" * 60)
 
from sklearn.preprocessing import LabelEncoder
 
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f"Label mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")
 
print("\nClass distribution BEFORE SMOTE:")
unique, counts = np.unique(y_encoded, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  {le.inverse_transform([u])[0]}: {c}")
 
smote = SMOTE(random_state=42)
 
# Apply SMOTE on BoW features
X_bow_smote, y_bow_smote = smote.fit_resample(X_bow, y_encoded)
print("\nClass distribution AFTER SMOTE (BoW):")
unique, counts = np.unique(y_bow_smote, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  {le.inverse_transform([u])[0]}: {c}")
 
# Apply SMOTE on TF-IDF features
X_tfidf_smote, y_tfidf_smote = smote.fit_resample(X_tfidf, y_encoded)
print("\nClass distribution AFTER SMOTE (TF-IDF):")
unique, counts = np.unique(y_tfidf_smote, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  {le.inverse_transform([u])[0]}: {c}")
 


# %% [markdown]
# ## 8. Split train test data [3 points]

# %%
 # BoW splits (SMOTE-balanced)
X_bow_train, X_bow_test, y_bow_train, y_bow_test = train_test_split(
    X_bow_smote, y_bow_smote, test_size=0.2, random_state=42, stratify=y_bow_smote
)
 
# TF-IDF splits (SMOTE-balanced)
X_tfidf_train, X_tfidf_test, y_tfidf_train, y_tfidf_test = train_test_split(
    X_tfidf_smote, y_tfidf_smote, test_size=0.2, random_state=42, stratify=y_tfidf_smote
)
 
print(f"BoW   – Train: {X_bow_train.shape}  |  Test: {X_bow_test.shape}")
print(f"TF-IDF – Train: {X_tfidf_train.shape}  |  Test: {X_tfidf_test.shape}")
 

# %% [markdown]
# ## 9. Classification Algorithm [10 points]
# - Train
# - Predict

# %%
def train_evaluate(model, X_train, X_test, y_train, y_test, label_encoder,
                   title=""):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n  Accuracy: {acc:.4f}")
    print(f"\n  Classification Report:\n"
          f"{classification_report(y_test, y_pred, target_names=label_encoder.classes_)}")
    return y_pred, acc



print("STEP 9 – Classification Algorithm 1: Multinomial Naive Bayes")
 
nb = MultinomialNB()
 
print("\n[NB + BoW]")
nb_bow_pred, nb_bow_acc = train_evaluate(
    MultinomialNB(), X_bow_train, X_bow_test, y_bow_train, y_bow_test, le,
    title="NB + BoW"
)
 
print("\n[NB + TF-IDF]")
nb_tfidf_pred, nb_tfidf_acc = train_evaluate(
    MultinomialNB(), X_tfidf_train, X_tfidf_test, y_tfidf_train, y_tfidf_test, le,
    title="NB + TF-IDF"
)

# %% [markdown]
# ## 10. Another Classification Algorithm [10 points]
# - Train
# - Predict

# %%
print("STEP 10 – Classification Algorithm 2: Logistic Regression")
 
print("\n[LR + BoW]")
lr_bow_pred, lr_bow_acc = train_evaluate(
    LogisticRegression(max_iter=1000, random_state=42),
    X_bow_train, X_bow_test, y_bow_train, y_bow_test, le,
    title="LR + BoW"
)
 
print("\n[LR + TF-IDF]")
lr_tfidf_pred, lr_tfidf_acc = train_evaluate(
    LogisticRegression(max_iter=1000, random_state=42),
    X_tfidf_train, X_tfidf_test, y_tfidf_train, y_tfidf_test, le,
    title="LR + TF-IDF"
)

# %% [markdown]
# ## 11. Confusion Matrixes for two classification algorithms and two feature extractor methods [10 points]

# %%
print("STEP 11 – Confusion Matrices")
 
labels = le.classes_
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Confusion Matrices – Financial News Sentiment Classifier",
             fontsize=14, fontweight="bold", y=1.01)
 
configs = [
    (nb_bow_pred,    y_bow_test,   f"Naive Bayes + BoW\n(Acc: {nb_bow_acc:.3f})",   axes[0][0]),
    (nb_tfidf_pred,  y_tfidf_test, f"Naive Bayes + TF-IDF\n(Acc: {nb_tfidf_acc:.3f})", axes[0][1]),
    (lr_bow_pred,    y_bow_test,   f"Logistic Regression + BoW\n(Acc: {lr_bow_acc:.3f})", axes[1][0]),
    (lr_tfidf_pred,  y_tfidf_test, f"Logistic Regression + TF-IDF\n(Acc: {lr_tfidf_acc:.3f})", axes[1][1]),
]
 
for pred, true, title, ax in configs:
    cm = confusion_matrix(true, pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax,
                linewidths=0.5, linecolor="gray")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
 
plt.tight_layout()
plt.show()
plt.close()



