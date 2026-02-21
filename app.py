import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme()

# 1) Load data
df = pd.read_csv("IMDB Dataset.csv")

# 2) Quick inspection
print("Shape:", df.shape)
print(df.head())
print(df.info())

# 3) Check missing values
print("\nMissing values:\n", df.isna().sum())

# 4) Sentiment distribution
print("\nSentiment counts:\n", df["sentiment"].value_counts())

plt.figure()
sns.countplot(data=df, x="sentiment")
plt.title("Sentiment distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()

# 5) Review length analysis (characters + words)
df["review_len_chars"] = df["review"].astype(str).apply(len)
df["review_len_words"] = df["review"].astype(str).apply(lambda x: len(x.split()))

print("\nReview length (chars) summary:\n", df["review_len_chars"].describe())
print("\nReview length (words) summary:\n", df["review_len_words"].describe())

plt.figure()
sns.histplot(df["review_len_words"], bins=60, kde=False)
plt.title("Distribution of review length (words)")
plt.xlabel("Words per review")
plt.ylabel("Count")
plt.show()

# 6) Compare lengths by sentiment
plt.figure()
sns.boxplot(data=df, x="sentiment", y="review_len_words")
plt.title("Review length (words) by sentiment")
plt.xlabel("Sentiment")
plt.ylabel("Words per review")
plt.show()

# 7) Encode labels (positive=1, negative=0)
df["label"] = df["sentiment"].map({"negative": 0, "positive": 1})
print("\nLabel mapping check:\n", df[["sentiment", "label"]].drop_duplicates())