import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Download stopwords from NLTK (run once)
nltk.download('stopwords')

# File paths
train_path = r"C:\Users\Khushi Sharma\OneDrive\Desktop\all projects\Sentiment-Analysis-Model-ML-\twitter_training.csv"
test_path = r"C:\Users\Khushi Sharma\OneDrive\Desktop\all projects\Sentiment-Analysis-Model-ML-\twitter_validation.csv"

# Load datasets
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# Display first few rows of training data
print("Training Data Sample:")
print(train_df.head())

# Assuming the CSV structure:
# Column 0: ID
# Column 1: Entity
# Column 2: Sentiment
# Column 3: Tweet text
train_df.columns = ['ID', 'Entity', 'Sentiment', 'Tweet']
test_df.columns = ['ID', 'Entity', 'Sentiment', 'Tweet']

# Function to clean text
def clean_text(text):
    text = re.sub(r'http\S+', '', text)  # Remove URLs
    text = re.sub(r'@\w+', '', text)     # Remove mentions
    text = re.sub(r'#\w+', '', text)     # Remove hashtags
    text = re.sub(r'[^A-Za-z\s]', '', text)  # Remove special characters
    text = text.lower()                  # Lowercase
    text = ' '.join([word for word in text.split() if word not in stopwords.words('english')])
    return text

# Clean tweets
train_df['Clean_Tweet'] = train_df['Tweet'].astype(str).apply(clean_text)
test_df['Clean_Tweet'] = test_df['Tweet'].astype(str).apply(clean_text)

# Vectorize text data
vectorizer = CountVectorizer()
X_train = vectorizer.fit_transform(train_df['Clean_Tweet'])
X_test = vectorizer.transform(test_df['Clean_Tweet'])

y_train = train_df['Sentiment']
y_test = test_df['Sentiment']

# Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Test with a custom tweet
sample_tweet = ["I love this product!"]
sample_tweet_clean = [clean_text(sample_tweet[0])]
sample_vectorized = vectorizer.transform(sample_tweet_clean)
print("\nSample Prediction:", model.predict(sample_vectorized)[0])
