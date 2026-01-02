import pandas as pd
import numpy as np
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, mean_absolute_error

# =============================
# 1. Load Dataset
# =============================
df = pd.read_csv("Data/ratings_electronics.csv", header=None)

# Dataset columns as per Kaggle
df.columns = ['user_id', 'product_id', 'rating', 'timestamp']

# Take only required columns
df = df[['product_id', 'rating']]

# Sample data to reduce load (VERY IMPORTANT)
df = df.sample(50000, random_state=42)

# =============================
# 2. Create Fake Review Text (for demo purpose)
# =============================
df['review'] = df['product_id'].astype(str)

# =============================
# 3. Text Cleaning
# =============================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z ]', '', text)
    return text

df['review'] = df['review'].apply(clean_text)

# =============================
# 4. Features & Labels
# =============================
X = df['review']
y = df['rating']

# =============================
# 5. Train Test Split
# =============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =============================
# 6. TF-IDF Vectorization
# =============================
vectorizer = TfidfVectorizer(max_features=3000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# =============================
# 7. Train SVM Model
# =============================
model = LinearSVC()
model.fit(X_train_tfidf, y_train)

# =============================
# 8. Prediction
# =============================
y_pred = model.predict(X_test_tfidf)

# =============================
# 9. Evaluation
# =============================
accuracy = accuracy_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("Model Accuracy:", accuracy)
print("Mean Absolute Error:", mae)
