import pandas as pd
import re
import nltk
import pickle

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# 🔹 Load dataset
fake = pd.read_csv("Fake2Dataset.csv")
true = pd.read_csv("Clean2Dataset.csv")

fake["label"] = 0
true["label"] = 1

data = pd.concat([fake, true])
data = data.sample(frac=1, random_state=42)

# 🔹 Combine title + text
data["content"] = data["title"] + " " + data["text"]

# 🔹 Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

data["content"] = data["content"].apply(clean_text)

# 🔹 TF-IDF
vectorizer = TfidfVectorizer(max_df=100)
X = vectorizer.fit_transform(data["content"])
y = data["label"]

# 🔹 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 🔹 Train Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 🔹 Accuracy
pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred)

print("Model Accuracy:", accuracy)

# 🔹 Save model
pickle.dump(model, open("model2.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer2.pkl", "wb"))

print("Model saved successfully ✅")