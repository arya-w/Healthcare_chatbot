import json
import pickle
import random
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# -----------------------------
# 1. Load intents.json
# -----------------------------
with open("intents.json", "r") as f:
    data = json.load(f)

texts = []      # patterns
labels = []     # tags

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        texts.append(pattern)
        labels.append(intent["tag"])

# -----------------------------
# 2. Vectorize text (TF-IDF)
# -----------------------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

# -----------------------------
# 3. Encode labels
# -----------------------------
unique_tags = list(set(labels))
tag_to_id = {tag: idx for idx, tag in enumerate(unique_tags)}
id_to_tag = {idx: tag for tag, idx in tag_to_id.items()}

y = np.array([tag_to_id[label] for label in labels])

# -----------------------------
# 4. Train a classifier
# -----------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# -----------------------------
# 5. Save the model
# -----------------------------
with open("chatbot_model.pkl", "wb") as f:
    pickle.dump({
        "model": model,
        "vectorizer": vectorizer,
        "tag_to_id": tag_to_id,
        "id_to_tag": id_to_tag
    }, f)

print("Chatbot model trained and saved as chatbot_model.pkl")
