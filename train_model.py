import pandas as pd
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Get the directory where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))

# Load dataset
data = pd.read_csv(os.path.join(script_dir, "dataset.csv"))

X = data["text"]
y = data["category"]

# Convert text to numbers
vectorizer = TfidfVectorizer()
X_vector = vectorizer.fit_transform(X)

# Train model
model = LogisticRegression()
model.fit(X_vector, y)

# Save model
pickle.dump(model, open(os.path.join(script_dir, "Model/model.pkl"), "wb"))
pickle.dump(vectorizer, open(os.path.join(script_dir, "Model/vectorizer.pkl"), "wb"))

print("✅ Model trained and saved!")
