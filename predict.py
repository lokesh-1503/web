import pickle
import os

script_dir = os.path.dirname(os.path.abspath(__file__))

# Load model
model = pickle.load(open(os.path.join(script_dir, "Model/model.pkl"), "rb"))
vectorizer = pickle.load(open(os.path.join(script_dir, "Model/vectorizer.pkl"), "rb"))

def predict_category(text):
    text_vector = vectorizer.transform([text])
    prediction = model.predict(text_vector)
    return prediction[0]

# Test
print(predict_category("amazon"))
print(predict_category("watch"))
