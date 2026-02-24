from flask import Flask, request, jsonify
import pickle
import os

app = Flask(__name__)

script_dir = os.path.dirname(os.path.abspath(__file__))
model = pickle.load(open(os.path.join(script_dir, "Model/model.pkl"), "rb"))
vectorizer = pickle.load(open(os.path.join(script_dir, "Model/vectorizer.pkl"), "rb"))

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    text = data["text"]

    vec = vectorizer.transform([text])
    category = model.predict(vec)[0]

    return jsonify({
        "category": category
    })

if __name__ == "__main__":
    app.run(debug=True)
