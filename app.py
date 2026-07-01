from flask import Flask, render_template, request
import joblib
import nltk
import string

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download stopwords (only first time)
nltk.download("stopwords")

app = Flask(__name__)

# Load model and vectorizer
model = joblib.load("models/spam_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

ps = PorterStemmer()
stop_words = set(stopwords.words("english"))

# Preprocessing function
def preprocess(text):
    text = text.lower()
    text = ''.join(char for char in text if char not in string.punctuation)
    words = text.split()
    words = [ps.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""

    if request.method == "POST":
        email = request.form["email"]
        cleaned_email = preprocess(email)
        vector = vectorizer.transform([cleaned_email])
        result = model.predict(vector)

        if result[0] == 1:
            prediction = "🚫 Spam Email"
        else:
            prediction = "✅ Not Spam"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)