import joblib
import nltk
import string

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download stopwords
nltk.download('stopwords')

# Load saved model and vectorizer
model = joblib.load("models/spam_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

# Initialize stemmer
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

# Preprocessing function
def preprocess(text):
    text = text.lower()
    text = ''.join(char for char in text if char not in string.punctuation)
    words = text.split()
    words = [ps.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

# User input
email = input("Enter Email Message:\n")

# Preprocess
email = preprocess(email)

# Convert to TF-IDF
email_vector = vectorizer.transform([email])

# Predict
prediction = model.predict(email_vector)

if prediction[0] == 1:
    print("\nPrediction: SPAM EMAIL")
else:
    print("\nPrediction: NOT SPAM")