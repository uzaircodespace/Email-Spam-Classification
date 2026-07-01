import pandas as pd
import nltk
import string
import joblib

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Download stopwords
nltk.download('stopwords')

# Load Dataset
df = pd.read_csv("dataset/spam.csv", encoding="latin-1")

# Keep only required columns
df = df[['v1', 'v2']]

# Rename columns
df.columns = ['label', 'message']

# Initialize Stemmer
ps = PorterStemmer()

# Load stopwords only once
stop_words = set(stopwords.words('english'))

# Text Preprocessing Function
def preprocess(text):
    # Convert to lowercase
    text = text.lower()

    # Remove punctuation
    text = ''.join(char for char in text if char not in string.punctuation)

    # Split into words
    words = text.split()

    # Remove stopwords and apply stemming
    words = [ps.stem(word) for word in words if word not in stop_words]

    return " ".join(words)

# Apply preprocessing
df["clean_message"] = df["message"].apply(preprocess)

# Encode labels
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

print("=" * 60)
print("First 5 Rows")
print("=" * 60)
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# TF-IDF Feature Extraction
vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(df["clean_message"])
y = df["label"]

print("\nTF-IDF Shape:", X.shape)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# Train Model
model = MultinomialNB()

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

# Save Model
joblib.dump(model, "models/spam_model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("\nModel Saved Successfully!")

print("\nProject Completed Successfully!")