# 📧 Email Spam Classification using Machine Learning

A Machine Learning web application that classifies emails as **Spam** or **Not Spam** using Natural Language Processing (NLP) and the **Multinomial Naive Bayes** algorithm. The application provides real-time predictions through a Flask web interface.

---

## 🚀 Features

* Classifies emails as **Spam** or **Not Spam**
* Text preprocessing using NLP
* Stopword removal and stemming with NLTK
* TF-IDF feature extraction
* Multinomial Naive Bayes classifier
* Flask-based web interface
* Fast and accurate predictions
* Trained model saved using Joblib

---

## 🛠️ Tech Stack

* Python
* Flask
* Scikit-learn
* Pandas
* NumPy
* NLTK
* Joblib
* HTML
* CSS
* Bootstrap

---

## 📂 Project Structure

```text
Email-Spam-Classification/
│
├── dataset/
│   └── spam.csv
│
├── models/
│   ├── spam_model.pkl
│   └── vectorizer.pkl
│
├── static/
│   └── style.css
│
├── templates/
│   └── index.html
│
├── app.py
├── train.py
├── predict.py
├── requirements.txt
├── Procfile
├── runtime.txt
└── README.md
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/uzaircodespace/Email-Spam-Classification.git
```

Move into the project folder:

```bash
cd Email-Spam-Classification
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment:

### Windows

```bash
venv\Scripts\activate
```

### macOS/Linux

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

Start the Flask server:

```bash
python app.py
```

Open your browser and visit:

```
http://127.0.0.1:5000
```

---

## 🧠 Machine Learning Workflow

1. Load the dataset
2. Clean the data
3. Preprocess email text
4. Remove stopwords
5. Apply stemming
6. Convert text to TF-IDF features
7. Train a Multinomial Naive Bayes model
8. Evaluate model performance
9. Save the trained model
10. Predict new email messages

---

## 📊 Model Performance

* Algorithm: **Multinomial Naive Bayes**
* Feature Extraction: **TF-IDF Vectorizer**
* Accuracy: **~97%**

---

## 📸 Application Preview

Add screenshots of your application here after deployment.

---

## 🔮 Future Improvements

* Deep Learning (LSTM/BERT)
* Email attachment analysis
* Multiple language support
* User authentication
* Prediction history
* Confidence score visualization

---

## 👨‍💻 Author

**Uzair Ahmad Khan**

* GitHub: https://github.com/uzaircodespace
* LinkedIn: Add your LinkedIn profile link here.

--
