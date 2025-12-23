from flask import Flask, request
import pandas as pd
import re
import nltk
import os
import sqlite3
from PyPDF2 import PdfReader

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

nltk.download('stopwords')

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# -------------------------------
# DATABASE SETUP
# -------------------------------
conn = sqlite3.connect("resumes.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS resumes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT,
    category TEXT
)
""")
conn.commit()

# -------------------------------
# TRAIN MODEL
# -------------------------------
data = pd.read_csv("resume_dataset.csv")

def clean_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.lower()
    words = text.split()
    words = [w for w in words if w not in stopwords.words('english')]
    return " ".join(words)

data['cleaned'] = data['Resume_str'].apply(clean_text)

tfidf = TfidfVectorizer(max_features=1000)
X = tfidf.fit_transform(data['cleaned'])
y = data['Category']

model = MultinomialNB()
model.fit(X, y)

# -------------------------------
# WEB APP
# -------------------------------
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""

    if request.method == "POST":
        file = request.files["resume"]

        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            reader = PdfReader(filepath)
            resume_text = ""

            for page in reader.pages:
                resume_text += page.extract_text()

            cleaned = clean_text(resume_text)
            vector = tfidf.transform([cleaned])
            prediction = model.predict(vector)[0]

            # Save to database
            cursor.execute(
                "INSERT INTO resumes (filename, category) VALUES (?, ?)",
                (file.filename, prediction)
            )
            conn.commit()

    return f"""
    <h2>Resume Classifier for HR</h2>
    <form method="post" enctype="multipart/form-data">
        <input type="file" name="resume" required>
        <br><br>
        <button type="submit">Upload & Classify</button>
    </form>
    <h3>Predicted Category: <b>{prediction}</b></h3>
    """

if __name__ == "__main__":
    app.run(debug=True)
