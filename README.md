Project Title: Resume Classifier for HR

Description:
This project is a web-based Resume Classification system developed using Python,
Machine Learning, and Flask. Users upload resume PDFs, which are automatically
classified into job domains such as Data Analyst, Web Developer, HR, etc.

Features:
- Resume PDF upload
- Automatic job role classification
- Resume storage in database
- Categorized resume management

Technologies Used:
- Python
- Flask
- Machine Learning
- NLP
- TF-IDF
- Naive Bayes
- SQLite Database

How to Run:
1. Open Command Prompt in project folder
2. Run: python app.py
3. Open browser and go to http://127.0.0.1:5000/
4. Upload resume PDF to get classification

Database:
- SQLite (resumes.db)
- Stores resume filename and predicted category
