# Email Spam Classifier

## Project Overview
This project builds a complete machine learning web application that classifies email text as either Spam or Not Spam (Ham) using Natural Language Processing (NLP) and a Multinomial Naive Bayes classifier.

## Features
- Data cleaning and preprocessing with NLTK
- TF-IDF feature extraction
- Train/test split and model evaluation
- Pickle-based model persistence
- Responsive Flask web app
- Modern UI with loading state and result styling

## Technologies Used
- Python 3
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn
- Flask
- HTML/CSS/JavaScript

## Folder Structure
```text
Email-Spam-Classifier/
│── data/
│   └── spam.csv
│── models/
│   ├── spam_model.pkl
│   └── tfidf_vectorizer.pkl
│── templates/
│   └── index.html
│── static/
│   ├── style.css
│   └── script.js
│── app.py
│── train_model.py
│── requirements.txt
│── README.md
│── .gitignore
```

## Installation
```bash
pip install -r requirements.txt
```

## How to Run
```bash
python train_model.py
python app.py
```
Then open your browser and visit http://127.0.0.1:5000/

## Sample Screenshots
- A polished landing page for entering email content
- A prediction result card showing Spam or Not Spam with confidence

## Future Improvements
- Add support for more advanced models such as Logistic Regression or SVM
- Improve preprocessing with lemmatization and custom stopword lists
- Add deployment support for Docker and cloud services
