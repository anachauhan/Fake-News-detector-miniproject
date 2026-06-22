import os
import pandas as pd 
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score , classification_report, confusion_matrix

from preprocess import clean_text

def run_training():
    dataset_path = 'E:/fake-news-detector/data/news_dataset.csv'
    model_dir = 'E:/fake-news-detector/models'

    if not os.path.exists(dataset_path):
        dataset_path = 'E:/fake-news-detector/data/news_dataset.csv'
        model_dir = 'E:/fake-news-detector/models'
    
    print("Step 1. Loading combined dataset ----")
    df = pd.read_csv(dataset_path)

    print("Step 2. Running Text Preprocessing....")
    df['cleaned_text'] = df['text'].apply(clean_text)

    df = df[df['cleaned_text'] != ""]    # cleaning the completely blank rows

    X = df['cleaned_text']
    y = df['label']

    print("Step 3. Splitting the training & testing data")
    X_train , X_test , y_train , y_test = train_test_split(X, y , test_size = 0.2 , random_state = 42)


    print("Step 4. Text to num. conversion (TF-IDF Vectorizer)....")
    tfidf_vectorizer = TfidfVectorizer(max_df = 0.7 , stop_words='english')
    X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
    X_test_tfidf = tfidf_vectorizer.transform(X_test)


    print("Step 5. Training Passive Aggressive Classifier....")
    pac = PassiveAggressiveClassifier(max_iter = 50 , random_state=42)
    pac.fit(X_train_tfidf , y_train)

    print("Step 6 . Evaluating model performance....")
    y_pred = pac.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test , y_pred)
    print(f"Accuracy : {accuracy*100:.2f}%")

    print("Classification report :")
    print(classification_report(y_test , y_pred , target_names=['Real (0)', 'Fake (1)']))

    print("Step 7. Exporting ML artifacts for production UI ....")
    os.makedirs(model_dir , exist_ok=True)
    joblib.dump(pac , os.path.join(model_dir , 'fake_news_model.joblib'))
    joblib.dump(tfidf_vectorizer, os.path.join(model_dir , 'tfidf_vectorizer.joblib'))
    print("Artifacts saved successfully in the 'models/' folder!")


if __name__ == "__main__":
    run_training()
