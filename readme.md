# Real-Time Fake News Detector

A Full-Stack Machine Learning application that utilizes Natural Language Processing (NLP) and a high-performance **Passive-Aggressive Classifier** baseline to analyze linguistic patterns and flag potential text-based misinformation in real time.

**[Live Web App Demo Link](https://fake-news-detector-miniproject-777.streamlit.app/)**

---

## Project Overview

This repository demonstrates an end-to-end data science lifecycle—moving from messy, raw text corpora to an interactive user interface. Rather than relying on historical fact databases, this system focuses on **stylometric and linguistic pattern analysis**. It detects structural features common to fake news, such as sensationalism, high emotional bias, and typical clickbait patterns.

### Key Features
* **Production-Grade NLP Pipeline:** Strips URLs, noise, and punctuation; handles stop-word removal; and applies lemmatization to extract vocabulary roots.
* **Leakage/Bias Prevention:** Custom token scrubbing specifically removes known publisher biases (such as the standard Reuters string tags) to prevent the model from cheating.
* **Ultra-Fast Baseline Inference:** Utilizes a Passive-Aggressive Classifier trained via TF-IDF vectorization, offering lightning-fast CPU training (< 60s) with high classification metrics.
* **Interactive Web Front-End:** Built with Streamlit, enabling users to copy-paste live articles or headlines and obtain instantaneous authenticity tracking.

---

## Tech Stack & Dependencies

* **Language:** Python 3.10+
* **Data Processing:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn
* **Natural Language Processing:** NLTK, Regular Expressions (Regex)
* **Model Serialization:** Joblib
* **Application Interface:** Streamlit

---

## Repository Structure

```text
fake-news-detector/
│
├── data/                  # Local directory for raw and parsed CSV data
├── models/                # Serialized production ML artifacts (.joblib)
├── notebooks/             # Exploratory Data Analysis (EDA) & prototypes
├── src/                   # Core modular backend scripts
│   ├── preprocess.py      # Linguistic cleaning & tokenization engine
│   └── train.py           # Model training and validation pipeline
├── app.py                 # Streamlit web interface engine
├── requirements.txt       # Python application package dependencies
└── README.md              # Documentation