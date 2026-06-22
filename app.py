# app.py
import os
import sys
import streamlit as st
import joblib

# Ensure Python can find our preprocessing script inside the src/ folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))
from preprocess import clean_text
w
# 1. Page Configuration
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🕵️‍♂️",
    layout="centered"
)

# 2. Cached Resource Loader (Loads model once so your app stays fast)
@st.cache_resource
def load_ml_components():
    # Dynamically find paths whether running locally or deployed
    model_path = 'models/fake_news_model.joblib'
    vectorizer_path = 'models/tfidf_vectorizer.joblib'
    
    if not os.path.exists(model_path):
        model_path = '../models/fake_news_model.joblib'
        vectorizer_path = '../models/tfidf_vectorizer.joblib'
        
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer

# Attempt to load components
try:
    model, vectorizer = load_ml_components()
except FileNotFoundError:
    st.error("Model files not found! Make sure you ran `python src/train.py` first.")
    st.stop()

# 3. User Interface Design
st.title("🕵️‍♂️ Real-Time Fake News Detector")
st.markdown("""
This full-stack machine learning application utilizes a **Passive-Aggressive Classifier** baseline 
and custom **TF-IDF text tokenization** to analyze linguistic patterns and flag potential misinformation.
""")
st.write("---")

# Text input box
user_input = st.text_area(
    "Paste the body text or headline of a news article below:",
    height=250,
    placeholder="Type or paste text here (e.g., political statements, breaking news)..."
)

# 4. Run Prediction Pipeline
if st.button("Analyze Article Structure", type="primary"):
    if user_input.strip() == "":
        st.warning("⚠️ Please paste some text before analyzing.")
    else:
        with st.spinner("Processing text and running inference..."):
            
            cleaned = clean_text(user_input)
            
           
            if cleaned == "":
                st.error("The text entered contains no valid words for analysis after token cleaning.")
            else:
               
                vectorized_text = vectorizer.transform([cleaned])
                
                # Get Prediction (0 = Real, 1 = Fake)
                prediction = model.predict(vectorized_text)[0]
                
                # Display Results
                st.markdown("### 📊 Classification Result")
                if prediction == 1:
                    st.error("🚨 **Prediction: Likely FAKE NEWS**")
                    st.markdown("""
                    **Analysis Summary:** The structural framework, phrase tracking, and vocabulary density 
                    in this text strongly correlate with patterns found in documented misinformation datasets.
                    """)
                else:
                    st.success("**Prediction: Likely REAL NEWS**")
                    st.markdown("""
                    **Analysis Summary:** The linguistic formatting, contextual flow, and syntax alignment 
                    reflect typical verifiable journalistic integrity practices.
                    """)

st.write("---")
st.caption("Developed as an end-to-end Machine Learning Resume Portfolio Project.")