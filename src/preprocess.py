import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

try:
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('stopwords')
    nltk.download('wordnet')


def clean_text(text):
    if not isinstance(text , str):
        return ""
    
    # removing standard publisher text "Washington"  (Reuters)-
    text = re.sub(r'^.*?\(Reuters\)\s*-\s*' , '',text)

    text = text.lower()

    #removing urls and hyperlinks
    text = re.sub(r'https?://\S+|www\.\S+', '' , text)

    #removing non-alpha values
    text = re.sub(r'[^a-zA-Z\s]', '' , text)

    #tokenization - splitting into words
    words = text.split()

    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))

    cleaned_words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]

    return " ".join(cleaned_words)

if __name__ == "__main__":
    sample_text = "WASHINGTON (Reuters) - The officials are running to https://reuters.com quickly"
    print("Before: " , sample_text)
    print("After: " , clean_text(sample_text))
