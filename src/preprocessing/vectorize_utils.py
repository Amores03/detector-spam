# src/preprocessing/vectorize_utils.py
from sklearn.feature_extraction.text import CountVectorizer

def create_vectorizer(corpus=None):
    """
    Crea un CountVectorizer y lo ajusta a un corpus si se proporciona.
    Retorna el vectorizer.
    """
    vectorizer = CountVectorizer()
    if corpus is not None:
        vectorizer.fit(corpus)
    return vectorizer

def vectorize_email(vectorizer, parsed_email):
    """
    Convierte un correo parseado (subject + body) en un vector numérico.
    """
    text = " ".join(parsed_email['subject']) + " " + " ".join(parsed_email['body'])
    return vectorizer.transform([text])
