# src/preprocessing/onehot_utils.py
from sklearn.preprocessing import OneHotEncoder

def create_onehot_encoder(corpus=None):
    """
    Crea un OneHotEncoder y lo ajusta a un corpus si se proporciona.
    corpus = lista de palabras o listas de palabras de cada email
    """
    enc = OneHotEncoder(handle_unknown='ignore')
    if corpus is not None:
        enc.fit(corpus)
    return enc

def onehot_email(enc, parsed_email):
    """
    Convierte un correo parseado (subject + body) en codificación one-hot.
    """
    prep_email = [[w] for w in parsed_email['subject'] + parsed_email['body']]
    return enc.transform(prep_email)
