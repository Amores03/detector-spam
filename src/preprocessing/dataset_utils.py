# src/preprocessing/dataset_utils.py
from src.preprocessing.index_utils import parse_index, parse_email

def create_prep_dataset(index_path, n_elements):
    """
    Genera un dataset listo para vectorización:
    - X: lista de textos (subject + body)
    - y: lista de etiquetas (spam/ham)
    """
    X = []
    y = []
    indexes = parse_index(index_path, n_elements)
    
    for i in range(n_elements):
        print("\rParsing email: {0}".format(i+1), end='')  # solo para feedback en consola
        try:
            mail, label = parse_email(indexes[i])
            X.append(" ".join(mail['subject']) + " ".join(mail['body']))
            y.append(label)
        except:
            pass
    print()  # salto de línea al terminar
    return X, y
