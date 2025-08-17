import os
from src.preprocessing.parser import Parser  # Importamos el parser que ya creamos

DATASET_PATH = os.path.join("data", "trec07p")

def parse_index(path_to_index, n_elements):
    """
    Lee el archivo 'index' y devuelve una lista de diccionarios:
    [{'label': 'spam', 'email_path': '/ruta/al/email'}, ...]
    """
    ret_indexes = []
    index = open(path_to_index).readlines()
    for i in range(n_elements):
        mail = index[i].split(" ../")
        label = mail[0]
        path = mail[1][:-1]
        path_mail = path.split("/")[-1]
        ret_indexes.append({
            "label": label,
            "email_path": os.path.join(DATASET_PATH, os.path.join("data", path_mail))
        })
    return ret_indexes


def parse_email(index):
    """
    Usa el Parser para extraer subject y body de un email según el diccionario del index.
    Retorna (parsed_email, label)
    """
    p = Parser()
    pmail = p.parse(index["email_path"])
    return pmail, index["label"]
