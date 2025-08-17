import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing.vectorize_utils import create_vectorizer, vectorize_email
from src.preprocessing.parser import Parser
from src.preprocessing.index_utils import parse_index, parse_email

# 1️⃣ Inicializar parser
parser = Parser()

# 2️⃣ Cargar primeros 10 correos del index
indexes = parse_index("data/trec07p/full/index", 1)

# 3️⃣ Crear corpus para ajustar el vectorizer
corpus = []
for idx in indexes:
    parsed_email, label = parse_email(idx)
    text = " ".join(parsed_email['subject']) + " " + " ".join(parsed_email['body'])
    corpus.append(text)

# 4️⃣ Crear y ajustar vectorizer con todo el corpus
vectorizer = create_vectorizer(corpus)

# 5️⃣ Transformar un correo individual (ejemplo: primer correo)
parsed_email, label = parse_email(indexes[0])
X = vectorize_email(vectorizer, parsed_email)

# 6️⃣ Mostrar resultados
print("Label:", label)
print("Vector:", X.toarray())
print("Características:", vectorizer.get_feature_names_out())
