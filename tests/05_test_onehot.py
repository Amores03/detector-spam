import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing.parser import Parser
from src.preprocessing.index_utils import parse_index, parse_email
from src.preprocessing.onehot_utils import create_onehot_encoder, onehot_email

# Inicializar parser
parser = Parser()

# Cargar primeros 10 correos
indexes = parse_index("data/trec07p/full/index", 1)

# Crear corpus para ajustar el OneHotEncoder
corpus = []
for idx in indexes:
    parsed_email, label = parse_email(idx)
    prep = [[w] for w in parsed_email['subject'] + parsed_email['body']]
    corpus.extend(prep)

# Ajustar el encoder
encoder = create_onehot_encoder(corpus)

# Transformar un correo individual
parsed_email, label = parse_email(indexes[0])
X = onehot_email(encoder, parsed_email)

# Mostrar resultados
print("Label:", label)
print("Features:", encoder.get_feature_names_out())
print("Values:\n", X.toarray())
