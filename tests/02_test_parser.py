# tests/test_parser.py

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing.parser import Parser

parser = Parser()

email_path = "data/trec07p/data/inmail.12"
parsed_email = parser.parse(email_path)

# 6️⃣ Mostrar resultados paso a paso
print("Asunto tokenizado:", parsed_email["subject"])
print("Cuerpo tokenizado:", parsed_email["body"])
print("Tipo de contenido:", parsed_email["content_type"])
