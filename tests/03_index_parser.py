import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing.index_utils import parse_index, parse_email

indexes = parse_index("data/trec07p/full/index", 20)

print("Index parseado:")
for idx in indexes:
    print(idx)

# print("\nProbando parse_email:")
# for idx in indexes:
#     parsed_email, label = parse_email(idx)
#     print("Label:", label)
#     print("Subject:", parsed_email["subject"])
#     print("Body (primeras 20 palabras):", parsed_email["body"][:20])
#     print("---")
