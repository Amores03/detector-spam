# tests/test_dataset_utils.py
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing.dataset_utils import create_prep_dataset

X, y = create_prep_dataset("data/trec07p/full/index", 1)

print("Primeros textos:", X[:2])
print("Primeras etiquetas:", y[:2])
