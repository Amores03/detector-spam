import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing.dataset_utils import create_prep_dataset
from src.preprocessing.vectorize_utils import create_vectorizer, vectorize_email
from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd

# 1️⃣ Crear dataset
X_train, y_train = create_prep_dataset("data/trec07p/full/index", 100)

# 2️⃣ Vectorizar
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)

# 3️⃣ Visualizar en pandas
df = pd.DataFrame(X_train_vec.toarray(), columns=vectorizer.get_feature_names_out())
print(df.head())
