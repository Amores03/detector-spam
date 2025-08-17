import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing.dataset_utils import create_prep_dataset
from src.preprocessing.vectorize_utils import create_vectorizer
from src.models.logistic_model import train_logistic_regression, predict_logistic_regression
from sklearn.metrics import accuracy_score

# 1️⃣ Crear dataset y separar entrenamiento y prueba
X, y = create_prep_dataset("data/trec07p/full/index", 1500)
X_train = X[:1000]
y_train = y[:1000]
X_test = X[1000:]
y_test = y[1000:]

# 2️⃣ Vectorización
vectorizer = create_vectorizer(X_train)
X_train_vec = vectorizer.transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 3️⃣ Entrenar
clf = train_logistic_regression(X_train_vec, y_train)

# 4️⃣ Predecir
y_pred = predict_logistic_regression(clf, X_test_vec)

# 5️⃣ Evaluar
print("Predicción:\n", y_pred)
print("\nEtiquetas reales:\n", y_test)
print('Accuracy: {:.3f}'.format(accuracy_score(y_test, y_pred)))
