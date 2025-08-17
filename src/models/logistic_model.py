# src/ml/logistic_model.py
from sklearn.linear_model import LogisticRegression

def train_logistic_regression(X_train, y_train):
    """
    Entrena un modelo de Regresión Logística y lo devuelve.
    """
    clf = LogisticRegression()
    clf.fit(X_train, y_train)
    return clf

def predict_logistic_regression(clf, X_test):
    """
    Realiza predicciones con un modelo de Regresión Logística.
    """
    return clf.predict(X_test)
