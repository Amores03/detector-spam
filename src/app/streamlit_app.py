import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import streamlit as st
from src.preprocessing.dataset_utils import create_prep_dataset
from src.preprocessing.vectorize_utils import create_vectorizer, vectorize_email
from src.preprocessing.parser import Parser
from src.models.logistic_model import train_logistic_regression, predict_logistic_regression
from sklearn.metrics import accuracy_score
import time

st.set_page_config(page_title="Detector de SPAM", layout="wide")
st.title("🚀 Detector de SPAM con Regresión Logística")

# --- Sidebar: configuración ---
st.sidebar.header("Configuración")
num_emails = st.sidebar.slider(
    "Cantidad de correos a procesar:", min_value=10, max_value=15000, value=100, step=10
)

# --- Área de logs tipo terminal ---
log_area = st.empty()
progress_bar = st.progress(0)

# --- Paso 1: Leer y procesar correos ---
# --- Paso 1: Leer y procesar correos ---
if st.button("📥 Leer y procesar correos"):
    log_area.text("Iniciando procesamiento de correos...\n")
    progress_bar.progress(0)
    # LECTURA UNA SOLA VEZ
    X, y = create_prep_dataset("data/trec07p/full/index", num_emails)
    progress_bar.progress(100)

    st.session_state['X'] = X
    st.session_state['y'] = y
    log_area.text(f"✅ {len(X)} correos procesados correctamente.")
    st.success("📄 Primeros 3 correos procesados:")
    for i, email_text in enumerate(X[:3], 1):
        st.code(email_text[:200] + "...")


# --- Paso 2: Vectorizar y entrenar modelo ---
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pandas as pd

# Slider de umbral en la barra lateral (0.5 por defecto)
threshold = st.sidebar.slider("Umbral (probabilidad de SPAM)", 0.3, 0.9, 0.5, 0.01)

# --- Paso 2: Vectorizar y entrenar modelo ---
if st.button("⚡ Vectorizar y entrenar modelo"):
    if 'X' not in st.session_state:
        st.warning("Primero debes procesar los correos.")
    else:
        log_area.text("Vectorizando y entrenando modelo...\n")

        # División estratificada 80/20
        X_train, X_test, y_train, y_test = train_test_split(
            st.session_state['X'], st.session_state['y'],
            test_size=0.2, stratify=st.session_state['y'], random_state=42
        )

        # Vectorización
        progress_bar.progress(10)
        vectorizer = create_vectorizer(X_train)
        X_train_vec = vectorizer.transform(X_train)
        X_test_vec = vectorizer.transform(X_test)
        progress_bar.progress(40)

        # Entrenamiento con pesos y más iteraciones
        clf = LogisticRegression(class_weight='balanced', max_iter=1000, n_jobs=None)  # n_jobs si tu versión lo soporta
        clf.fit(X_train_vec, y_train)
        progress_bar.progress(70)

        # Predicción con umbral ajustable
        proba = clf.predict_proba(X_test_vec)
        # índice de la clase 'spam' para tomar la prob
        spam_idx = list(clf.classes_).index('spam')
        y_pred_thresh = ['spam' if p[spam_idx] >= threshold else 'ham' for p in proba]

        acc = accuracy_score(y_test, y_pred_thresh)
        progress_bar.progress(100)

        # Guardar en session_state
        st.session_state['vectorizer'] = vectorizer
        st.session_state['clf'] = clf
        st.session_state['X_test_vec'] = X_test_vec
        st.session_state['y_test'] = y_test
        st.session_state['y_pred'] = y_pred_thresh
        st.session_state['proba'] = proba
        st.session_state['classes'] = list(clf.classes_)
        st.session_state['threshold'] = threshold

        log_area.text(f"✅ Modelo entrenado correctamente.\nAccuracy: {acc:.3f}")
        st.success(f"🎯 Accuracy en el conjunto de prueba (umbral {threshold:.2f}): {acc:.3f}")

        # Tabla comparativa Real vs Predicción
        df_results = pd.DataFrame({
            "Correo #": list(range(1, len(y_test)+1)),
            "Etiqueta real": y_test,
            "Predicción del modelo": y_pred_thresh
        })
        st.subheader("📊 Comparación: Etiqueta real vs Predicción")
        st.dataframe(df_results, use_container_width=True)


# --- Paso 3: Probar un correo individual ---
st.subheader("✉️ Probar un correo individual")

# Opción 1: Pegar el correo
user_email_text = st.text_area("O pega aquí el contenido del correo:", "")

# Opción 2: Subir un archivo
uploaded_file = st.file_uploader("O sube un correo (archivo inmail.X):")  # sin type

# Leer el contenido del archivo si se sube
if uploaded_file is not None:
    try:
        # Leer el contenido como texto, ignorando errores de codificación
        user_email_file = uploaded_file.read().decode("utf-8", errors="ignore")
        st.info("Archivo cargado correctamente.")
    except Exception as e:
        st.error(f"No se pudo leer el archivo: {e}")
        user_email_file = ""
else:
    user_email_file = ""

# Botón para predecir
if st.button("🔍 Predecir correo"):
    # Decidir qué contenido usar
    email_content = user_email_file if user_email_file else user_email_text

    if 'X' not in st.session_state or 'vectorizer' not in st.session_state or 'clf' not in st.session_state:
        st.warning("Primero debes procesar y entrenar el modelo.")
    elif email_content.strip() == "":
        st.warning("Ingresa el contenido del correo o sube un archivo.")
    else:
        log_area.text("Procesando correo para predicción...\n")
        parser = Parser()
        parsed_email = {"subject": [], "body": parser.tokenize(email_content)}
        X_vec = vectorize_email(st.session_state['vectorizer'], parsed_email)

        # --- Predicción con probabilidad ---
        proba = st.session_state['clf'].predict_proba(X_vec)
        spam_idx = st.session_state['classes'].index('spam') if 'classes' in st.session_state else list(st.session_state['clf'].classes_).index('spam')
        p_spam = float(proba[0][spam_idx])
        pred_label = 'spam' if p_spam >= st.session_state.get('threshold', 0.5) else 'ham'

        log_area.text(f"✅ Predicción realizada: {pred_label} (p_spam={p_spam:.3f})")
        st.success(f"Predicción: **{pred_label}**  |  Probabilidad SPAM: **{p_spam:.3f}**  |  Umbral: **{st.session_state.get('threshold', 0.5):.2f}**")

if st.sidebar.button("🔄 Reiniciar datos y modelo"):
    st.session_state.clear()
    st.rerun()

