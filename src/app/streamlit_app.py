import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import streamlit as st
from src.preprocessing.dataset_utils import create_prep_dataset
from src.preprocessing.vectorize_utils import create_vectorizer, vectorize_email
from src.preprocessing.parser import Parser
from sklearn.metrics import accuracy_score
import time

st.set_page_config(page_title="Detector de SPAM", layout="wide")
st.title("🚀 Detector de SPAM con Regresión Logística")

# --- Sidebar: configuración ---
st.sidebar.header("Configuración")
num_emails = st.sidebar.number_input(
    "Cantidad de correos a procesar:",
    min_value=1, max_value=15000, value=10, step=1
)

# --- Área de logs tipo terminal ---
log_area = st.empty()
progress_bar = st.progress(0)

# --- Paso 1: Leer y procesar correos ---
if st.button("📥 Leer y procesar correos"):
    log_area = st.empty()
    progress_bar = st.progress(0)

    X, y = [], []
    index_path = "data/trec07p/full/index"

    with open(index_path, "r") as f:
        lines = f.readlines()[:num_emails]

    total = len(lines)
    parser = Parser()

    for i, line in enumerate(lines, 1):
        label, path = line.strip().split()
        email_path = os.path.join(os.path.dirname(index_path), path)

        # Parsear correo
        with open(email_path, "r", encoding="latin-1", errors="ignore") as email_file:
            content = email_file.read()

        parsed_email = {
            "subject": [],
            "body": parser.tokenize(content)
        }

        X.append(parsed_email)
        y.append(label)

        # --- actualizar UNA sola línea en la pantalla ---
        log_area.text(f"📄 Parsing email {i}/{total}...")

        # progreso visual
        progress = int((i / total) * 100)
        progress_bar.progress(progress)

    # Guardar en sesión
    st.session_state['X'] = X
    st.session_state['y'] = y
    log_area.text(f"✅ {len(X)} correos procesados correctamente.")



# --- Paso 2: Vectorizar y entrenar modelo ---
if st.button("⚡ Vectorizar y entrenar modelo"):
    if 'X' not in st.session_state:
        st.warning("Primero debes procesar los correos.")
    else:
        log_area.text("Vectorizando y entrenando modelo...\n")

        # --- Utilidad para convertir dict -> texto plano ---
        def email_to_text(email_dict):
            return " ".join(email_dict.get("subject", [])) + " " + " ".join(email_dict.get("body", []))

        # --- División flexible según cantidad de correos ---
        if len(st.session_state['X']) < 10:
            X_train, X_test, y_train, y_test = (
                st.session_state['X'],
                st.session_state['X'],
                st.session_state['y'],
                st.session_state['y']
            )
            st.info("⚠️ Usando todos los correos para entrenar y evaluar (muy pocos datos, resultados poco confiables).")
        else:
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                st.session_state['X'], st.session_state['y'],
                test_size=0.2, stratify=st.session_state['y'], random_state=42
            )

        # --- Convertir correos a texto plano ---
        X_train_text = [email_to_text(e) for e in X_train]
        X_test_text  = [email_to_text(e) for e in X_test]

        # Vectorización
        progress_bar.progress(10)
        vectorizer = create_vectorizer(X_train_text)
        X_train_vec = vectorizer.transform(X_train_text)
        X_test_vec = vectorizer.transform(X_test_text)
        progress_bar.progress(40)

        # Entrenamiento
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(class_weight='balanced', max_iter=1000)
        clf.fit(X_train_vec, y_train)
        progress_bar.progress(70)

        # Predicción con umbral fijo 0.5
        proba = clf.predict_proba(X_test_vec)
        spam_idx = list(clf.classes_).index('spam')
        y_pred = ['spam' if p[spam_idx] >= 0.5 else 'ham' for p in proba]

        from sklearn.metrics import accuracy_score
        acc = accuracy_score(y_test, y_pred)
        progress_bar.progress(100)

        # Guardar en session_state
        st.session_state['vectorizer'] = vectorizer
        st.session_state['clf'] = clf
        st.session_state['X_test_vec'] = X_test_vec
        st.session_state['y_test'] = y_test
        st.session_state['y_pred'] = y_pred
        st.session_state['proba'] = proba
        st.session_state['classes'] = list(clf.classes_)

        log_area.text(f"✅ Modelo entrenado correctamente.\nAccuracy: {acc:.3f}")
        st.success(f"🎯 Accuracy en el conjunto de prueba: {acc:.3f}")



# --- Paso 3: Probar un correo individual ---
st.subheader("✉️ Probar un correo individual")

# Opción 1: Pegar el correo
user_email_text = st.text_area("O pega aquí el contenido del correo:", "")

# Opción 2: Subir un archivo (inmail.X)
uploaded_file = st.file_uploader(
    "O sube un correo (archivo inmail.X):",  # sin type
    help="Arrastra o selecciona el archivo de correo"
)

user_email_file = ""
if uploaded_file is not None:
    try:
        with st.spinner("📂 Procesando archivo..."):
            # Leer el archivo como texto, ignorando errores de codificación
            user_email_file = uploaded_file.read().decode("utf-8", errors="ignore")

        st.success(f"✅ Archivo '{uploaded_file.name}' cargado correctamente.")
    except Exception as e:
        st.error(f"❌ No se pudo leer el archivo: {e}")
        user_email_file = ""



# Botón para predecir
if st.button("🔍 Predecir correo"):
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

        # Predicción con probabilidad (umbral fijo en 0.5)
        proba = st.session_state['clf'].predict_proba(X_vec)
        spam_idx = st.session_state['classes'].index('spam')
        p_spam = float(proba[0][spam_idx])
        pred_label = 'spam' if p_spam >= 0.5 else 'ham'

        log_area.text(f"✅ Predicción realizada: {pred_label} (p_spam={p_spam:.3f})")
        st.success(f"Predicción: **{pred_label}**  |  Probabilidad SPAM: **{p_spam:.3f}**")

# Botón de reinicio
if st.sidebar.button("🔄 Reiniciar datos y modelo"):
    st.session_state.clear()
    st.rerun()
