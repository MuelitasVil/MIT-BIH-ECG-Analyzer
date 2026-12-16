"""Entrada de la aplicación y navegación entre demostración y ECG."""
import streamlit as st

st.set_page_config(page_title="MIT-BIH ECG Analyzer", layout="wide")
st.navigation([
    st.Page("laboratorio.py", title="Laboratorio de señales", default=True),
    st.Page("ecg_app.py", title="Analizador de ECG"),
]).run()
