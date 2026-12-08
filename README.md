# Detección de Riesgo de Diabetes y Prediabetes — Taller S18 ICD

Aplicación web en **Streamlit + Plotly** para comunicar el desempeño del modelo ganador (`HistGradientBoostingClassifier`, umbral `0.58`) y realizar predicciones individuales sobre el conjunto **CDC Diabetes Health Indicators** (UCI ID `891`), entrenado con semilla `21987596`.

## Ejecución local
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Despliegue en Streamlit Community Cloud
1. Subir `app.py`, `model_bundle.joblib`, `requirements.txt` y `README.md` a un repositorio público en GitHub.
2. En [share.streamlit.io](https://share.streamlit.io), crear una nueva app apuntando al repositorio y seleccionar `app.py` como archivo principal.
3. Copiar la URL pública generada al inicio del informe PDF.
