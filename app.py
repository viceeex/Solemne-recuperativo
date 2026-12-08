import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Tamizaje Diabetes | Taller S18 ICD",
    page_icon="🩺",
    layout="wide",
)

@st.cache_resource
def load_bundle():
    return joblib.load("model_bundle.joblib")

bundle = load_bundle()
model = bundle["pipeline"]
threshold = bundle["threshold"]
base_threshold = bundle["baseline_threshold"]
feature_names = bundle["feature_names"]
test_m = bundle["test_metrics"]
base_m = bundle["baseline_test_metrics"]
seed = bundle["seed"]
boot_ci = bundle["boot_ci_95"]

st.title("Tamizaje de Riesgo de Diabetes y Prediabetes")
st.caption(
    f"Modelo ganador (calibración natural con log-loss sobre prevalencia real, sin ajuste post-hoc): HistGradientBoostingClassifier (umbral F2 = {threshold:.3f}) | "
    f"Dataset: CDC Diabetes Health Indicators (UCI ID 891) | Semilla: {seed}"
)

tab1, tab2 = st.tabs(["📊 Resultados del Modelo Ganador", "📝 Formulario de Predicción"])

with tab1:
    st.subheader("Desempeño en el Conjunto de Prueba (n = 40.589 registros)")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "PR-AUC (Métrica principal)",
        f"{test_m['pr_auc']:.4f}",
        f"{(test_m['pr_auc'] - base_m['pr_auc']) / base_m['pr_auc'] * 100:+.2f}% vs base"
    )
    c2.metric("AUC-ROC", f"{test_m['auc_roc']:.4f}", f"{test_m['auc_roc'] - base_m['auc_roc']:+.4f} vs base")
    c3.metric("F2 Clase 1", f"{test_m['f2_1']:.4f}", f"{test_m['f2_1'] - base_m['f2_1']:+.4f} vs base")
    c4.metric("Recall Clase 1", f"{test_m['recall_1']:.4f}", f"{test_m['recall_1'] - base_m['recall_1']:+.4f} vs base")
    c5.metric("Brier Score (Calibración)", f"{test_m['brier']:.4f}", f"{test_m['brier'] - base_m['brier']:+.4f} vs base")

    col_left, col_right = st.columns([1.15, 1])

    with col_left:
        st.markdown(f"#### Matriz de Confusión — Modelo Ganador (umbral = {threshold:.3f})")
        cm = np.array(test_m["cm"])
        total = cm.sum()
        text_labels = [[f"{val:,}<br>({val / total * 100:.1f}%)" for val in row] for row in cm]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Predicho: 0 (Sin diabetes)", "Predicho: 1 (Prediabetes/Diabetes)"],
                y=["Real: 0 (Sin diabetes)", "Real: 1 (Prediabetes/Diabetes)"],
                text=text_labels,
                texttemplate="%{text}",
                colorscale="Teal",
                showscale=True,
            )
        )
        fig_cm.update_layout(
            xaxis_title="Clase Predicha",
            yaxis_title="Clase Real",
            yaxis=dict(autorange="reversed"),
            height=380,
            margin=dict(l=20, r=20, t=30, b=20),
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_right:
        st.markdown("#### Comparación Justa en Prueba (ambos con umbral óptimo F2 en validación)")
        df_metrics = pd.DataFrame([
            {
                "Modelo": f"Ganador HGB (thr={threshold:.3f})",
                "Clase": "0: Sin diabetes",
                "Precisión": round(test_m["precision_0"], 4),
                "Recall": round(test_m["recall_0"], 4),
                "F1": round(test_m["f1_0"], 4),
            },
            {
                "Modelo": f"Ganador HGB (thr={threshold:.3f})",
                "Clase": "1: Prediabetes / Diabetes",
                "Precisión": round(test_m["precision_1"], 4),
                "Recall": round(test_m["recall_1"], 4),
                "F1": round(test_m["f1_1"], 4),
            },
            {
                "Modelo": f"Línea Base DT (thr={base_threshold:.3f})",
                "Clase": "0: Sin diabetes",
                "Precisión": round(base_m["precision_0"], 4),
                "Recall": round(base_m["recall_0"], 4),
                "F1": round(base_m["f1_0"], 4),
            },
            {
                "Modelo": f"Línea Base DT (thr={base_threshold:.3f})",
                "Clase": "1: Prediabetes / Diabetes",
                "Precisión": round(base_m["precision_1"], 4),
                "Recall": round(base_m["recall_1"], 4),
                "F1": round(base_m["f1_1"], 4),
            },
        ])
        st.dataframe(df_metrics, use_container_width=True, hide_index=True)
        st.info(
            f"Diferencia PR-AUC en prueba: **+{test_m['pr_auc'] - base_m['pr_auc']:.4f}** "
            f"(IC 95% bootstrap: [{boot_ci[0]:.4f}, {boot_ci[1]:.4f}]). "
            "Las probabilidades presentan calibración natural (entrenado con log-loss sin ponderación de clases, respetando la prevalencia de BRFSS 2015 de 13,93%, sin calibración post-hoc); "
            "esta herramienta apoya el tamizaje preventivo y no reemplaza el diagnóstico clínico."
        )

with tab2:
    st.subheader("Ingreso de Antecedentes de la Persona")
    st.write(
        "Complete los 21 atributos de la encuesta. El modelo entrega una **probabilidad estimada (calibración natural, sin ajuste post-hoc)** "
        f"y clasifica como caso de tamizaje si supera el umbral óptimo F2 de **{threshold * 100:.1f}%**."
    )

    age_options = {
        1: "1: 18 a 24 años", 2: "2: 25 a 29 años", 3: "3: 30 a 34 años",
        4: "4: 35 a 39 años", 5: "5: 40 a 44 años", 6: "6: 45 a 49 años",
        7: "7: 50 a 54 años", 8: "8: 55 a 59 años", 9: "9: 60 a 64 años",
        10: "10: 65 a 69 años", 11: "11: 70 a 74 años", 12: "12: 75 a 79 años",
        13: "13: 80 años o más",
    }
    edu_options = {
        1: "1: Nunca asistió / solo jardín",
        2: "2: Básica incompleta o completa (1° a 8°)",
        3: "3: Media incompleta",
        4: "4: Media completa",
        5: "5: Superior incompleta / técnica",
        6: "6: Universitaria completa o posgrado",
    }
    inc_options = {
        1: "1: Menos de $10,000 USD",
        2: "2: $10,000 a <$15,000 USD",
        3: "3: $15,000 a <$20,000 USD",
        4: "4: $20,000 a <$25,000 USD",
        5: "5: $25,000 a <$35,000 USD",
        6: "6: $35,000 a <$50,000 USD",
        7: "7: $50,000 a <$75,000 USD",
        8: "8: $75,000 USD o más",
    }
    genhlth_options = {
        1: "1: Excelente",
        2: "2: Muy buena",
        3: "3: Buena",
        4: "4: Regular",
        5: "5: Mala",
    }

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            high_bp = st.selectbox("Presión arterial alta (HighBP)", [0, 1], format_func=lambda x: "Sí (1)" if x == 1 else "No (0)")
            high_chol = st.selectbox("Colesterol alto (HighChol)", [0, 1], format_func=lambda x: "Sí (1)" if x == 1 else "No (0)")
            chol_check = st.selectbox("Chequeo de colesterol últimos 5 años (CholCheck)", [1, 0], format_func=lambda x: "Sí (1)" if x == 1 else "No (0)")
            bmi = st.number_input("Índice de Masa Corporal (BMI)", min_value=12, max_value=98, value=28, step=1)
            smoker = st.selectbox("Fumador >=100 cigarrillos en la vida (Smoker)", [0, 1], format_func=lambda x: "Sí (1)" if x == 1 else "No (0)")
            stroke = st.selectbox("Accidente cerebrovascular previo (Stroke)", [0, 1], format_func=lambda x: "Sí (1)" if x == 1 else "No (0)")
            heart = st.selectbox("Enfermedad coronaria o infarto (HeartDiseaseorAttack)", [0, 1], format_func=lambda x: "Sí (1)" if x == 1 else "No (0)")

        with col2:
            phys_act = st.selectbox("Actividad física últimos 30 días (PhysActivity)", [1, 0], format_func=lambda x: "Sí (1)" if x == 1 else "No (0)")
            fruits = st.selectbox("Consume fruta >=1 vez al día (Fruits)", [1, 0], format_func=lambda x: "Sí (1)" if x == 1 else "No (0)")
            veggies = st.selectbox("Consume verduras >=1 vez al día (Veggies)", [1, 0], format_func=lambda x: "Sí (1)" if x == 1 else "No (0)")
            hvy_alc = st.selectbox("Consumo elevado de alcohol (HvyAlcoholConsump)", [0, 1], format_func=lambda x: "Sí (1)" if x == 1 else "No (0)")
            healthcare = st.selectbox("Tiene cobertura de salud (AnyHealthcare)", [1, 0], format_func=lambda x: "Sí (1)" if x == 1 else "No (0)")
            no_doc = st.selectbox("No fue al médico por costo en último año (NoDocbcCost)", [0, 1], format_func=lambda x: "Sí (1)" if x == 1 else "No (0)")
            diff_walk = st.selectbox("Dificultad seria para caminar/subir escaleras (DiffWalk)", [0, 1], format_func=lambda x: "Sí (1)" if x == 1 else "No (0)")

        with col3:
            gen_hlth = st.selectbox("Salud general autopercibida (GenHlth)", list(genhlth_options.keys()), index=2, format_func=lambda x: genhlth_options[x])
            ment_hlth = st.slider("Días con mala salud mental últimos 30 días (MentHlth)", min_value=0, max_value=30, value=0)
            phys_hlth = st.slider("Días con mala salud física últimos 30 días (PhysHlth)", min_value=0, max_value=30, value=0)
            sex = st.selectbox("Sexo (Sex)", [0, 1], format_func=lambda x: "Hombre (1)" if x == 1 else "Mujer (0)")
            age = st.selectbox("Tramo de edad (Age)", list(age_options.keys()), index=6, format_func=lambda x: age_options[x])
            education = st.selectbox("Nivel educacional (Education)", list(edu_options.keys()), index=4, format_func=lambda x: edu_options[x])
            income = st.selectbox("Nivel de ingresos (Income)", list(inc_options.keys()), index=5, format_func=lambda x: inc_options[x])

        submitted = st.form_submit_button("Predecir riesgo de diabetes", type="primary", use_container_width=True)

    if submitted:
        row_dict = {
            "HighBP": high_bp, "HighChol": high_chol, "CholCheck": chol_check,
            "BMI": bmi, "Smoker": smoker, "Stroke": stroke,
            "HeartDiseaseorAttack": heart, "PhysActivity": phys_act,
            "Fruits": fruits, "Veggies": veggies, "HvyAlcoholConsump": hvy_alc,
            "AnyHealthcare": healthcare, "NoDocbcCost": no_doc, "GenHlth": gen_hlth,
            "MentHlth": ment_hlth, "PhysHlth": phys_hlth, "DiffWalk": diff_walk,
            "Sex": sex, "Age": age, "Education": education, "Income": income,
        }
        input_df = pd.DataFrame([row_dict])[feature_names]

        if input_df.isna().any().any() or not (12 <= bmi <= 98):
            st.warning("Verifique que todos los atributos tengan valores válidos.")
        else:
            prob_pos = float(model.predict_proba(input_df)[0, 1])
            pred_class = int(prob_pos >= threshold)

            res_col1, res_col2 = st.columns([1, 1])
            with res_col1:
                if pred_class == 1:
                    st.error(
                        f"**Clase predicha: 1 — Priorizar para Examen de Confirmación**\n\n"
                        f"Probabilidad estimada (calibración natural): **{prob_pos * 100:.2f}%** "
                        f"(supera el umbral de tamizaje F2 de {threshold * 100:.1f}%).\n\n"
                        "Ref.: prevalencia base de la encuesta = 13,93%."
                    )
                else:
                    st.success(
                        f"**Clase predicha: 0 — Sin Diabetes (Bajo Riesgo)**\n\n"
                        f"Probabilidad estimada (calibración natural): **{prob_pos * 100:.2f}%** "
                        f"(bajo el umbral de tamizaje F2 de {threshold * 100:.1f}%)."
                    )

            with res_col2:
                fig_gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=prob_pos * 100,
                        number={"suffix": "%"},
                        title={"text": "Probabilidad estimada (Clase 1)"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#E84855" if pred_class == 1 else "#2E86AB"},
                            "threshold": {
                                "line": {"color": "black", "width": 3},
                                "thickness": 0.8,
                                "value": threshold * 100,
                            },
                        },
                    )
                )
                fig_gauge.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=10))
                st.plotly_chart(fig_gauge, use_container_width=True)
