
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import plotly.express as px

#
@st.cache_data
def load_data():
    csv_path = "archive/Iris.csv"
    df = pd.read_csv(csv_path)
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])
    return df


@st.cache_resource
def train_model(df):
    X = df[["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]].values
    y = df["Species"].values
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }

    return pipeline, le, metrics


def main():
    st.set_page_config(page_title="Iris Classifier", layout="wide")
    st.title("Clasificador de Iris — Proyecto de Minería de Datos")

    st.sidebar.header("Equipo responsable")
    st.sidebar.write("Trabajo presentado por:")
    st.sidebar.write("- Cesar Acosta (10032)")
    st.sidebar.write("- Jesus Cuentas (10919)")
    st.sidebar.write("- Rafael Ortiz (10032)")
    st.sidebar.write("- Sergio Avila (10895)")

    df = load_data()

    st.header("1. Exploración de datos")
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Tabla de muestras")
        st.dataframe(df)

    with col2:
        st.subheader("Resumen estadístico")
        st.write(df.describe())

    st.subheader("Histogramas por característica")
    feature = st.selectbox(
        "Selecciona característica",
        ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"],
    )
    fig_hist = px.histogram(df, x=feature, color="Species", barmode="overlay")
    st.plotly_chart(fig_hist, width="stretch")

    st.subheader("Scatter matrix (todas las características)")
    fig_matrix = px.scatter_matrix(
        df,
        dimensions=["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"],
        color="Species",
    )
    st.plotly_chart(fig_matrix, width="stretch")

    pipeline, le, metrics = train_model(df)

    st.header("2. Entrenamiento y métricas del modelo")
    st.markdown("Modelo: `StandardScaler` + `RandomForestClassifier` (200 árboles)")

    mcol1, mcol2, mcol3, mcol4 = st.columns(4)
    mcol1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    mcol2.metric("Precision (macro)", f"{metrics['precision']:.3f}")
    mcol3.metric("Recall (macro)", f"{metrics['recall']:.3f}")
    mcol4.metric("F1 (macro)", f"{metrics['f1']:.3f}")

    st.subheader("Matriz de confusión (test set)")
    cm = metrics["confusion_matrix"]
    fig_cm = px.imshow(cm, text_auto=True, labels=dict(x="Predicho", y="Verdadero", color="count"))
    fig_cm.update_xaxes(tickvals=[0, 1, 2], ticktext=le.classes_)
    fig_cm.update_yaxes(tickvals=[0, 1, 2], ticktext=le.classes_)
    st.plotly_chart(fig_cm, width="stretch")

    st.header("3. Predicción interactiva")
    st.write("Ingresa las medidas de la flor para obtener una predicción de su especie.")

    features = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
    mins = df[features].min()
    maxs = df[features].max()
    means = df[features].mean()

    s1 = st.number_input(
        "Longitud del sépalo (cm)",
        value=float(means["SepalLengthCm"]),
        min_value=float(mins["SepalLengthCm"]),
        max_value=float(maxs["SepalLengthCm"]),
    )
    s2 = st.number_input(
        "Anchura del sépalo (cm)",
        value=float(means["SepalWidthCm"]),
        min_value=float(mins["SepalWidthCm"]),
        max_value=float(maxs["SepalWidthCm"]),
    )
    p1 = st.number_input(
        "Longitud del pétalo (cm)",
        value=float(means["PetalLengthCm"]),
        min_value=float(mins["PetalLengthCm"]),
        max_value=float(maxs["PetalLengthCm"]),
    )
    p2 = st.number_input(
        "Anchura del pétalo (cm)",
        value=float(means["PetalWidthCm"]),
        min_value=float(mins["PetalWidthCm"]),
        max_value=float(maxs["PetalWidthCm"]),
    )

    sample = np.array([[s1, s2, p1, p2]])
    pred_encoded = pipeline.predict(sample)[0]
    pred_proba = pipeline.predict_proba(sample)[0]
    pred_species = le.inverse_transform([pred_encoded])[0]

    st.subheader("Predicción")
    st.write(f"Especie predicha: **{pred_species}**")
    proba_df = pd.DataFrame({"Species": le.classes_, "Probability": pred_proba})
    st.table(proba_df)

    st.subheader("Visualización 3D con la nueva muestra")
    fig3d = px.scatter_3d(
        df,
        x="SepalLengthCm",
        y="SepalWidthCm",
        z="PetalLengthCm",
        color="Species",
        opacity=0.7,
    )
    fig3d.add_scatter3d(
        x=[s1],
        y=[s2],
        z=[p1],
        mode="markers",
        marker=dict(size=10, color="black", symbol="x"),
        name="Nueva muestra",
    )
    st.plotly_chart(fig3d, width="stretch")

    st.markdown("---")
    st.caption("Archivo de datos usado: archive/Iris.csv.")


if __name__ == "__main__":
    main()