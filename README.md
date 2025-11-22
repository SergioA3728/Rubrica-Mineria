# Clasificador de Iris

Proyecto final de minería de datos usando el dataset Iris (UCI). El repositorio contiene:

- `archive/Iris.csv`: dataset original.
- `Proyect.py`: dashboard interactivo en Streamlit que cubre EDA, entrenamiento, métricas y predicción.
- `requirements.txt`: dependencias necesarias.

## Flujo de trabajo

1. Carga y comprensión de datos.
2. Limpieza ligera (remover columna `Id` cuando existe).
3. División train/test y entrenamiento de `RandomForestClassifier` dentro de un pipeline con `StandardScaler`.
4. Evaluación con Accuracy, Precision, Recall, F1 y matriz de confusión.
5. Dashboard interactivo para explorar datos y predecir nuevas muestras con visualización 3D.

## Requisitos

- Python 3.9+
- Dependencias listadas en `requirements.txt` (instalar con `pip install -r requirements.txt`).

## Ejecución

```powershell
pip install -r requirements.txt
streamlit run Proyect.py
```

## Equipo responsable

- Cesar Acosta (10032)
- Jesus Cuentas (10919)
- Rafael Ortiz (10032)
- Sergio Avila (10895)

## Notas

- El dashboard carga automáticamente `archive/Iris.csv`. Mantén la estructura de carpetas para que la app lo encuentre.
