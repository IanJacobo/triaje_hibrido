# ============================================================================
# UNIVERSIDAD TECNOLÓGICA DE LA COSTA
# Carrera: ITIID | Grupo: ITIID71
# Asignatura: Fundamentos de Inteligencia Artificial
# Proyecto Integrador | Sprint 2 | Módulo 2: Aprendizaje Supervisado
# Equipo: [Nombres de los integrantes]
#
# OBJETIVO:
#   Entrenar y comparar KNN, SVM y MLP (red neuronal multicapa) sobre el
#   dataset clínico, calcular la matriz de confusión y las métricas de la
#   clase positiva (riesgo) y guardar el mejor modelo.
#
# EJECUCIÓN (desde la raíz del proyecto):
#   python notebooks/02_modelos_supervisados.py
#
# CONCEPTOS CLAVE:
#   1. PIPELINE      : encadena StandardScaler + modelo. El scaler se ajusta
#                      SOLO con los datos de entrenamiento (evita data leakage)
#                      y queda guardado DENTRO del modelo.
#   2. GRIDSEARCHCV  : prueba combinaciones de hiperparámetros con validación
#                      cruzada (5 particiones) y elige la mejor.
#   3. MATRIZ DE CONFUSIÓN: VP, VN, FP, FN (clase positiva = 1 = riesgo).
#   4. RECALL        : VP / (VP + FN). En salud es la métrica prioritaria
#                      porque un Falso Negativo es un enfermo enviado a casa.
# ============================================================================

import warnings
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Si no hay pantalla (servidor), guardar gráficas sin abrir ventanas
if not matplotlib.get_backend().lower().startswith(("tk", "qt", "macosx", "wx")):
    matplotlib.use("Agg")

# El MLP puede avisar que no convergió en alguna combinación del GridSearch;
# esos avisos no afectan el resultado final, así que los silenciamos.
warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# RUTAS (relativas a la raíz del proyecto, funcionan desde cualquier carpeta)
# ----------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent.parent
RUTA_DATASET = RAIZ / "data" / "processed" / "dataset_clean.csv"
RUTA_MODELOS = RAIZ / "models"
RUTA_DOCS = RAIZ / "docs"
RUTA_MODELOS.mkdir(exist_ok=True)
RUTA_DOCS.mkdir(exist_ok=True)

SEMILLA = 42  # reproducibilidad: mismo resultado en cada ejecución

# ============================================================================
# PASO 1: CARGAR DATOS Y DIVIDIR 80% / 20%
# ============================================================================
if not RUTA_DATASET.exists():
    raise FileNotFoundError(
        f"No se encontró {RUTA_DATASET}. Ejecuta primero data_cleaning.py"
    )

df = pd.read_csv(RUTA_DATASET)
X = df.drop(columns="target")   # las 7 variables clínicas
y = df["target"]                # 1 = riesgo, 0 = sin riesgo

# Usamos el dataset SIN escalar: el escalado lo hace el Pipeline.
# stratify=y mantiene la misma proporción de riesgo en train y test.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEMILLA, stratify=y
)
print(f"Train: {X_train.shape[0]} pacientes | Test: {X_test.shape[0]} pacientes")
print(f"Riesgo en test: {int(y_test.sum())} de {len(y_test)}")

# ============================================================================
# PASO 2: DEFINIR MODELOS Y SUS REJILLAS DE HIPERPARÁMETROS
# ============================================================================
# Cada modelo va dentro de un Pipeline con su propio StandardScaler.
# Los nombres "modelo__parametro" indican a qué paso del pipeline pertenece.
candidatos = {
    "KNN": (
        KNeighborsClassifier(),
        {
            "modelo__n_neighbors": [3, 5, 7, 9, 11],   # cuántos vecinos votan
            "modelo__weights": ["uniform", "distance"],  # vecinos cercanos pesan más
        },
    ),
    "SVM": (
        SVC(probability=True, random_state=SEMILLA),    # probability=True: da P(riesgo)
        {
            "modelo__C": [0.1, 1, 10],                  # rigidez del margen
            "modelo__kernel": ["rbf", "linear"],        # forma de la frontera
        },
    ),
    "MLP": (
        MLPClassifier(max_iter=1000, random_state=SEMILLA),
        {
            "modelo__hidden_layer_sizes": [(16,), (32, 16)],  # neuronas por capa oculta
            "modelo__alpha": [1e-4, 1e-2],                    # regularización L2
            "modelo__activation": ["relu", "tanh"],           # función de activación
        },
    ),
}

validacion_cruzada = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)

# ============================================================================
# PASO 3: ENTRENAR CON GRIDSEARCH Y EVALUAR EN TEST
# ============================================================================
resultados = []        # una fila de métricas por modelo
mejores = {}           # pipeline ya entrenado de cada modelo
matrices = {}          # matriz de confusión de cada modelo

for nombre, (modelo, rejilla) in candidatos.items():
    print(f"\nEntrenando {nombre}...")
    pipeline = Pipeline([("scaler", StandardScaler()), ("modelo", modelo)])

    # scoring="f1": balancea Precision y Recall de la clase positiva
    busqueda = GridSearchCV(pipeline, rejilla, cv=validacion_cruzada,
                            scoring="f1", n_jobs=-1)
    busqueda.fit(X_train, y_train)

    mejor = busqueda.best_estimator_
    y_pred = mejor.predict(X_test)

    # Matriz de confusión: [[VN, FP], [FN, VP]]
    VN, FP, FN, VP = confusion_matrix(y_test, y_pred).ravel()

    resultados.append({
        "Modelo": nombre,
        "Mejores hiperparámetros": {k.replace("modelo__", ""): v
                                    for k, v in busqueda.best_params_.items()},
        "VP": VP, "VN": VN, "FP": FP, "FN": FN,
        # pos_label=1: métricas de la clase RIESGO (no promedio ponderado)
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, pos_label=1, zero_division=0),
        "Recall": recall_score(y_test, y_pred, pos_label=1, zero_division=0),
        "F1": f1_score(y_test, y_pred, pos_label=1, zero_division=0),
    })
    mejores[nombre] = mejor
    matrices[nombre] = np.array([[VN, FP], [FN, VP]])
    print(f"   Mejores parámetros: {resultados[-1]['Mejores hiperparámetros']}")

tabla = pd.DataFrame(resultados)

# ============================================================================
# PASO 4: TABLA COMPARATIVA
# ============================================================================
print("\n" + "=" * 78)
print("TABLA COMPARATIVA (conjunto de prueba, clase positiva = riesgo)")
print("=" * 78)
columnas_tabla = ["Modelo", "VP", "VN", "FP", "FN",
                  "Accuracy", "Precision", "Recall", "F1"]
print(tabla[columnas_tabla].round(4).to_string(index=False))

tabla.to_csv(RUTA_DOCS / "metricas_comparativas.csv", index=False)

# ============================================================================
# PASO 5: MATRICES DE CONFUSIÓN COMPARATIVAS
# ============================================================================
fig, ejes = plt.subplots(1, 3, figsize=(15, 4.5))
for eje, (nombre, cm) in zip(ejes, matrices.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=eje,
                xticklabels=["Pred 0", "Pred 1"], yticklabels=["Real 0", "Real 1"])
    fila = tabla[tabla["Modelo"] == nombre].iloc[0]
    eje.set_title(f"{nombre}\nRecall={fila['Recall']:.3f}  FN={fila['FN']}")
    eje.set_ylabel("Valor real")
    eje.set_xlabel("Valor predicho")
plt.tight_layout()
plt.savefig(RUTA_DOCS / "matrices_confusion_comparativas.png", dpi=110)
if matplotlib.get_backend().lower() != "agg":
    plt.show()
plt.close()

# ============================================================================
# PASO 6: ELEGIR Y GUARDAR EL MEJOR MODELO
# ============================================================================
# Criterio clínico: primero el mayor RECALL (menos Falsos Negativos),
# y en caso de empate el mayor F1 y luego la mayor Precision.
orden = tabla.sort_values(["Recall", "F1", "Precision"], ascending=False)
nombre_mejor = orden.iloc[0]["Modelo"]
mejor_modelo = mejores[nombre_mejor]

# El Pipeline ya incluye el StandardScaler, así que se guarda TODO junto.
# Recibe datos en escala original (fiebre, edad...) sin escalar a mano.
joblib.dump(mejor_modelo, RUTA_MODELOS / "mejor_modelo.pkl")
joblib.dump(list(X.columns), RUTA_MODELOS / "columnas.pkl")

print(f"\nMejor modelo: {nombre_mejor}")
print(f"Guardado en: {RUTA_MODELOS / 'mejor_modelo.pkl'}")

# ============================================================================
# PASO 7: JUSTIFICACIÓN CLÍNICA DEL RECALL
# ============================================================================
print("\n" + "=" * 78)
print("JUSTIFICACIÓN CLÍNICA: ¿POR QUÉ PRIORIZAR EL RECALL?")
print("=" * 78)
print("""
- Un FALSO NEGATIVO (FN) es un paciente con riesgo que el modelo clasifica
  como sano: se le envía a casa sin atención y su cuadro puede agravarse.
- Un FALSO POSITIVO (FP) es un paciente sano clasificado en riesgo: genera una
  revisión adicional innecesaria, pero se corrige con un examen médico.
- El costo de un FN (daño al paciente) es mucho mayor que el de un FP
  (tiempo y recursos). Por eso se minimizan los FN, es decir, se maximiza
  el Recall = VP / (VP + FN).
- El Accuracy puede engañar: el dataset tiene ~28% de pacientes en riesgo, así
  que un modelo que dijera 'sano' siempre tendría ~72% de Accuracy con
  Recall = 0.
""")
print(f"En este experimento, {nombre_mejor} obtuvo "
      f"Recall = {orden.iloc[0]['Recall']:.3f} con {int(orden.iloc[0]['FN'])} "
      f"Falsos Negativos sobre {int(orden.iloc[0]['VP'] + orden.iloc[0]['FN'])} "
      f"pacientes con riesgo.")

print("\nArchivos generados:")
for ruta in (RUTA_DOCS / "metricas_comparativas.csv",
             RUTA_DOCS / "matrices_confusion_comparativas.png",
             RUTA_MODELOS / "mejor_modelo.pkl",
             RUTA_MODELOS / "columnas.pkl"):
    print(f"  {'OK' if ruta.exists() else 'FALTA'}  {ruta.relative_to(RAIZ)}")
