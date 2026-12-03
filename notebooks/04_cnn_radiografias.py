# ============================================================================
# UNIVERSIDAD TECNOLÓGICA DE LA COSTA
# Carrera: ITIID | Grupo: ITIID71
# Asignatura: Fundamentos de Inteligencia Artificial
# Proyecto Integrador | Sprint 4 | Módulo 4: Aprendizaje Profundo (CNN)
# Equipo: [Nombres de los integrantes]
#
# OBJETIVO:
#   Entrenar una Red Neuronal Convolucional que clasifique radiografías de
#   tórax como NORMAL o PNEUMONIA usando Transfer Learning con MobileNetV2.
#
# DATASET (descargar una sola vez):
#   Kaggle: "Chest X-Ray Images (Pneumonia)" de Paul Mooney.
#   Descomprimir para que quede esta estructura:
#       data/raw/chest_xray/train/NORMAL/*.jpeg
#       data/raw/chest_xray/train/PNEUMONIA/*.jpeg
#       data/raw/chest_xray/test/NORMAL/*.jpeg
#       data/raw/chest_xray/test/PNEUMONIA/*.jpeg
#   (la carpeta 'val' de Kaggle solo tiene 16 imágenes y no se usa)
#
# EJECUCIÓN (desde la raíz del proyecto):
#   python notebooks/04_cnn_radiografias.py
#
# CONCEPTOS CLAVE:
#   1. CONVOLUCIÓN (Conv2D): un filtro pequeño recorre la imagen y detecta
#      patrones (bordes, texturas). Capas profundas detectan formas complejas.
#   2. POOLING: reduce el tamaño de la imagen conservando lo importante.
#   3. TRANSFER LEARNING: se reutiliza MobileNetV2, ya entrenada con millones
#      de imágenes (ImageNet), y solo se entrena una cabeza nueva (la capa final).
#      Con pocos datos y poco tiempo, funciona mucho mejor que una CNN desde cero.
#   4. DATA AUGMENTATION: giros y rotaciones aleatorias para que el modelo
#      no memorice las imágenes.
#   5. PESOS DE CLASE: el dataset tiene más neumonía que normales; se pondera
#      cada clase para que el modelo no ignore a la minoritaria.
# ============================================================================

import os
import random
import warnings
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"     # menos mensajes internos de TensorFlow
warnings.filterwarnings("ignore")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

if not matplotlib.get_backend().lower().startswith(("tk", "qt", "macosx", "wx")):
    matplotlib.use("Agg")

# ----------------------------------------------------------------------------
# CONFIGURACIÓN (ajustable según tu equipo)
# ----------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent.parent
DIR_DATOS = RAIZ / "data" / "raw" / "chest_xray"
RUTA_DOCS = RAIZ / "docs"
RUTA_MODELOS = RAIZ / "models"
RUTA_DOCS.mkdir(exist_ok=True)
RUTA_MODELOS.mkdir(exist_ok=True)

SEMILLA = 42
TAM_IMG = 160                 # las imágenes se redimensionan a 160x160
BATCH = 32                    # imágenes procesadas por paso
EPOCAS = 5                    # vueltas completas al conjunto de entrenamiento
MAX_POR_CLASE = 500           # para entrenar rápido: máximo de imágenes por clase
MAX_TEST_POR_CLASE = 250      # máximo de imágenes de prueba por clase
CLASES = ["NORMAL", "PNEUMONIA"]   # NORMAL = 0, PNEUMONIA = 1 (clase positiva)

random.seed(SEMILLA)
np.random.seed(SEMILLA)
tf.random.set_seed(SEMILLA)


# ============================================================================
# PASO 1: LISTAR IMÁGENES (con submuestreo para entrenar rápido)
# ============================================================================
def listar(carpeta, maximo):
    """Devuelve (rutas, etiquetas) con hasta 'maximo' imágenes por clase."""
    rutas, etiquetas = [], []
    for etiqueta, clase in enumerate(CLASES):
        carpeta_clase = DIR_DATOS / carpeta / clase
        if not carpeta_clase.exists():
            raise FileNotFoundError(
                f"No existe {carpeta_clase}.\n"
                "Descarga el dataset de Kaggle 'Chest X-Ray Images (Pneumonia)' "
                "y colócalo en data/raw/chest_xray/ (ver encabezado del script)."
            )
        archivos = sorted(p for p in carpeta_clase.iterdir()
                          if p.suffix.lower() in (".jpeg", ".jpg", ".png"))
        random.Random(SEMILLA).shuffle(archivos)        # mezcla reproducible
        for archivo in archivos[:maximo]:
            rutas.append(str(archivo))
            etiquetas.append(etiqueta)
    return rutas, np.array(etiquetas)


rutas_train_total, y_train_total = listar("train", MAX_POR_CLASE)
rutas_test, y_test = listar("test", MAX_TEST_POR_CLASE)

# De lo que se separó para entrenar, 20% se reserva para validación
# (sirve para vigilar el sobreajuste durante el entrenamiento).
rutas_train, rutas_val, y_train, y_val = train_test_split(
    rutas_train_total, y_train_total, test_size=0.20,
    random_state=SEMILLA, stratify=y_train_total)

print(f"Entrenamiento: {len(rutas_train)} | Validación: {len(rutas_val)} | "
      f"Prueba: {len(rutas_test)}")
for nombre, y in (("train", y_train), ("val", y_val), ("test", y_test)):
    print(f"  {nombre:<5}: NORMAL={int((y == 0).sum())}  PNEUMONIA={int((y == 1).sum())}")


# ============================================================================
# PASO 2: PIPELINE DE DATOS (tf.data)
# ============================================================================
def cargar_imagen(ruta, etiqueta):
    """Lee un archivo, lo decodifica a 3 canales y lo redimensiona."""
    contenido = tf.io.read_file(ruta)
    imagen = tf.io.decode_image(contenido, channels=3, expand_animations=False)
    imagen = tf.image.resize(imagen, (TAM_IMG, TAM_IMG))
    return imagen, tf.cast(etiqueta, tf.float32)


def crear_dataset(rutas, etiquetas, mezclar):
    ds = tf.data.Dataset.from_tensor_slices((rutas, etiquetas))
    if mezclar:
        ds = ds.shuffle(len(rutas), seed=SEMILLA)
    ds = ds.map(cargar_imagen, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)


ds_train = crear_dataset(rutas_train, y_train, mezclar=True)
ds_val = crear_dataset(rutas_val, y_val, mezclar=False)
ds_test = crear_dataset(rutas_test, y_test, mezclar=False)

# ============================================================================
# PASO 3: CONSTRUIR LA CNN (Transfer Learning con MobileNetV2)
# ============================================================================
usa_imagenet = True
try:
    base = tf.keras.applications.MobileNetV2(
        input_shape=(TAM_IMG, TAM_IMG, 3), include_top=False, weights="imagenet")
    print("\nMobileNetV2 con pesos de ImageNet cargada.")
except Exception as error:
    usa_imagenet = False
    # Sin internet los pesos no se pueden descargar; se entrena desde cero.
    print(f"\n⚠️ No se pudieron descargar los pesos de ImageNet ({type(error).__name__}).")
    print("   Se entrenará toda la red desde cero: el resultado será peor.")
    base = tf.keras.applications.MobileNetV2(
        input_shape=(TAM_IMG, TAM_IMG, 3), include_top=False, weights=None)

# Con pesos de ImageNet se CONGELA la base: sus filtros ya aprendieron a "ver" y
# solo se entrena la cabeza nueva. Sin esos pesos no hay nada que conservar,
# así que se entrena toda la red.
base.trainable = not usa_imagenet

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),   # espejo horizontal
    tf.keras.layers.RandomRotation(0.05),       # rotación de hasta ~18 grados
    tf.keras.layers.RandomZoom(0.1),            # acercamiento aleatorio
], name="augmentation")

entrada = tf.keras.Input(shape=(TAM_IMG, TAM_IMG, 3))
x = augmentation(entrada)                                  # solo actúa al entrenar
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)  # escala píxeles a [-1, 1]
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)            # resume cada mapa de rasgos en 1 número
x = tf.keras.layers.Dropout(0.3)(x)                        # apaga 30% de neuronas: evita sobreajuste
salida = tf.keras.layers.Dense(1, activation="sigmoid")(x)  # probabilidad de PNEUMONIA
modelo = tf.keras.Model(entrada, salida, name="cnn_neumonia")

modelo.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.Recall(name="recall")],
)
print(f"Parámetros entrenables: {sum(int(np.prod(w.shape)) for w in modelo.trainable_weights):,}")
print(f"Parámetros totales    : {modelo.count_params():,}")

# ============================================================================
# PASO 4: ENTRENAR
# ============================================================================
pesos = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
pesos_clase = {0: float(pesos[0]), 1: float(pesos[1])}
print(f"Pesos de clase: {pesos_clase}")

print(f"\nEntrenando {EPOCAS} épocas...")
historia = modelo.fit(ds_train, validation_data=ds_val, epochs=EPOCAS,
                      class_weight=pesos_clase, verbose=2)

# ============================================================================
# PASO 5: GRÁFICAS DE PÉRDIDA Y EXACTITUD POR ÉPOCA
# ============================================================================
h = historia.history
epocas = range(1, len(h["loss"]) + 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
ax1.plot(epocas, h["loss"], "o-", label="Entrenamiento")
ax1.plot(epocas, h["val_loss"], "o-", label="Validación")
ax1.set_title("Pérdida por época")
ax1.set_xlabel("Época")
ax1.set_ylabel("Pérdida (binary crossentropy)")
ax1.legend()
ax2.plot(epocas, h["accuracy"], "o-", label="Entrenamiento")
ax2.plot(epocas, h["val_accuracy"], "o-", label="Validación")
ax2.set_title("Exactitud por época")
ax2.set_xlabel("Época")
ax2.set_ylabel("Exactitud")
ax2.legend()
plt.tight_layout()
plt.savefig(RUTA_DOCS / "cnn_curvas_entrenamiento.png", dpi=110)
if matplotlib.get_backend().lower() != "agg":
    plt.show()
plt.close()

# ============================================================================
# PASO 6: EVALUAR EN PRUEBA (matriz de confusión y métricas)
# ============================================================================
probabilidades = modelo.predict(ds_test, verbose=0).ravel()
y_pred = (probabilidades >= 0.5).astype(int)

VN, FP, FN, VP = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
metricas = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred, pos_label=1, zero_division=0),
    "Recall": recall_score(y_test, y_pred, pos_label=1, zero_division=0),
    "F1": f1_score(y_test, y_pred, pos_label=1, zero_division=0),
}

print("\n" + "=" * 62)
print("EVALUACIÓN EN EL CONJUNTO DE PRUEBA (clase positiva = PNEUMONIA)")
print("=" * 62)
print(f"  VP={VP}  VN={VN}  FP={FP}  FN={FN}")
for nombre, valor in metricas.items():
    print(f"  {nombre:<10}: {valor:.4f}")
print("\nUn Falso Negativo aquí es una radiografía con neumonía clasificada como")
print("NORMAL, el error más grave en un contexto clínico.")

plt.figure(figsize=(5.5, 4.5))
sns.heatmap(np.array([[VN, FP], [FN, VP]]), annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Pred NORMAL", "Pred PNEUMONIA"],
            yticklabels=["Real NORMAL", "Real PNEUMONIA"])
plt.title(f"Matriz de confusión de la CNN\nRecall={metricas['Recall']:.3f}  FN={FN}")
plt.ylabel("Valor real")
plt.xlabel("Valor predicho")
plt.tight_layout()
plt.savefig(RUTA_DOCS / "cnn_matriz_confusion.png", dpi=110)
if matplotlib.get_backend().lower() != "agg":
    plt.show()
plt.close()

# ============================================================================
# PASO 7: GUARDAR MODELO Y MÉTRICAS
# ============================================================================
modelo.save(RUTA_MODELOS / "cnn_neumonia.keras")
pd.DataFrame([{**metricas, "VP": VP, "VN": VN, "FP": FP, "FN": FN,
               "imagenes_train": len(rutas_train), "imagenes_test": len(rutas_test),
               "epocas": EPOCAS, "tam_img": TAM_IMG}]
             ).to_csv(RUTA_DOCS / "metricas_cnn.csv", index=False)

print("\nArchivos generados:")
for ruta in (RUTA_DOCS / "cnn_curvas_entrenamiento.png",
             RUTA_DOCS / "cnn_matriz_confusion.png",
             RUTA_DOCS / "metricas_cnn.csv",
             RUTA_MODELOS / "cnn_neumonia.keras"):
    print(f"  {'OK' if ruta.exists() else 'FALTA'}  {ruta.relative_to(RAIZ)}")
