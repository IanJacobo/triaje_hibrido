# ============================================================================
# UNIVERSIDAD TECNOLÓGICA DE LA COSTA
# Carrera: ITIID | Grupo: ITIID71
# Asignatura: Fundamentos de Inteligencia Artificial
# Unidad 3: Entrenamiento de Modelos
# Equipo: [Nombres de los integrantes]
# Fecha: 12 de noviembre de 2026
#
# OBJETIVO:
#   Entrenar 4 modelos de clasificación (Random Forest, Árbol de Decisión,
#   SVM, KNN), evaluarlos y exportar el mejor como mejor_modelo.pkl.
#
# INSTRUCCIONES:
#   1. ANTES de ejecutar, asegúrate de haber corrido el miércoles
#      (data_preprocessing.py) para tener train.csv y test.csv.
#   2. Pega TODO este archivo en una celda de Google Colab.
#   3. Ejecuta la celda (Shift + Enter).
#   4. Al final verás un bloque "✅ RESUMEN DE SALIDA".
#   5. Toma captura y descarga el modelo. Súbelos a Classroom.
#
# CONCEPTOS CLAVE:
#   1. RANDOM FOREST      → Muchos árboles de decisión que "votan".
#                           Robusto y preciso.
#   2. ÁRBOL DE DECISIÓN  → Hace preguntas tipo "¿fiebre > 38?" → sí/no
#                           → otra pregunta → ... hasta predecir.
#   3. SVM                → Encuentra el "mejor límite" (hiperplano)
#                           que separa las clases.
#   4. KNN                → Clasifica un dato nuevo según los K datos
#                           más cercanos.
#   5. ACCURACY           → % de predicciones correctas.
#   6. JOBLIB             → Guarda/carga modelos entrenados (.pkl).
#
# ⚠️ IMPORTANTE SOBRE SVM:
#   Usamos SVC(probability=True) para que el modelo tenga predict_proba().
#   Sin eso, main.py (día 18) fallará al pedir probabilidades.
# ============================================================================


# ============================================================================
# PASO 0: INSTALAR DEPENDENCIAS (solo si faltan)
# ============================================================================
import sys, subprocess
try:
    import sklearn  # noqa: F401
    import joblib   # noqa: F401
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "scikit-learn", "joblib"])


# ============================================================================
# PASO 1: IMPORTAR LIBRERÍAS
# ============================================================================
import os
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# EXPLICACIÓN:
# - RandomForestClassifier : bosque aleatorio
# - DecisionTreeClassifier : árbol de decisión
# - SVC                    : Support Vector Classifier (SVM)
# - KNeighborsClassifier   : K-Nearest Neighbors
# - accuracy_score         : métrica de precisión (% de aciertos)
# - joblib                 : guardar/cargar modelos

print("✅ Librerías cargadas")


# ============================================================================
# PASO 2: CARGAR DATOS PREPROCESADOS
# ============================================================================
ruta_train = '../data/processed/train.csv'
ruta_test  = '../data/processed/test.csv'

# Verificar que existan (el alumno debió correr el miércoles)
for ruta in [ruta_train, ruta_test]:
    if not os.path.exists(ruta):
        raise FileNotFoundError(
            f"❌ No se encontró {ruta}.\n"
            "   Ejecuta primero el archivo del miércoles (data_preprocessing.py)."
        )

# Cargar train y test
df_train = pd.read_csv(ruta_train)
df_test  = pd.read_csv(ruta_test)

# Separar features (X) y target (y)
X_train = df_train.drop('target', axis=1)
y_train = df_train['target']

X_test  = df_test.drop('target', axis=1)
y_test  = df_test['target']

print("\n" + "=" * 65)
print("📊 DATOS CARGADOS")
print("=" * 65)
print(f"Train: {X_train.shape}  →  {len(y_train)} muestras")
print(f"Test:  {X_test.shape}   →  {len(y_test)} muestras")
print(f"Features ({X_train.shape[1]}): {list(X_train.columns)}")


# ============================================================================
# PASO 3: ENTRENAMIENTO DE MODELOS
# ============================================================================
print("\n" + "=" * 65)
print("🤖 ENTRENAMIENTO DE MODELOS")
print("=" * 65)

# ----------------------------------------------------------------------------
# MODELO 1: RANDOM FOREST
# ----------------------------------------------------------------------------
print("\n🌲 Entrenando Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=100,
    # EXPLICACIÓN: número de árboles (más = mejor pero más lento)
    max_depth=10,
    # EXPLICACIÓN: profundidad máxima (evita sobreajuste)
    random_state=42
    # EXPLICACIÓN: semilla para reproducibilidad
)
rf_model.fit(X_train, y_train)
# EXPLICACIÓN: .fit() ENTRENA el modelo con X_train e y_train
print("   ✅ Random Forest entrenado")

# ----------------------------------------------------------------------------
# MODELO 2: ÁRBOL DE DECISIÓN
# ----------------------------------------------------------------------------
print("\n🌳 Entrenando Árbol de Decisión...")
dt_model = DecisionTreeClassifier(
    max_depth=5,
    # EXPLICACIÓN: árboles más simples (evita sobreajuste)
    random_state=42
)
dt_model.fit(X_train, y_train)
print("   ✅ Árbol de Decisión entrenado")

# ----------------------------------------------------------------------------
# MODELO 3: SVM
# ----------------------------------------------------------------------------
print("\n🔷 Entrenando SVM...")
svm_model = SVC(
    kernel='rbf',
    # EXPLICACIÓN: 'rbf' (Radial Basis Function) es el kernel más común
    C=1.0,
    # EXPLICACIÓN: regularización (C alto = menos tolerante a errores)
    probability=True,
    # ⚠️ CRÍTICO: habilita predict_proba() para main.py
    random_state=42
)
svm_model.fit(X_train, y_train)
print("   ✅ SVM entrenado (con probability=True)")

# ----------------------------------------------------------------------------
# MODELO 4: KNN
# ----------------------------------------------------------------------------
print("\n📍 Entrenando KNN...")
knn_model = KNeighborsClassifier(
    n_neighbors=5
    # EXPLICACIÓN: mira los 5 datos más cercanos y vota la mayoría
)
knn_model.fit(X_train, y_train)
print("   ✅ KNN entrenado")


# ============================================================================
# PASO 4: EVALUACIÓN DE MODELOS
# ============================================================================
print("\n" + "=" * 65)
print("📊 EVALUACIÓN DE MODELOS")
print("=" * 65)

modelos = {
    'Random Forest':     rf_model,
    'Árbol de Decisión': dt_model,
    'SVM':               svm_model,
    'KNN':               knn_model,
}

resultados = {}

for nombre, modelo in modelos.items():
    y_pred   = modelo.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    resultados[nombre] = accuracy
    print(f"  {nombre:20s}: Accuracy = {accuracy:.4f}  ({accuracy*100:.2f}%)")
    # EXPLICACIÓN:
    # - modelo.predict(X_test) genera predicciones
    # - accuracy_score compara con y_test (los valores reales)
    # - :20s alinea el texto a 20 caracteres
    # - :.4f formatea con 4 decimales


# ============================================================================
# PASO 5: EXPORTAR EL MEJOR MODELO
# ============================================================================
print("\n" + "=" * 65)
print("🏆 EXPORTACIÓN DEL MEJOR MODELO")
print("=" * 65)

mejor_nombre   = max(resultados, key=resultados.get)
# EXPLICACIÓN: encuentra la clave con el valor máximo
mejor_modelo   = modelos[mejor_nombre]
mejor_accuracy = resultados[mejor_nombre]

print(f"\n🏆 Mejor modelo: {mejor_nombre}")
print(f"   Accuracy:     {mejor_accuracy:.4f}  ({mejor_accuracy*100:.2f}%)")

# Guardar el mejor modelo
os.makedirs('../models', exist_ok=True)
joblib.dump(mejor_modelo, '../models/mejor_modelo.pkl')
# EXPLICACIÓN:
# - joblib.dump() guarda el modelo en un archivo binario
# - .pkl es la extensión de "pickle" (serialización de Python)
# - main.py (día 18) cargará este archivo para predecir

print("\n✅ Modelo exportado a: ../models/mejor_modelo.pkl")


# ============================================================================
# PASO 6: PRUEBA RÁPIDA DEL MODELO GUARDADO
# ============================================================================
print("\n" + "=" * 65)
print("🧪 PRUEBA RÁPIDA DEL MODELO GUARDADO")
print("=" * 65)

# Cargar el modelo recién guardado (verifica que se guardó bien)
modelo_cargado = joblib.load('../models/mejor_modelo.pkl')

# Tomar la primera muestra del test
primera_muestra = X_test.iloc[0:1]

# Predecir
prediccion = modelo_cargado.predict(primera_muestra)
real       = y_test.iloc[0]

print(f"Muestra de prueba (primeras 3 features): {primera_muestra.values[0][:3]}")
print(f"Predicción del modelo:                   {prediccion[0]}")
print(f"Valor real:                              {real}")
print(f"¿Acertó?                                 {'✅ Sí' if prediccion[0] == real else '❌ No'}")

# Probar probabilidades (solo si el modelo lo soporta)
if hasattr(modelo_cargado, 'predict_proba'):
    probabilidades = modelo_cargado.predict_proba(primera_muestra)[0]
    print(f"Probabilidades:                          {probabilidades}")
    print(f"  → P(clase 0): {probabilidades[0]:.4f}")
    print(f"  → P(clase 1): {probabilidades[1]:.4f}")
else:
    print("ℹ️ Este modelo no soporta predict_proba()")


# ============================================================================
# ✅ RESUMEN DE SALIDA (captura esto para Classroom)
# ============================================================================
print("\n" + "=" * 65)
print("✅ RESUMEN DE SALIDA")
print("=" * 65)

archivos_esperados = [
    "../models/mejor_modelo.pkl",
]

for ruta in archivos_esperados:
    existe = os.path.exists(ruta)
    icono  = "✅" if existe else "❌"
    tamano = f"{os.path.getsize(ruta)/1024:.1f} KB" if existe else "N/A"
    print(f"  {icono} {ruta}  ({tamano})")

print(f"\n🏆 Mejor modelo: {mejor_nombre}")
print(f"   Accuracy:     {mejor_accuracy:.4f}  ({mejor_accuracy*100:.2f}%)")

print(f"\n📊 Comparación de los 4 modelos:")
for nombre, acc in sorted(resultados.items(), key=lambda x: -x[1]):
    barra = "█" * int(acc * 30)
    print(f"  {nombre:20s}: {acc:.4f}  {barra}")

print("\n" + "=" * 65)
print("🎉 ACTIVIDAD COMPLETADA")
print("📸 Toma captura de este bloque y súbela a Classroom.")
print("=" * 65)