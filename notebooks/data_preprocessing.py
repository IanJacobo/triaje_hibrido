# ============================================================================
# UNIVERSIDAD TECNOLÓGICA DE LA COSTA
# Carrera: ITIID | Grupo: ITIID71
# Asignatura: Fundamentos de Inteligencia Artificial
# Unidad 3: Preprocesamiento y División de Datos
# Equipo: [Nombres de los integrantes]
# Fecha: 11 de noviembre de 2026
#
# OBJETIVO:
#   Codificar variables, dividir los datos en entrenamiento (80%) y
#   prueba (20%), normalizarlos y guardar TODO lo necesario para que
#   el modelo se pueda usar después (scaler.pkl y columnas.pkl).
#
# INSTRUCCIONES:
#   1. ANTES de ejecutar, asegúrate de haber corrido el archivo del
#      martes (data_cleaning.py) para tener dataset_clean.csv.
#   2. Pega TODO este archivo en una celda de Google Colab.
#   3. Ejecuta la celda (Shift + Enter).
#   4. Al final verás un bloque "✅ RESUMEN DE SALIDA".
#   5. Toma captura y descarga los archivos. Súbelos a Classroom.
#
# CONCEPTOS CLAVE:
#   1. FEATURES (X) vs TARGET (y):
#        X = características de entrada (fiebre, edad, bmi...)
#        y = lo que queremos predecir (target: 0 o 1)
#   2. TRAIN/TEST SPLIT:
#        Train (80%) → para entrenar el modelo
#        Test  (20%) → para probar qué tan bien predice
#   3. STANDARDSCALER:
#        Normaliza los datos para que tengan media=0 y desviación=1.
#        MUY IMPORTANTE: el scaler se entrena SOLO con train y se
#        guarda para reutilizarlo después (evita "data leakage").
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
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# EXPLICACIÓN:
# - os                : crear carpetas si no existen
# - pandas            : manipulación de tablas
# - numpy             : operaciones numéricas
# - joblib            : guardar/cargar objetos (scaler, modelo)
# - train_test_split  : divide datos en train y test
# - StandardScaler    : normaliza (media=0, desviación=1)
# - LabelEncoder      : convierte texto a números (0,1,2...)

print("✅ Librerías cargadas")


# ============================================================================
# PASO 2: CARGAR EL DATASET LIMPIO
# ============================================================================
ruta_dataset = '../data/processed/dataset_clean.csv'

# Verificar que el archivo exista (el alumno debió correr el martes)
if not os.path.exists(ruta_dataset):
    raise FileNotFoundError(
        f"❌ No se encontró {ruta_dataset}.\n"
        "   Ejecuta primero el archivo del martes (data_cleaning.py)."
    )

df = pd.read_csv(ruta_dataset)

print("\n" + "=" * 65)
print("📊 DATASET CARGADO")
print("=" * 65)
print(f"Shape: {df.shape}")
print(f"Columnas: {list(df.columns)}")
print(f"\nPrimeras 3 filas:")
print(df.head(3))


# ============================================================================
# PASO 3: SEPARAR FEATURES (X) Y TARGET (y)
# ============================================================================
X = df.drop('target', axis=1)
# EXPLICACIÓN:
# - df.drop('target', axis=1): elimina la columna target
# - axis=1 significa "columna" (axis=0 sería fila)
# - X contiene todas las características menos el target

y = df['target']
# EXPLICACIÓN: y contiene solo la columna target (0 o 1)

print("\n" + "=" * 65)
print("🔀 FEATURES vs TARGET")
print("=" * 65)
print(f"Features (X): {X.shape}  →  {X.shape[0]} filas × {X.shape[1]} columnas")
print(f"Target   (y): {y.shape}  →  {y.shape[0]} valores")
print(f"Columnas de X: {list(X.columns)}")


# ============================================================================
# PASO 4: CODIFICACIÓN DE VARIABLES CATEGÓRICAS
# ============================================================================
print("\n" + "=" * 65)
print("🔤 CODIFICACIÓN DE VARIABLES")
print("=" * 65)

categorical_cols = X.select_dtypes(include=['object']).columns
# EXPLICACIÓN: selecciona columnas de tipo texto (object)

print(f"Columnas categóricas encontradas: {len(categorical_cols)}")

if len(categorical_cols) > 0:
    le = LabelEncoder()
    for col in categorical_cols:
        X[col] = le.fit_transform(X[col])
        print(f"  • {col}: codificada")
    print("✅ Variables categóricas codificadas")
else:
    print("✓ No hay variables categóricas que codificar")
    print("  (todas las features ya son numéricas)")


# ============================================================================
# PASO 5: DIVISIÓN TRAIN/TEST (80/20)
# ============================================================================
print("\n" + "=" * 65)
print("✂️ DIVISIÓN TRAIN / TEST")
print("=" * 65)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    # EXPLICACIÓN: 20% para prueba, 80% para entrenamiento
    random_state=42,
    # EXPLICACIÓN: semilla para reproducibilidad (siempre divide igual)
    stratify=y
    # EXPLICACIÓN: mantiene la proporción de clases en train y test
)

print(f"Tamaño de Train: {X_train.shape}  ({(1-0.2)*100:.0f}%)")
print(f"Tamaño de Test:  {X_test.shape}   ({0.2*100:.0f}%)")
print(f"\nDistribución de clases en train:")
print(f"  • Sin riesgo (0): {(y_train==0).sum()}")
print(f"  • Riesgo     (1): {(y_train==1).sum()}")
print(f"\nDistribución de clases en test:")
print(f"  • Sin riesgo (0): {(y_test==0).sum()}")
print(f"  • Riesgo     (1): {(y_test==1).sum()}")


# ============================================================================
# PASO 6: NORMALIZACIÓN CON STANDARDSCALER
# ============================================================================
print("\n" + "=" * 65)
print("⚖️ NORMALIZACIÓN DE DATOS")
print("=" * 65)

scaler = StandardScaler()

# IMPORTANTE: fit_transform SOLO en train
X_train_scaled = scaler.fit_transform(X_train)
# EXPLICACIÓN:
# - fit(): calcula la media y desviación de X_train
# - transform(): aplica la fórmula (x - media) / desviación
# - Resultado: datos con media≈0 y desviación≈1

# En test SOLO transform (NO fit_transform)
X_test_scaled = scaler.transform(X_test)
# EXPLICACIÓN:
# - Usamos la media y desviación calculadas de X_train
# - Esto evita "data leakage" (fuga de información test→train)

print("✅ Datos normalizados")
print(f"Media después de escalar:      {X_train_scaled.mean():.6f}  (≈0)")
print(f"Desviación después de escalar: {X_train_scaled.std():.6f}  (≈1)")


# ============================================================================
# PASO 7: GUARDAR TRAIN Y TEST COMO CSV
# ============================================================================
os.makedirs('../data/processed', exist_ok=True)

# Convertir arrays numpy de vuelta a DataFrame
df_train = pd.DataFrame(X_train_scaled, columns=X.columns)
df_train['target'] = y_train.values
df_train.to_csv('../data/processed/train.csv', index=False)

df_test = pd.DataFrame(X_test_scaled, columns=X.columns)
df_test['target'] = y_test.values
df_test.to_csv('../data/processed/test.csv', index=False)

print("\n✅ Archivos CSV guardados:")
print(f"  • train.csv: {df_train.shape}")
print(f"  • test.csv:  {df_test.shape}")


# ============================================================================
# PASO 8: GUARDAR SCALER Y COLUMNAS (¡CRÍTICO!)
# ============================================================================
# ⚠️ ESTE PASO ES EL MÁS IMPORTANTE DEL DÍA.
# Sin el scaler.pkl, main.py (día 18) predecirá mal porque recibirá
# datos en escala original y el modelo espera datos escalados.
# Sin columnas.pkl, el orden de las features puede cambiar y el modelo
# predecirá cualquier cosa.

os.makedirs('../models', exist_ok=True)

joblib.dump(scaler, '../models/scaler.pkl')
print("\n✅ Scaler guardado en: ../models/scaler.pkl")

joblib.dump(list(X.columns), '../models/columnas.pkl')
print("✅ Orden de columnas guardado en: ../models/columnas.pkl")


# ============================================================================
# ✅ RESUMEN DE SALIDA (captura esto para Classroom)
# ============================================================================
print("\n" + "=" * 65)
print("✅ RESUMEN DE SALIDA")
print("=" * 65)

archivos_esperados = [
    "../data/processed/train.csv",
    "../data/processed/test.csv",
    "../models/scaler.pkl",
    "../models/columnas.pkl",
]

for ruta in archivos_esperados:
    existe = os.path.exists(ruta)
    icono  = "✅" if existe else "❌"
    print(f"  {icono} {ruta}")

print(f"\nDimensiones:")
print(f"  • train.csv:  {df_train.shape}")
print(f"  • test.csv:   {df_test.shape}")
print(f"\nFeatures ({len(X.columns)}): {list(X.columns)}")
print(f"Escalado correcto:")
print(f"  • Media train:       {X_train_scaled.mean():.6f}  (≈0)")
print(f"  • Desviación train:  {X_train_scaled.std():.6f}  (≈1)")

print("\n" + "=" * 65)
print("🎉 ACTIVIDAD COMPLETADA")
print("📸 Toma captura de este bloque y súbela a Classroom.")
print("=" * 65)