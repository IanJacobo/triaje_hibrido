# ============================================================================
# UNIVERSIDAD TECNOLÓGICA DE LA COSTA
# Carrera: ITIID | Grupo: ITIID71
# Asignatura: Fundamentos de Inteligencia Artificial
# Unidad 3: Adquisición y Limpieza de Datos
# Equipo: [Nombres de los integrantes]
# Fecha: 10 de noviembre de 2026
#
# OBJETIVO:
#   Cargar un dataset real, analizar valores faltantes, limpiarlo y
#   guardarlo listo para el preprocesamiento del miércoles.
#
# INSTRUCCIONES:
#   1. Pega TODO este archivo en una celda de Google Colab.
#   2. Ejecuta la celda (Shift + Enter).
#   3. Al final verás un bloque "✅ RESUMEN DE SALIDA".
#   4. Toma captura y descarga el CSV. Súbelos a Classroom.
#
# CONCEPTOS CLAVE:
#   1. DATASET      → Tabla con filas (registros) y columnas (features).
#   2. NaN          → Valores faltantes (celdas vacías). Rompen los
#                     algoritmos de ML, hay que limpiarlos.
#   3. PANDAS       → Librería para manipular tablas (DataFrame).
#   4. IMPUTACIÓN   → Rellenar NaN con un valor estimado (mediana/moda).
# ============================================================================


# ============================================================================
# PASO 0: INSTALAR DEPENDENCIAS (solo si faltan)
# ============================================================================
import sys, subprocess
try:
    import seaborn  # noqa: F401
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "seaborn"])


# ============================================================================
# PASO 1: IMPORTAR LIBRERÍAS
# ============================================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# EXPLICACIÓN:
# - os           : crear carpetas si no existen
# - numpy        : operaciones matemáticas y generación de datos
# - pandas       : manipulación de tablas (DataFrame)
# - matplotlib   : gráficas básicas
# - seaborn      : gráficas estadísticas más bonitas (heatmap)

print("✅ Librerías cargadas")


# ============================================================================
# PASO 2: CREAR EL DATASET
# ============================================================================
# Dataset SINTÉTICO de pacientes con exactamente las mismas variables
# que usarán las reglas IF-THEN del día 16. Así el modelo ML (día 12) y
# el motor de reglas (día 17) "hablan el mismo idioma" y la integración
# del día 18 funcionará sin errores de features.

np.random.seed(42)   # semilla para reproducibilidad
n = 300              # 300 pacientes

df = pd.DataFrame({
    'fiebre':             np.round(np.random.uniform(36.0, 41.0, n), 1),
    'edad':               np.random.randint(18, 85, n),
    'presion_sistolica':  np.random.randint(100, 180, n),
    'presion_diastolica': np.random.randint(60, 110, n),
    'bmi':                np.round(np.random.uniform(18.0, 40.0, n), 1),
    'glucosa':            np.random.randint(70, 200, n),
    'tos_seca':           np.random.randint(0, 2, n),   # 1=seca, 0=no
})

# Etiqueta (target): 1 = riesgo de neumonía, 0 = sin riesgo
# Lógica INTENCIONALMENTE alineada con las reglas R001 y R002 del día 16.
df['target'] = ((df['fiebre'] > 38.5) & (df['tos_seca'] == 1)).astype(int)

# ---------------------------------------------------------------
# Simulamos "suciedad": 15 NaN en 'glucosa' y 10 en 'bmi'.
# ---------------------------------------------------------------
idx_glucosa = np.random.choice(df.index, 15, replace=False)
idx_bmi     = np.random.choice(df.index, 10, replace=False)
df.loc[idx_glucosa, 'glucosa'] = np.nan
df.loc[idx_bmi,     'bmi']     = np.nan

print(f"✅ Dataset creado: {df.shape[0]} filas × {df.shape[1]} columnas")


# ============================================================================
# PASO 3: EXPLORAR EL DATASET
# ============================================================================
print("\n" + "=" * 65)
print("📊 INFORMACIÓN GENERAL DEL DATASET")
print("=" * 65)

print(f"\nShape (filas, columnas): {df.shape}")
print(f"\nPrimeras 5 filas:")
print(df.head())
print(f"\nTipos de datos por columna:")
print(df.dtypes)
print(f"\nEstadísticas descriptivas:")
print(df.describe())


# ============================================================================
# PASO 4: ANALIZAR VALORES FALTANTES
# ============================================================================
print("\n" + "=" * 65)
print("🔍 ANÁLISIS DE VALORES FALTANTES")
print("=" * 65)

missing_values = df.isnull().sum()
# EXPLICACIÓN:
# - df.isnull()  → True/False por cada celda (True si está vacía)
# - .sum()       → suma los True por columna (True=1, False=0)

print("Columnas con valores faltantes:")
print(missing_values[missing_values > 0])
print(f"\nTotal de celdas vacías: {missing_values.sum()}")


# ============================================================================
# PASO 5: VISUALIZAR VALORES FALTANTES (heatmap)
# ============================================================================
os.makedirs('../docs', exist_ok=True)

plt.figure(figsize=(12, 5))
sns.heatmap(df.isnull(), cbar=False, cmap='viridis', yticklabels=False)
plt.title('Mapa de valores faltantes (amarillo = faltante)')
plt.tight_layout()
plt.savefig('../docs/missing_values.png', dpi=100)
plt.show()
print("✅ Gráfica guardada en ../docs/missing_values.png")


# ============================================================================
# PASO 6: LIMPIAR DATOS (imputar con mediana)
# ============================================================================
print("\n" + "=" * 65)
print("🧹 LIMPIEZA DE DATOS")
print("=" * 65)

# Imputar columnas numéricas con la MEDIANA.
# Usamos asignación directa (sin inplace=True) para evitar warnings
# de pandas 2.x.
for col in df.select_dtypes(include=[np.number]).columns:
    if df[col].isnull().sum() > 0:
        mediana = df[col].median()
        df[col] = df[col].fillna(mediana)
        print(f"  • {col}: imputado con mediana = {mediana:.2f}")

print(f"\nValores faltantes restantes: {df.isnull().sum().sum()}")
print(f"Dataset después de limpieza: {df.shape}")


# ============================================================================
# PASO 7: VISUALIZAR DISTRIBUCIÓN DEL TARGET
# ============================================================================
plt.figure(figsize=(8, 5))
conteo = df['target'].value_counts().sort_index()
barras = plt.bar(['Sin riesgo (0)', 'Riesgo (1)'], conteo.values,
                 color=['skyblue', 'salmon'])

# Poner el número arriba de cada barra
for barra, valor in zip(barras, conteo.values):
    plt.text(barra.get_x() + barra.get_width()/2, barra.get_height() + 2,
             str(valor), ha='center', fontweight='bold')

plt.title('Distribución de la variable target')
plt.ylabel('Cantidad de pacientes')
plt.ylim(0, conteo.max() * 1.15)
plt.tight_layout()
plt.savefig('../docs/target_distribution.png', dpi=100)
plt.show()
print("✅ Gráfica guardada en ../docs/target_distribution.png")


# ============================================================================
# PASO 8: GUARDAR EL DATASET LIMPIO
# ============================================================================
os.makedirs('../data/processed', exist_ok=True)
ruta_salida = '../data/processed/dataset_clean.csv'
df.to_csv(ruta_salida, index=False)
print(f"\n✅ Dataset limpio guardado en: {ruta_salida}")


# ============================================================================
# ✅ RESUMEN DE SALIDA (captura esto para Classroom)
# ============================================================================
print("\n" + "=" * 65)
print("✅ RESUMEN DE SALIDA")
print("=" * 65)

archivos_esperados = [
    "../docs/missing_values.png",
    "../docs/target_distribution.png",
    "../data/processed/dataset_clean.csv",
]

for ruta in archivos_esperados:
    existe = os.path.exists(ruta)
    icono  = "✅" if existe else "❌"
    print(f"  {icono} {ruta}")

print(f"\nDimensiones del dataset limpio: {df.shape}")
print(f"Columnas: {list(df.columns)}")
print(f"Valores faltantes finales: {df.isnull().sum().sum()}")
print(f"Balance del target:")
print(f"  • Sin riesgo (0): {(df['target']==0).sum()}")
print(f"  • Riesgo     (1): {(df['target']==1).sum()}")

print("\n" + "=" * 65)
print("🎉 ACTIVIDAD COMPLETADA")
print("📸 Toma captura de este bloque y súbela a Classroom.")
print("=" * 65)