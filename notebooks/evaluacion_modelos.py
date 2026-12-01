# ============================================================================
# UNIVERSIDAD TECNOLÓGICA DE LA COSTA
# Carrera: ITIID | Grupo: ITIID71
# Asignatura: Fundamentos de Inteligencia Artificial
# Unidad 3: Evaluación de Modelos
# Equipo: [Nombres de los integrantes]
# Fecha: 13 de noviembre de 2026
#
# OBJETIVO:
#   Evaluar el mejor modelo entrenado el jueves: generar la matriz de
#   confusión, calcular accuracy/precision/recall/F1 y guardar las
#   gráficas y métricas que irán al artículo IEEE.
#
# INSTRUCCIONES:
#   1. ANTES de ejecutar, asegúrate de haber corrido el jueves
#      (model_training.py) para tener mejor_modelo.pkl.
#   2. Pega TODO este archivo en una celda de Google Colab.
#   3. Ejecuta la celda (Shift + Enter).
#   4. Al final verás un bloque "✅ RESUMEN DE SALIDA".
#   5. Toma captura y descarga los archivos. Súbelos a Classroom.
#
# CONCEPTOS CLAVE:
#   1. MATRIZ DE CONFUSIÓN (2x2):
#        VP (Verdadero Positivo)  → predije 1 y era 1  ✅
#        VN (Verdadero Negativo)  → predije 0 y era 0  ✅
#        FP (Falso Positivo)      → predije 1 y era 0  ❌ (Error Tipo I)
#        FN (Falso Negativo)      → predije 0 y era 1  ❌ (Error Tipo II)
#   2. ACCURACY  = (VP + VN) / Total           → % de aciertos
#   3. PRECISION = VP / (VP + FP)              → de los que predije 1,
#                                                 ¿cuántos lo eran?
#   4. RECALL    = VP / (VP + FN)              → de los que eran 1,
#                                                 ¿cuántos detecté?
#   5. F1-SCORE  = 2 · (Precision · Recall) / (Precision + Recall)
#                                              → balance entre ambas
# ============================================================================


# ============================================================================
# PASO 0: INSTALAR DEPENDENCIAS (solo si faltan)
# ============================================================================
import sys, subprocess
try:
    import sklearn  # noqa: F401
    import joblib   # noqa: F401
    import seaborn  # noqa: F401
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "scikit-learn", "joblib", "seaborn"])


# ============================================================================
# PASO 1: IMPORTAR LIBRERÍAS
# ============================================================================
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

print("✅ Librerías cargadas")


# ============================================================================
# PASO 2: CARGAR DATOS DE PRUEBA Y MODELO
# ============================================================================
ruta_test   = '../data/processed/test.csv'
ruta_modelo = '../models/mejor_modelo.pkl'

for ruta in [ruta_test, ruta_modelo]:
    if not os.path.exists(ruta):
        raise FileNotFoundError(
            f"❌ No se encontró {ruta}.\n"
            "   Ejecuta primero el archivo del jueves (model_training.py)."
        )

# Cargar test
df_test = pd.read_csv(ruta_test)
y_test  = df_test['target']
X_test  = df_test.drop('target', axis=1)

# Cargar modelo
modelo = joblib.load(ruta_modelo)

print("\n" + "=" * 65)
print("📊 DATOS Y MODELO CARGADOS")
print("=" * 65)
print(f"Test: {X_test.shape}  →  {len(y_test)} muestras")
print(f"Modelo: {type(modelo).__name__}")


# ============================================================================
# PASO 3: GENERAR PREDICCIONES
# ============================================================================
print("\n" + "=" * 65)
print("🤖 GENERANDO PREDICCIONES")
print("=" * 65)

y_pred = modelo.predict(X_test)

print(f"Predicciones generadas: {len(y_pred)}")
print(f"\nPrimeras 10 predicciones vs reales:")
print(f"  Predichas: {y_pred[:10]}")
print(f"  Reales:    {y_test.values[:10]}")

# Probar probabilidades (solo si el modelo lo soporta)
y_proba = None
if hasattr(modelo, 'predict_proba'):
    y_proba = modelo.predict_proba(X_test)
    print(f"\nProbabilidades generadas: shape = {y_proba.shape}")
else:
    print("\nℹ️ Este modelo no soporta predict_proba()")


# ============================================================================
# PASO 4: MATRIZ DE CONFUSIÓN
# ============================================================================
print("\n" + "=" * 65)
print("🔲 MATRIZ DE CONFUSIÓN")
print("=" * 65)

cm = confusion_matrix(y_test, y_pred)
# EXPLICACIÓN:
# - confusion_matrix devuelve:
#       [[VN, FP],
#        [FN, VP]]

VN = cm[0][0]
FP = cm[0][1]
FN = cm[1][0]
VP = cm[1][1]

print("Matriz 2x2:")
print(f"  [[VN={VN}, FP={FP}],")
print(f"   [FN={FN}, VP={VP}]]")
print(f"\nInterpretación:")
print(f"  ✅ Verdaderos Negativos (VN): {VN}  → predijo 0 y era 0")
print(f"  ✅ Verdaderos Positivos (VP): {VP}  → predijo 1 y era 1")
print(f"  ❌ Falsos Positivos     (FP): {FP}  → predijo 1 y era 0")
print(f"  ❌ Falsos Negativos     (FN): {FN}  → predijo 0 y era 1")

# Visualizar con heatmap
os.makedirs('../docs', exist_ok=True)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Predijo 0', 'Predijo 1'],
    yticklabels=['Real 0', 'Real 1'],
    cbar=True,
)
plt.title('Matriz de Confusión')
plt.ylabel('Valor Real')
plt.xlabel('Valor Predicho')
plt.tight_layout()
plt.savefig('../docs/confusion_matrix.png', dpi=100)
plt.show()
print("\n✅ Gráfica guardada en ../docs/confusion_matrix.png")


# ============================================================================
# PASO 5: MÉTRICAS DE EVALUACIÓN
# ============================================================================
print("\n" + "=" * 65)
print("📈 MÉTRICAS DE EVALUACIÓN")
print("=" * 65)

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall    = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1        = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print(f"Accuracy:  {accuracy:.4f}  ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f}  ({precision*100:.2f}%)")
print(f"Recall:    {recall:.4f}  ({recall*100:.2f}%)")
print(f"F1-Score:  {f1:.4f}  ({f1*100:.2f}%)")

# Reporte por clase
print("\n" + "-" * 65)
print("Reporte detallado por clase:")
print("-" * 65)
print(classification_report(
    y_test, y_pred,
    target_names=['Sin riesgo (0)', 'Riesgo (1)'],
    zero_division=0,
))


# ============================================================================
# PASO 6: VISUALIZACIÓN DE MÉTRICAS EN BARRAS
# ============================================================================
plt.figure(figsize=(8, 5))
metricas      = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
valores       = [accuracy, precision, recall, f1]
colores       = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']
barras        = plt.bar(metricas, valores, color=colores)

for barra, valor in zip(barras, valores):
    plt.text(
        barra.get_x() + barra.get_width()/2,
        barra.get_height() + 0.02,
        f'{valor:.4f}',
        ha='center',
        fontweight='bold',
    )

plt.title('Métricas de Evaluación del Modelo')
plt.ylabel('Valor')
plt.ylim(0, 1.15)
plt.tight_layout()
plt.savefig('../docs/metricas_barras.png', dpi=100)
plt.show()
print("✅ Gráfica guardada en ../docs/metricas_barras.png")


# ============================================================================
# PASO 7: INTERPRETACIÓN (llenar en Markdown o en el artículo)
# ============================================================================
print("\n" + "=" * 65)
print("📝 GUÍA DE INTERPRETACIÓN")
print("=" * 65)
print("""
Responde estas 4 preguntas en tu artículo IEEE:

1. ¿Qué significa el Accuracy obtenido?
   → Ej: "El modelo acertó el XX% de las predicciones, lo que
     indica que distingue bien entre pacientes con y sin riesgo."

2. ¿Cuántos verdaderos positivos (VP) y falsos negativos (FN) hay?
   → VP = {vp}, FN = {fn}
   → Ej: "De los {vp_plus_fn} pacientes con riesgo, el modelo
     detectó correctamente {vp} y falló en {fn}."

3. ¿El modelo tiene más errores de tipo FP o FN?
   → FP = {fp}, FN = {fn}
   → Recuerda: en contexto médico, un FN es más grave porque
     se le dice "sano" a alguien que está enfermo.

4. ¿El modelo es adecuado para el problema? ¿Por qué?
   → Argumenta usando Recall: si es alto, se detectan bien los
     enfermos; si es bajo, se escapan casos.
""".format(vp=VP, fn=FN, fp=FP, vp_plus_fn=VP + FN))


# ============================================================================
# PASO 8: GUARDAR MÉTRICAS EN CSV
# ============================================================================
resultados = {
    'accuracy':        accuracy,
    'precision':       precision,
    'recall':          recall,
    'f1_score':        f1,
    'VN':              VN,
    'FP':              FP,
    'FN':              FN,
    'VP':              VP,
    'modelo':          type(modelo).__name__,
}

df_resultados = pd.DataFrame([resultados])
df_resultados.to_csv('../docs/metricas_evaluacion.csv', index=False)
print("\n✅ Métricas guardadas en ../docs/metricas_evaluacion.csv")


# ============================================================================
# ✅ RESUMEN DE SALIDA (captura esto para Classroom)
# ============================================================================
print("\n" + "=" * 65)
print("✅ RESUMEN DE SALIDA")
print("=" * 65)

archivos_esperados = [
    "../docs/confusion_matrix.png",
    "../docs/metricas_barras.png",
    "../docs/metricas_evaluacion.csv",
]

for ruta in archivos_esperados:
    existe = os.path.exists(ruta)
    icono  = "✅" if existe else "❌"
    print(f"  {icono} {ruta}")

print(f"\n📊 Métricas del modelo ({type(modelo).__name__}):")
print(f"  • Accuracy:  {accuracy:.4f}")
print(f"  • Precision: {precision:.4f}")
print(f"  • Recall:    {recall:.4f}")
print(f"  • F1-Score:  {f1:.4f}")

print(f"\n🔲 Matriz de confusión:")
print(f"  • VN = {VN}   (predijo 0, era 0)")
print(f"  • FP = {FP}   (predijo 1, era 0)")
print(f"  • FN = {FN}   (predijo 0, era 1)")
print(f"  • VP = {VP}   (predijo 1, era 1)")

print("\n" + "=" * 65)
print("🎉 ACTIVIDAD COMPLETADA")
print("📸 Toma captura de este bloque y súbela a Classroom.")
print("=" * 65)