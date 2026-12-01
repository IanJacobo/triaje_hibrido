# ============================================================================
# UNIVERSIDAD TECNOLÓGICA DE LA COSTA
# Carrera: ITIID | Grupo: ITIID71
# Asignatura: Fundamentos de Inteligencia Artificial
# Unidad 3: Integración del Sistema Híbrido
# Equipo: [Nombres de los integrantes]
# Fecha: 18 de noviembre de 2026
#
# OBJETIVO:
#   Integrar el modelo ML (mejor_modelo.pkl) con el motor de reglas
#   (base_conocimiento.json) en un sistema híbrido que:
#     1. Recibe datos del usuario (JSON).
#     2. Escala con scaler.pkl.
#     3. Predice con el modelo ML.
#     4. Valida con el motor de reglas.
#     5. Devuelve un diagnóstico final.
#
# INSTRUCCIONES:
#   1. ANTES de ejecutar, asegúrate de tener TODOS estos archivos:
#      - models/mejor_modelo.pkl     (jueves 12)
#      - models/scaler.pkl           (miércoles 11)
#      - models/columnas.pkl         (miércoles 11)
#      - rules/base_conocimiento.json (lunes 16)
#      - rule_engine.py              (martes 17)
#   2. Pega TODO este archivo en una celda de Google Colab.
#   3. Ejecuta la celda (Shift + Enter).
#   4. Prueba con los 3 casos de prueba que se indican.
#   5. Escribe 'salir' para terminar.
#
# FLUJO:
#
#   Usuario (JSON)
#         │
#         ▼
#   ┌─────────────┐
#   │ Preprocesar │  ← scaler.pkl + columnas.pkl
#   └─────┬───────┘
#         │
#         ▼
#   ┌─────────────┐
#   │ Modelo ML   │  → predicción + probabilidades
#   └─────┬───────┘
#         │
#         ▼
#   ┌─────────────┐
#   │ Motor       │  → valida con 15 reglas IF-THEN
#   │ de Reglas   │
#   └─────┬───────┘
#         │
#         ▼
#   Resultado final → docs/ultima_prediccion.json
#
# CONCEPTOS CLAVE:
#   1. SISTEMA HÍBRIDO: combina ML (patrones) + Reglas (lógica experta).
#   2. SCALER: normaliza la entrada del usuario para que coincida con
#      la escala del entrenamiento.
#   3. ORDEN DE COLUMNAS: el modelo espera las features en un orden
#      específico (guardado en columnas.pkl).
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
import sys
import json
import joblib
import pandas as pd
from datetime import datetime

# Agregar src al path para importar rule_engine
# (necesario si rule_engine.py está en la carpeta src/)
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
sys.path.append('src')
sys.path.append('.')

from rule_engine import RuleEngine

print("✅ Librerías cargadas")


# ============================================================================
# PASO 2: DEFINIR LA CLASE SISTEMAHIBRIDO
# ============================================================================
class SistemaHibrido:
    """
    Sistema que combina Machine Learning + Motor de Reglas.
    """

    def __init__(self, ruta_modelo, ruta_reglas, ruta_scaler, ruta_columnas):
        print("\n🚀 Inicializando Sistema Híbrido...")

        # Cargar modelo ML
        self.modelo = joblib.load(ruta_modelo)
        print(f"✅ Modelo ML cargado: {type(self.modelo).__name__}")

        # Cargar scaler
        self.scaler = joblib.load(ruta_scaler)
        print(f"✅ Scaler cargado")

        # Cargar orden de columnas
        self.columnas = joblib.load(ruta_columnas)
        print(f"✅ Orden de columnas cargado ({len(self.columnas)} features)")

        # Inicializar motor de reglas
        self.motor_reglas = RuleEngine()
        self.motor_reglas.cargar_reglas(ruta_reglas)

        print("✨ Sistema listo\n")

    def predecir(self, datos_entrada):
        """Flujo completo del sistema híbrido."""
        print("\n" + "=" * 70)
        print("🩺 SISTEMA HÍBRIDO - PREDICCIÓN")
        print("=" * 70)

        # PASO 1: Construir DataFrame respetando el orden de columnas
        df_entrada = pd.DataFrame([datos_entrada])

        # Verificar que estén todas las columnas necesarias
        faltantes = [c for c in self.columnas if c not in df_entrada.columns]
        if faltantes:
            raise ValueError(f"Faltan columnas en la entrada: {faltantes}")

        # Reordenar columnas exactamente como en entrenamiento
        df_entrada = df_entrada[self.columnas]

        # PASO 2: Escalar con el scaler entrenado
        X_entrada_scaled = self.scaler.transform(df_entrada)

        # PASO 3: Predicción ML
        prediccion_ml = self.modelo.predict(X_entrada_scaled)[0]

        probabilidades = None
        if hasattr(self.modelo, 'predict_proba'):
            probabilidades = self.modelo.predict_proba(X_entrada_scaled)[0].tolist()

        print(f"\n🤖 PREDICCIÓN ML:")
        print(f"   Resultado: {prediccion_ml}")
        if probabilidades:
            print(f"   Probabilidades: {probabilidades}")

        # PASO 4: Validación con reglas
        print(f"\n📋 VALIDANDO CON REGLAS...")
        resultado = self.motor_reglas.validar_prediccion_ml(
            str(prediccion_ml),
            dict(datos_entrada),
        )

        # Combinar resultados
        respuesta_final = {
            'timestamp':        datetime.now().isoformat(),
            'entrada':          datos_entrada,
            'ml': {
                'prediccion':     str(prediccion_ml),
                'probabilidades': probabilidades,
            },
            'validacion_reglas': resultado,
            'resultado_final':   resultado['prediccion_final'],
        }

        print("\n" + "=" * 70)
        print("🎯 RESULTADO FINAL")
        print("=" * 70)
        print(f"   {respuesta_final['resultado_final']}")
        print("=" * 70 + "\n")

        return respuesta_final


# ============================================================================
# PASO 3: VERIFICAR ARCHIVOS NECESARIOS
# ============================================================================
def verificar_archivos():
    """Verifica que existan todos los archivos necesarios."""
    archivos = {
        'models/mejor_modelo.pkl':      'Modelo ML (día 12)',
        'models/scaler.pkl':            'Scaler (día 11)',
        'models/columnas.pkl':          'Orden de columnas (día 11)',
        'rules/base_conocimiento.json': 'Reglas IF-THEN (día 16)',
    }

    print("=" * 70)
    print("🔎 VERIFICANDO ARCHIVOS NECESARIOS")
    print("=" * 70)

    todos_ok = True
    for ruta, descripcion in archivos.items():
        existe = os.path.exists(ruta)
        icono  = "✅" if existe else "❌"
        print(f"  {icono} {ruta}  ({descripcion})")
        if not existe:
            todos_ok = False

    if not todos_ok:
        print("\n❌ FALTAN ARCHIVOS CRÍTICOS")
        print("   Ejecuta primero las actividades de los días indicados.")
        return False

    print("✅ Todos los archivos están presentes\n")
    return True


# ============================================================================
# PASO 4: EJECUCIÓN DE LOS 3 CASOS DE PRUEBA
# ============================================================================
def ejecutar_casos_prueba(sistema):
    """Ejecuta los 3 casos de prueba automáticamente."""

    casos = {
        "Caso 1: Escenario claro": {
            "fiebre": 39.5,
            "tos_seca": 1,
            "edad": 65,
            "presion_sistolica": 145,
            "presion_diastolica": 92,
            "bmi": 28.0,
            "glucosa": 150,
        },
        "Caso 2: Escenario ambiguo": {
            "fiebre": 37.2,
            "tos_seca": 0,
            "edad": 30,
            "presion_sistolica": 120,
            "presion_diastolica": 80,
            "bmi": 22.0,
            "glucosa": 90,
        },
        "Caso 3: Escenario crítico": {
            "fiebre": 40.0,
            "tos_seca": 1,
            "edad": 70,
            "presion_sistolica": 160,
            "presion_diastolica": 95,
            "bmi": 32.0,
            "glucosa": 190,
        },
    }

    resultados = {}

    for nombre, datos in casos.items():
        print("\n" + "=" * 70)
        print(f"📋 {nombre}")
        print("=" * 70)
        print(f"   Entrada: {datos}")

        try:
            resultado = sistema.predecir(datos)
            resultados[nombre] = resultado
        except Exception as e:
            print(f"❌ Error en {nombre}: {e}")
            resultados[nombre] = {'error': str(e)}

    # Guardar resultados
    os.makedirs('docs', exist_ok=True)
    with open('docs/ultima_prediccion.json', 'w', encoding='utf-8') as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)

    return resultados


# ============================================================================
# PASO 5: FUNCIÓN PRINCIPAL
# ============================================================================
def main():
    # Verificar archivos
    if not verificar_archivos():
        return

    # Inicializar sistema
    sistema = SistemaHibrido(
        ruta_modelo='models/mejor_modelo.pkl',
        ruta_reglas='rules/base_conocimiento.json',
        ruta_scaler='models/scaler.pkl',
        ruta_columnas='models/columnas.pkl',
    )

    # Menú de opciones
    print("=" * 70)
    print("🩺 SISTEMA HÍBRIDO - MENÚ")
    print("=" * 70)
    print("  1 → Ejecutar los 3 casos de prueba automáticamente")
    print("  2 → Modo interactivo (ingresar datos manualmente)")
    print("=" * 70)

    opcion = input("\n👉 Elige una opción (1 o 2): ").strip()

    if opcion == "1":
        # Ejecutar los 3 casos automáticamente
        resultados = ejecutar_casos_prueba(sistema)

        # Resumen final
        print("\n" + "=" * 70)
        print("✅ RESUMEN DE SALIDA")
        print("=" * 70)

        for nombre, res in resultados.items():
            if 'error' in res:
                print(f"  ❌ {nombre}: ERROR")
            else:
                print(f"  ✅ {nombre}")
                print(f"      → {res['resultado_final']}")

        print(f"\n  ✅ docs/ultima_prediccion.json")
        print("\n" + "=" * 70)
        print("🎉 ACTIVIDAD COMPLETADA")
        print("📸 Toma captura de este bloque y súbela a Classroom.")
        print("=" * 70)

    elif opcion == "2":
        # Modo interactivo
        print("\n" + "=" * 70)
        print("📝 MODO INTERACTIVO")
        print("=" * 70)
        print("Ingresa los datos del paciente en formato JSON.")
        print("Escribe 'salir' para terminar.")
        print()
        print("Ejemplo:")
        print('  {"fiebre": 39.5, "tos_seca": 1, "edad": 65,')
        print('   "presion_sistolica": 145, "presion_diastolica": 92,')
        print('   "bmi": 28.0, "glucosa": 150}')
        print("=" * 70 + "\n")

        while True:
            entrada = input("\n📝 Datos (JSON): ").strip()

            if entrada.lower() == 'salir':
                print("\n👋 ¡Hasta luego!")
                break

            if entrada == '':
                print("⚠️ Entrada vacía. Intenta de nuevo.")
                continue

            try:
                datos = json.loads(entrada)
                resultado = sistema.predecir(datos)

                # Guardar resultado
                os.makedirs('docs', exist_ok=True)
                with open('docs/ultima_prediccion.json', 'w', encoding='utf-8') as f:
                    json.dump(resultado, f, indent=2, ensure_ascii=False)
                print(f"💾 Resultado guardado en docs/ultima_prediccion.json")

            except json.JSONDecodeError as e:
                print(f"❌ Error: JSON inválido -> {e}")
            except ValueError as e:
                print(f"❌ Error de datos: {e}")
            except Exception as e:
                print(f"❌ Error inesperado: {e}")
    else:
        print("⚠️ Opción no válida. Ejecuta de nuevo y elige 1 o 2.")


# ============================================================================
# EJECUTAR
# ============================================================================
if __name__ == "__main__":
    main()