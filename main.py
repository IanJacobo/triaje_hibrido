# ============================================================================
# UNIVERSIDAD TECNOLÓGICA DE LA COSTA
# Carrera: ITIID | Grupo: ITIID71
# Asignatura: Fundamentos de Inteligencia Artificial
# Proyecto Integrador | Sprint 2 | Programa principal
# Equipo: [Nombres de los integrantes]
#
# OBJETIVO:
#   Punto de entrada del sistema de triaje híbrido. Une el modelo ML y el
#   motor de reglas (src/fusion_hibrida.py) en un menú sencillo:
#     1. Ejecutar los 3 pacientes de la demo (sano, límite, crítico).
#     2. Capturar un paciente nuevo, variable por variable.
#     3. Reporte MULTIMODAL: datos tabulares + reglas + radiografía (CNN).
#
# EJECUCIÓN (desde la raíz del proyecto):
#   python main.py
#
# REQUISITOS PREVIOS:
#   - rules/reglas_experto.json
#   - models/mejor_modelo.pkl y models/columnas.pkl
#     (se generan con: python notebooks/02_modelos_supervisados.py)
# ============================================================================

import json
import sys
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.append(str(RAIZ / "src"))

# Archivos sin los cuales el sistema no puede arrancar
ARCHIVOS_NECESARIOS = {
    "rules/reglas_experto.json": "Reglas IF-THEN (Sprint 1)",
    "models/mejor_modelo.pkl":   "Modelo ML (python notebooks/02_modelos_supervisados.py)",
    "models/columnas.pkl":       "Orden de columnas (mismo script)",
}

# Rango aceptado para cada variable al capturar un paciente a mano.
# Evita errores de dedo (ej. edad = 700) y mantiene datos clínicamente posibles.
VARIABLES = {
    "fiebre":             ("Temperatura en °C",            float, 34.0, 43.0),
    "edad":               ("Edad en años",                 int,   0,    120),
    "presion_sistolica":  ("Presión sistólica (mmHg)",     int,   60,   250),
    "presion_diastolica": ("Presión diastólica (mmHg)",    int,   30,   150),
    "bmi":                ("Índice de masa corporal",      float, 10.0, 70.0),
    "glucosa":            ("Glucosa (mg/dL)",              float, 30.0, 600.0),
    "tos_seca":           ("Tos seca (1 = sí, 0 = no)",    int,   0,    1),
}

# Los 3 pacientes que pide el PDF para la demo en vivo
CASOS_DEMO = {
    "Paciente 1: SANO": {
        "fiebre": 36.6, "edad": 30, "presion_sistolica": 118,
        "presion_diastolica": 76, "bmi": 22.0, "glucosa": 90, "tos_seca": 0,
    },
    "Paciente 2: CASO LÍMITE": {
        "fiebre": 38.0, "edad": 45, "presion_sistolica": 128,
        "presion_diastolica": 84, "bmi": 27.0, "glucosa": 110, "tos_seca": 1,
    },
    "Paciente 3: CASO CRÍTICO": {
        "fiebre": 40.5, "edad": 72, "presion_sistolica": 165,
        "presion_diastolica": 102, "bmi": 32.0, "glucosa": 190, "tos_seca": 1,
    },
}


def verificar_archivos():
    """Comprueba que existan los archivos necesarios antes de arrancar."""
    print("=" * 70)
    print("VERIFICANDO ARCHIVOS")
    print("=" * 70)
    todos = True
    for ruta, descripcion in ARCHIVOS_NECESARIOS.items():
        existe = (RAIZ / ruta).exists()
        print(f"  {'OK   ' if existe else 'FALTA'} {ruta}  ({descripcion})")
        todos = todos and existe
    if not todos:
        print("\nFaltan archivos. Genera primero los que aparecen como FALTA.")
    return todos


def mostrar_reporte(nombre, paciente, r):
    """Imprime el reporte de un paciente en pantalla."""
    print("\n" + "=" * 70)
    print(f"{nombre}")
    print("=" * 70)
    for variable, valor in paciente.items():
        print(f"  {variable:<20}: {valor}")

    print("\n  --- Modelo de aprendizaje automático ---")
    print(f"  Probabilidad de riesgo   : {r['p_ml']:.1%}")
    print("\n  --- Motor de reglas expertas ---")
    if r["diagnosticos"]:
        for d in r["diagnosticos"]:
            print(f"  [{d['regla']}] {d['conclusion']:<36} conf {d['confianza']:.2f}")
    else:
        print("  (ninguna regla se disparó)")
    print(f"  Confianza máxima de riesgo: {r['confianza_reglas']:.2f}")

    print("\n  --- Fusión híbrida ---")
    print(f"  Puntaje fusionado        : {r['puntaje_fusion']:.3f}")
    print(f"  >>> ALERTA CONJUNTA: {r['alerta']} <<<")
    if r["discrepancia"]:
        print("  Aviso: el modelo y las reglas discrepan; se recomienda revisión médica.")


def guardar_resultados(resultados):
    """Guarda los reportes en docs/ultima_prediccion.json."""
    carpeta = RAIZ / "docs"
    carpeta.mkdir(exist_ok=True)
    salida = {"timestamp": datetime.now().isoformat(timespec="seconds"),
              "pacientes": resultados}
    ruta = carpeta / "ultima_prediccion.json"
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)
    print(f"\nResultados guardados en {ruta.relative_to(RAIZ)}")


def ejecutar_demo(sistema):
    """Opción 1: evalúa los 3 pacientes de la demo y muestra un resumen."""
    resultados = {}
    for nombre, datos in CASOS_DEMO.items():
        r = sistema.evaluar(datos)
        mostrar_reporte(nombre, datos, r)
        resultados[nombre] = {"entrada": datos, "resultado": r}

    print("\n" + "=" * 70)
    print("RESUMEN")
    print("=" * 70)
    for nombre, info in resultados.items():
        r = info["resultado"]
        print(f"  {nombre:<28} P(ML)={r['p_ml']:.2f}  "
              f"reglas={r['confianza_reglas']:.2f}  ->  ALERTA {r['alerta']}")
    guardar_resultados(resultados)


def pedir_valor(variable):
    """Pide un valor por teclado y lo repite hasta que sea válido."""
    descripcion, tipo, minimo, maximo = VARIABLES[variable]
    while True:
        texto = input(f"  {variable} - {descripcion} [{minimo}-{maximo}]: ").strip()
        try:
            valor = tipo(texto.replace(",", "."))   # acepta 38,5 y 38.5
        except ValueError:
            print("    Valor no numérico. Intenta de nuevo.")
            continue
        if not minimo <= valor <= maximo:
            print(f"    Fuera de rango ({minimo} a {maximo}). Intenta de nuevo.")
            continue
        return valor


def modo_interactivo(sistema):
    """Opción 2: captura un paciente y lo evalúa. Se repite hasta decir 'n'."""
    resultados = {}
    contador = 1
    while True:
        print("\n" + "=" * 70)
        print(f"CAPTURA DE PACIENTE NUEVO #{contador}")
        print("=" * 70)
        paciente = {v: pedir_valor(v) for v in VARIABLES}
        nombre = f"Paciente interactivo #{contador}"
        r = sistema.evaluar(paciente)
        mostrar_reporte(nombre, paciente, r)
        resultados[nombre] = {"entrada": paciente, "resultado": r}
        contador += 1

        otra = input("\n¿Evaluar otro paciente? (s/n): ").strip().lower()
        if otra != "s":
            break
    guardar_resultados(resultados)


def main():
    if not verificar_archivos():
        return

    # Se importa aquí para que, si faltan archivos, el mensaje sea claro
    # y no un error de importación o de carga del modelo.
    from fusion_hibrida import SistemaHibrido
    sistema = SistemaHibrido()
    print(f"\nSistema listo: {len(sistema.motor.reglas)} reglas + "
          f"modelo {type(sistema.modelo.named_steps['modelo']).__name__}")

    while True:
        print("\n" + "=" * 70)
        print("SISTEMA HÍBRIDO DE TRIAJE CLÍNICO - MENÚ")
        print("=" * 70)
        print("  1 -> Ejecutar los 3 pacientes de la demo")
        print("  2 -> Capturar un paciente nuevo")
        print("  3 -> Reporte multimodal (datos + reglas + radiografía CNN)")
        print("  4 -> Salir")
        opcion = input("\nElige una opción (1, 2, 3 o 4): ").strip()

        if opcion == "1":
            ejecutar_demo(sistema)
        elif opcion == "2":
            modo_interactivo(sistema)
        elif opcion == "3":
            # Se importa aquí: TensorFlow tarda en cargar y solo se necesita en esta opción
            from reporte_multimodal import demo
            demo()
        elif opcion == "4":
            print("\nHasta luego.")
            break
        else:
            print("Opción no válida.")


if __name__ == "__main__":
    main()
