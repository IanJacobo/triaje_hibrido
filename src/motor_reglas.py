# ============================================================================
# UNIVERSIDAD TECNOLÓGICA DE LA COSTA
# Carrera: ITIID | Grupo: ITIID71
# Asignatura: Fundamentos de Inteligencia Artificial
# Proyecto Integrador | Sprint 1 | Módulo 1: Motor de Conocimiento Experto
# Equipo: [Nombres de los integrantes]
#
# OBJETIVO:
#   Cargar reglas IF-THEN desde rules/reglas_experto.json, evaluarlas contra
#   los datos de un paciente y devolver los diagnósticos ordenados de mayor
#   a menor confianza.
#
# EJECUCIÓN (desde la raíz del proyecto):
#   python src/motor_reglas.py
#
# CONCEPTOS CLAVE:
#   1. REGLA IF-THEN : SI (todas las condiciones se cumplen) ENTONCES conclusión.
#   2. CONFIANZA     : número en [0.0, 1.0] que expresa qué tan seguro es el
#                      experto de la conclusión (razonamiento con incertidumbre).
#   3. SIN eval()    : las comparaciones se hacen con el módulo `operator`,
#                      que es más seguro y fácil de explicar que eval().
# ============================================================================

import json
import operator
from pathlib import Path

import pandas as pd

# ----------------------------------------------------------------------------
# CONSTANTES
# ----------------------------------------------------------------------------
# Rutas calculadas a partir de la ubicación de ESTE archivo, así funciona
# aunque ejecutes el script desde otra carpeta.
RAIZ = Path(__file__).resolve().parent.parent
RUTA_REGLAS = RAIZ / "rules" / "reglas_experto.json"
RUTA_DATASET = RAIZ / "data" / "processed" / "dataset_clean.csv"

# Las 7 variables EXACTAS del dataset. Si una regla usa otra, es un error.
VARIABLES_VALIDAS = {
    "fiebre", "edad", "presion_sistolica", "presion_diastolica",
    "bmi", "glucosa", "tos_seca",
}

# Traduce el texto del JSON (">=") a la función de Python que compara.
# operator.ge(a, b) es lo mismo que a >= b.
OPERADORES = {
    ">":  operator.gt,
    ">=": operator.ge,
    "<":  operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
}


class MotorReglas:
    """Motor de inferencia basado en reglas con factor de confianza."""

    def __init__(self):
        # Lista de reglas (diccionarios) cargadas del JSON.
        self.reglas = []

    # ------------------------------------------------------------------------
    # CARGA Y VALIDACIÓN
    # ------------------------------------------------------------------------
    def cargar_reglas(self, ruta=RUTA_REGLAS):
        """Lee el JSON, valida cada regla y las guarda en self.reglas."""
        with open(ruta, "r", encoding="utf-8") as f:
            datos = json.load(f)  # convierte el JSON en dict de Python

        reglas = datos["reglas"]
        for regla in reglas:
            self._validar_regla(regla)

        self.reglas = reglas
        return self

    def _validar_regla(self, regla):
        """Falla con un mensaje claro si la regla tiene un error de formato."""
        for campo in ("id", "condiciones", "conclusion", "confianza"):
            if campo not in regla:
                raise ValueError(f"Regla sin campo '{campo}': {regla}")

        # La confianza debe estar entre 0.0 y 1.0
        if not 0.0 <= regla["confianza"] <= 1.0:
            raise ValueError(
                f"{regla['id']}: confianza {regla['confianza']} fuera de [0, 1]"
            )

        # Cada condición debe usar una variable y un operador válidos
        for cond in regla["condiciones"]:
            if cond["variable"] not in VARIABLES_VALIDAS:
                raise ValueError(
                    f"{regla['id']}: variable desconocida '{cond['variable']}'"
                )
            if cond["operador"] not in OPERADORES:
                raise ValueError(
                    f"{regla['id']}: operador inválido '{cond['operador']}'"
                )

    # ------------------------------------------------------------------------
    # EVALUACIÓN
    # ------------------------------------------------------------------------
    def evaluar_condicion(self, condicion, paciente):
        """Evalúa UNA condición, ej. fiebre > 38.5, con los datos del paciente."""
        variable = condicion["variable"]
        if variable not in paciente:
            raise KeyError(f"Al paciente le falta la variable '{variable}'")

        comparar = OPERADORES[condicion["operador"]]
        # Ejemplo: comparar = operator.gt -> gt(39.0, 38.5) -> True
        return comparar(paciente[variable], condicion["valor"])

    def evaluar_regla(self, regla, paciente):
        """Una regla se dispara solo si TODAS sus condiciones son verdaderas (AND)."""
        return all(
            self.evaluar_condicion(c, paciente) for c in regla["condiciones"]
        )

    def inferir(self, paciente):
        """
        Aplica todas las reglas a un paciente (dict con las 7 variables).

        Devuelve una lista de diagnósticos ordenada de MAYOR a MENOR confianza:
            [{"regla": "R10", "conclusion": "...", "confianza": 0.97, ...}, ...]
        """
        disparadas = []
        for regla in self.reglas:
            if self.evaluar_regla(regla, paciente):
                disparadas.append({
                    "regla": regla["id"],
                    "conclusion": regla["conclusion"],
                    "confianza": regla["confianza"],
                    "descripcion": regla["descripcion"],
                })

        # sorted con reverse=True ordena de mayor a menor confianza
        return sorted(disparadas, key=lambda d: d["confianza"], reverse=True)


# ============================================================================
# FUNCIONES AUXILIARES
# ============================================================================
def mostrar_diagnosticos(nombre, paciente, diagnosticos):
    """Imprime el resultado de un paciente de forma legible."""
    print("\n" + "=" * 65)
    print(f"PACIENTE: {nombre}")
    print("=" * 65)
    print(f"Datos: {paciente}")
    if not diagnosticos:
        print("  (ninguna regla se disparó)")
    for d in diagnosticos:
        print(f"  [{d['regla']}] {d['conclusion']:<36} conf = {d['confianza']:.2f}")


# ============================================================================
# PRUEBA: 3 pacientes + todo el dataset
# ============================================================================
if __name__ == "__main__":
    motor = MotorReglas().cargar_reglas()
    print(f"✅ {len(motor.reglas)} reglas cargadas y validadas")

    # Los 3 pacientes de la demo final: sano, caso límite y caso crítico
    pacientes = {
        "Sano": {
            "fiebre": 36.6, "edad": 30, "presion_sistolica": 118,
            "presion_diastolica": 76, "bmi": 22.0, "glucosa": 90, "tos_seca": 0,
        },
        "Caso límite": {
            "fiebre": 38.0, "edad": 45, "presion_sistolica": 128,
            "presion_diastolica": 84, "bmi": 27.0, "glucosa": 110, "tos_seca": 1,
        },
        "Caso crítico": {
            "fiebre": 40.5, "edad": 72, "presion_sistolica": 165,
            "presion_diastolica": 102, "bmi": 32.0, "glucosa": 190, "tos_seca": 1,
        },
    }
    for nombre, datos in pacientes.items():
        mostrar_diagnosticos(nombre, datos, motor.inferir(datos))

    # Ejecutar el motor sobre TODO el dataset limpio (criterio del Sprint 1:
    # "funcionando sobre el dataset clínico sin errores de claves")
    if RUTA_DATASET.exists():
        df = pd.read_csv(RUTA_DATASET)
        conteo = {}
        for _, fila in df.iterrows():
            # Quitamos 'target': el motor solo debe ver las 7 variables clínicas
            paciente = fila.drop("target").to_dict()
            for d in motor.inferir(paciente):
                conteo[d["regla"]] = conteo.get(d["regla"], 0) + 1

        print("\n" + "=" * 65)
        print(f"MOTOR SOBRE EL DATASET COMPLETO ({len(df)} pacientes)")
        print("=" * 65)
        for regla in motor.reglas:
            veces = conteo.get(regla["id"], 0)
            print(f"  {regla['id']}: se disparó en {veces:>3} pacientes  "
                  f"-> {regla['conclusion']}")
        print("\n✅ Sin errores de claves")
    else:
        print(f"\n⚠️ No se encontró {RUTA_DATASET}; ejecuta data_cleaning.py primero.")
