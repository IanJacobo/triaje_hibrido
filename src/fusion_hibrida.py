# ============================================================================
# UNIVERSIDAD TECNOLÓGICA DE LA COSTA
# Carrera: ITIID | Grupo: ITIID71
# Asignatura: Fundamentos de Inteligencia Artificial
# Proyecto Integrador | Sprint 2 | Módulo 2: Fusión híbrida ML + Reglas
# Equipo: [Nombres de los integrantes]
#
# OBJETIVO:
#   Combinar la probabilidad de riesgo del mejor modelo ML con la confianza
#   del motor de reglas JSON para emitir UNA alerta conjunta.
#
# EJECUCIÓN (desde la raíz del proyecto):
#   python src/fusion_hibrida.py
#
# REGLA DE FUSIÓN:
#   puntaje = PESO_ML * P_ml + (1 - PESO_ML) * C_reglas
#     P_ml     : probabilidad de riesgo (clase 1) que da el modelo, en [0, 1]
#     C_reglas : mayor confianza entre las reglas de RIESGO disparadas
#                (0 si no se dispara ninguna; R11 'sin alerta' no cuenta)
#   Además, si ML y reglas difieren en más de UMBRAL_DISCREPANCIA, se marca
#   "revisión médica por discrepancia" (en salud, desacuerdo = revisar).
# ============================================================================

import sys
from pathlib import Path

import joblib
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "src"))
from motor_reglas import MotorReglas  # noqa: E402

# ----------------------------------------------------------------------------
# PARÁMETROS DE LA FUSIÓN (se pueden justificar y ajustar en el informe)
# ----------------------------------------------------------------------------
PESO_ML = 0.5               # 0.5 = ML y reglas pesan igual
UMBRAL_ALTA = 0.75          # puntaje >= 0.75  -> alerta ALTA
UMBRAL_MEDIA = 0.40         # puntaje >= 0.40  -> alerta MEDIA
UMBRAL_DISCREPANCIA = 0.40  # |P_ml - C_reglas| > 0.40 -> revisar

# Conclusiones que NO son de riesgo (no deben subir la alerta)
CONCLUSIONES_SIN_RIESGO = {"sin_alerta_clinica"}


class SistemaHibrido:
    """Une el modelo ML (Pipeline con scaler) y el motor de reglas."""

    def __init__(self, ruta_modelo=None, ruta_columnas=None, ruta_reglas=None):
        ruta_modelo = ruta_modelo or RAIZ / "models" / "mejor_modelo.pkl"
        ruta_columnas = ruta_columnas or RAIZ / "models" / "columnas.pkl"

        self.modelo = joblib.load(ruta_modelo)        # Pipeline: scaler + modelo
        self.columnas = joblib.load(ruta_columnas)    # orden de las 7 variables
        self.motor = MotorReglas()
        if ruta_reglas:
            self.motor.cargar_reglas(ruta_reglas)
        else:
            self.motor.cargar_reglas()

    def _probabilidad_ml(self, paciente):
        """P(riesgo) según el modelo. El Pipeline escala internamente."""
        # DataFrame con el MISMO orden de columnas del entrenamiento
        fila = pd.DataFrame([paciente])[self.columnas]
        return float(self.modelo.predict_proba(fila)[0][1])

    def _confianza_reglas(self, diagnosticos):
        """Mayor confianza entre las reglas de riesgo disparadas (0 si no hay)."""
        confianzas = [d["confianza"] for d in diagnosticos
                      if d["conclusion"] not in CONCLUSIONES_SIN_RIESGO]
        return max(confianzas) if confianzas else 0.0

    def evaluar(self, paciente):
        """Devuelve un dict con ML, reglas, puntaje fusionado y alerta final."""
        p_ml = self._probabilidad_ml(paciente)
        diagnosticos = self.motor.inferir(paciente)   # ya ordenados por confianza
        c_reglas = self._confianza_reglas(diagnosticos)

        # Fusión: promedio ponderado
        puntaje = PESO_ML * p_ml + (1 - PESO_ML) * c_reglas

        if puntaje >= UMBRAL_ALTA:
            alerta = "ALTA"
        elif puntaje >= UMBRAL_MEDIA:
            alerta = "MEDIA"
        else:
            alerta = "BAJA"

        # Si ML y reglas no coinciden, no se descarta el caso: se sube a revisión
        discrepancia = abs(p_ml - c_reglas) > UMBRAL_DISCREPANCIA
        if discrepancia and alerta == "BAJA":
            alerta = "MEDIA"

        return {
            "p_ml": round(p_ml, 4),
            "confianza_reglas": round(c_reglas, 4),
            "puntaje_fusion": round(puntaje, 4),
            "alerta": alerta,
            "discrepancia": discrepancia,
            "diagnosticos": diagnosticos,
        }


def mostrar(nombre, paciente, r):
    """Imprime el reporte de un paciente."""
    print("\n" + "=" * 70)
    print(f"PACIENTE: {nombre}")
    print("=" * 70)
    print(f"Datos: {paciente}")
    print(f"  P(riesgo) del modelo ML    : {r['p_ml']:.3f}")
    print(f"  Confianza máx. de reglas   : {r['confianza_reglas']:.3f}")
    print(f"  Puntaje fusionado          : {r['puntaje_fusion']:.3f}")
    print(f"  ALERTA CONJUNTA            : {r['alerta']}"
          + ("  (revisión por discrepancia ML vs reglas)" if r["discrepancia"] else ""))
    print("  Reglas disparadas:")
    for d in r["diagnosticos"][:4]:
        print(f"    [{d['regla']}] {d['conclusion']} (conf {d['confianza']:.2f})")
    if len(r["diagnosticos"]) > 4:
        print(f"    ... y {len(r['diagnosticos']) - 4} más")


if __name__ == "__main__":
    sistema = SistemaHibrido()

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
        mostrar(nombre, datos, sistema.evaluar(datos))
