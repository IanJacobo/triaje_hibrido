# ============================================================================
# Pruebas unitarias del motor de reglas (Sprint 1)
#
# EJECUCIÓN (desde la raíz del proyecto):
#   python tests/test_reglas.py
#
# Usa `unittest`, que ya viene con Python (no hay que instalar nada).
# Cada prueba arma un paciente y verifica qué reglas deben (o no) dispararse.
# Los pacientes "límite" tienen valores EXACTOS en el umbral (ej. fiebre 38.5)
# para comprobar que > y >= se comportan como se espera.
# ============================================================================

import sys
import unittest
from pathlib import Path

# Permite importar src/motor_reglas.py desde la carpeta tests/
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from motor_reglas import MotorReglas


def paciente(**cambios):
    """Paciente base SANO; cada prueba solo cambia lo que necesita."""
    base = {
        "fiebre": 36.6, "edad": 30, "presion_sistolica": 118,
        "presion_diastolica": 76, "bmi": 22.0, "glucosa": 90, "tos_seca": 0,
    }
    base.update(cambios)
    return base


class TestMotorReglas(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Se carga el motor una sola vez para todas las pruebas
        cls.motor = MotorReglas().cargar_reglas()

    def ids(self, datos):
        """Devuelve solo los IDs de las reglas disparadas."""
        return [d["regla"] for d in self.motor.inferir(datos)]

    # --- Estructura -------------------------------------------------------
    def test_hay_al_menos_8_reglas(self):
        self.assertGreaterEqual(len(self.motor.reglas), 8)

    # --- Paciente sano ----------------------------------------------------
    def test_sano_solo_dispara_r11(self):
        self.assertEqual(self.ids(paciente()), ["R11"])

    # --- Umbrales exactos (casos límite) ----------------------------------
    def test_fiebre_exacta_38_5_no_dispara_r01(self):
        # R01 usa ">" (estricto): 38.5 NO cuenta como fiebre alta
        ids = self.ids(paciente(fiebre=38.5, tos_seca=1))
        self.assertNotIn("R01", ids)
        self.assertIn("R09", ids)  # pero sí cae en vigilancia (<= 38.5)

    def test_fiebre_38_6_con_tos_dispara_r01(self):
        self.assertIn("R01", self.ids(paciente(fiebre=38.6, tos_seca=1)))

    def test_fiebre_exacta_40_no_dispara_r03(self):
        self.assertNotIn("R03", self.ids(paciente(fiebre=40.0)))

    def test_fiebre_40_1_dispara_r03(self):
        self.assertIn("R03", self.ids(paciente(fiebre=40.1)))

    def test_edad_exacta_60_con_glucosa_181_dispara_r02(self):
        # R02 usa ">=" en edad: 60 sí cuenta
        self.assertIn("R02", self.ids(paciente(edad=60, glucosa=181)))

    def test_edad_59_no_dispara_r02(self):
        self.assertNotIn("R02", self.ids(paciente(edad=59, glucosa=181)))

    def test_presion_140_90_dispara_r04(self):
        self.assertIn("R04", self.ids(
            paciente(presion_sistolica=140, presion_diastolica=90)))

    def test_presion_139_90_no_dispara_r04(self):
        self.assertNotIn("R04", self.ids(
            paciente(presion_sistolica=139, presion_diastolica=90)))

    # --- Caso crítico -----------------------------------------------------
    def test_critico_dispara_r10_y_queda_primero(self):
        critico = paciente(fiebre=40.5, edad=72, presion_sistolica=165,
                           presion_diastolica=102, bmi=32.0, glucosa=190,
                           tos_seca=1)
        resultado = self.motor.inferir(critico)
        self.assertEqual(resultado[0]["regla"], "R10")  # mayor confianza (0.97)
        for esperada in ("R01", "R03", "R07"):
            self.assertIn(esperada, [d["regla"] for d in resultado])

    # --- Ordenamiento -----------------------------------------------------
    def test_diagnosticos_ordenados_de_mayor_a_menor_confianza(self):
        critico = paciente(fiebre=40.5, edad=72, glucosa=190, tos_seca=1,
                           presion_sistolica=165, presion_diastolica=102,
                           bmi=32.0)
        confianzas = [d["confianza"] for d in self.motor.inferir(critico)]
        self.assertEqual(confianzas, sorted(confianzas, reverse=True))

    # --- Errores ----------------------------------------------------------
    def test_paciente_sin_variable_lanza_error(self):
        incompleto = paciente()
        del incompleto["glucosa"]
        with self.assertRaises(KeyError):
            self.motor.inferir(incompleto)


if __name__ == "__main__":
    unittest.main(verbosity=2)
