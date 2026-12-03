# ============================================================================
# UNIVERSIDAD TECNOLÓGICA DE LA COSTA
# Carrera: ITIID | Grupo: ITIID71
# Asignatura: Fundamentos de Inteligencia Artificial
# Proyecto Integrador | Sprint 4 | Integración multimodal
# Equipo: [Nombres de los integrantes]
#
# OBJETIVO:
#   Reporte final que integra las TRES fuentes de evidencia de un paciente:
#     1. Datos tabulares  -> modelo ML (probabilidad de riesgo)
#     2. Reglas expertas  -> motor de reglas JSON (confianza)
#     3. Radiografía      -> CNN (probabilidad de neumonía)
#
# EJECUCIÓN (desde la raíz del proyecto):
#   python src/reporte_multimodal.py
#
# REGLA DE FUSIÓN MULTIMODAL:
#   puntaje_final = PESO_TABULAR * puntaje_tabular + (1 - PESO_TABULAR) * P_cnn
#     puntaje_tabular : resultado de fusion_hibrida.py (ML + reglas)
#     P_cnn           : probabilidad de PNEUMONIA que da la CNN
#   Si la imagen y los datos tabulares difieren en más de UMBRAL_DISCREPANCIA,
#   un caso BAJA sube a MEDIA para revisión médica.
# ============================================================================

import json
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "src"))
from fusion_hibrida import (SistemaHibrido, UMBRAL_ALTA,  # noqa: E402
                            UMBRAL_MEDIA)

RUTA_CNN = RAIZ / "models" / "cnn_neumonia.keras"
DIR_RADIOGRAFIAS = RAIZ / "data" / "raw" / "chest_xray" / "test"
TAM_IMG = 160                   # debe coincidir con el usado al entrenar la CNN

PESO_TABULAR = 0.6              # los datos clínicos pesan un poco más que la imagen
UMBRAL_DISCREPANCIA = 0.40


class ModuloCNN:
    """Carga la CNN entrenada y calcula P(neumonía) de una radiografía."""

    def __init__(self, ruta_modelo=RUTA_CNN):
        import tensorflow as tf            # import local: tarda, solo si se usa
        self.tf = tf
        self.modelo = tf.keras.models.load_model(ruta_modelo)

    def probabilidad(self, ruta_imagen):
        tf = self.tf
        contenido = tf.io.read_file(str(ruta_imagen))
        imagen = tf.io.decode_image(contenido, channels=3, expand_animations=False)
        imagen = tf.image.resize(imagen, (TAM_IMG, TAM_IMG))
        # La normalización a [-1, 1] ya va DENTRO del modelo; se pasa 0-255.
        imagen = tf.expand_dims(imagen, axis=0)       # añade la dimensión de lote
        return float(self.modelo.predict(imagen, verbose=0)[0][0])


class ReporteMultimodal:
    """Combina SistemaHibrido (tabular + reglas) con la CNN (imagen)."""

    def __init__(self):
        self.sistema = SistemaHibrido()
        self.cnn = ModuloCNN()

    def evaluar(self, paciente, ruta_imagen):
        tabular = self.sistema.evaluar(paciente)
        p_cnn = self.cnn.probabilidad(ruta_imagen)

        puntaje = PESO_TABULAR * tabular["puntaje_fusion"] + (1 - PESO_TABULAR) * p_cnn
        if puntaje >= UMBRAL_ALTA:
            alerta = "ALTA"
        elif puntaje >= UMBRAL_MEDIA:
            alerta = "MEDIA"
        else:
            alerta = "BAJA"

        discrepancia = abs(tabular["puntaje_fusion"] - p_cnn) > UMBRAL_DISCREPANCIA
        if discrepancia and alerta == "BAJA":
            alerta = "MEDIA"

        return {
            "p_ml": tabular["p_ml"],
            "confianza_reglas": tabular["confianza_reglas"],
            "puntaje_tabular": tabular["puntaje_fusion"],
            "p_cnn": round(p_cnn, 4),
            "puntaje_final": round(puntaje, 4),
            "alerta": alerta,
            "discrepancia": discrepancia,
            "diagnosticos": tabular["diagnosticos"],
            "imagen": str(Path(ruta_imagen).name),
        }


def mostrar(nombre, paciente, r):
    """Imprime el reporte multimodal de un paciente."""
    print("\n" + "=" * 70)
    print(f"REPORTE MULTIMODAL - {nombre}")
    print("=" * 70)
    print(f"Datos clínicos: {paciente}")
    print(f"Radiografía   : {r['imagen']}")
    print("\n  1. Modelo ML (datos tabulares)")
    print(f"     P(riesgo)             : {r['p_ml']:.1%}")
    print("  2. Motor de reglas expertas")
    for d in r["diagnosticos"][:3]:
        print(f"     [{d['regla']}] {d['conclusion']} (conf {d['confianza']:.2f})")
    if len(r["diagnosticos"]) > 3:
        print(f"     ... y {len(r['diagnosticos']) - 3} regla(s) más")
    print(f"     Confianza máx. riesgo : {r['confianza_reglas']:.2f}")
    print(f"     -> Puntaje tabular (ML + reglas): {r['puntaje_tabular']:.3f}")
    print("  3. CNN (radiografía)")
    print(f"     P(neumonía)           : {r['p_cnn']:.1%}")
    print(f"\n  PUNTAJE FINAL: {r['puntaje_final']:.3f}")
    print(f"  >>> ALERTA MULTIMODAL: {r['alerta']} <<<")
    if r["discrepancia"]:
        print("  Aviso: la imagen y los datos clínicos discrepan; revisión médica recomendada.")


def elegir_imagen(clase, indice):
    """Toma la n-ésima radiografía de la carpeta de prueba de una clase."""
    carpeta = DIR_RADIOGRAFIAS / clase
    archivos = sorted(p for p in carpeta.iterdir()
                      if p.suffix.lower() in (".jpeg", ".jpg", ".png"))
    return archivos[indice]


def demo():
    """3 pacientes de la demo, cada uno con una radiografía del conjunto de prueba."""
    if not RUTA_CNN.exists():
        print("Falta models/cnn_neumonia.keras. Ejecuta primero:")
        print("  python notebooks/04_cnn_radiografias.py")
        return None
    if not (DIR_RADIOGRAFIAS / "NORMAL").exists():
        print(f"No se encontraron radiografías en {DIR_RADIOGRAFIAS}")
        return None

    reporte = ReporteMultimodal()
    casos = {
        "Paciente 1: SANO": (
            {"fiebre": 36.6, "edad": 30, "presion_sistolica": 118,
             "presion_diastolica": 76, "bmi": 22.0, "glucosa": 90, "tos_seca": 0},
            elegir_imagen("NORMAL", 0)),
        "Paciente 2: CASO LÍMITE": (
            {"fiebre": 38.0, "edad": 45, "presion_sistolica": 128,
             "presion_diastolica": 84, "bmi": 27.0, "glucosa": 110, "tos_seca": 1},
            elegir_imagen("PNEUMONIA", 0)),
        "Paciente 3: CASO CRÍTICO": (
            {"fiebre": 40.5, "edad": 72, "presion_sistolica": 165,
             "presion_diastolica": 102, "bmi": 32.0, "glucosa": 190, "tos_seca": 1},
            elegir_imagen("PNEUMONIA", 1)),
    }

    salida = {}
    for nombre, (paciente, imagen) in casos.items():
        r = reporte.evaluar(paciente, imagen)
        mostrar(nombre, paciente, r)
        salida[nombre] = {"entrada": paciente, "resultado": r}

    print("\n" + "=" * 70)
    print("RESUMEN MULTIMODAL")
    print("=" * 70)
    for nombre, info in salida.items():
        r = info["resultado"]
        print(f"  {nombre:<26} tabular={r['puntaje_tabular']:.2f}  "
              f"CNN={r['p_cnn']:.2f}  final={r['puntaje_final']:.2f}  -> {r['alerta']}")

    ruta = RAIZ / "docs" / "reporte_multimodal.json"
    ruta.parent.mkdir(exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump({"timestamp": datetime.now().isoformat(timespec="seconds"),
                   "pacientes": salida}, f, indent=2, ensure_ascii=False)
    print(f"\nGuardado en {ruta.relative_to(RAIZ)}")
    return salida


if __name__ == "__main__":
    demo()
