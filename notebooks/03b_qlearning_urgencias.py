# ============================================================================
# UNIVERSIDAD TECNOLÓGICA DE LA COSTA
# Carrera: ITIID | Grupo: ITIID71
# Asignatura: Fundamentos de Inteligencia Artificial
# Proyecto Integrador | Sprint 3 | Módulo 3B: Aprendizaje por Refuerzo
# Equipo: [Nombres de los integrantes]
#
# OBJETIVO:
#   Modelar la asignación de turnos en urgencias como un Proceso de Decisión
#   de Markov (MDP) y entrenar un agente con Q-Learning que aprenda qué hacer
#   con cada paciente según su nivel de riesgo y la saturación del hospital.
#
# EJECUCIÓN (desde la raíz del proyecto):
#   python notebooks/03b_qlearning_urgencias.py
#
# EL MDP:
#   ESTADOS   : (nivel_riesgo, saturacion), cada uno con 3 niveles -> 9 estados
#   ACCIONES  : alta_casa | observacion | urgencia_inmediata
#   RECOMPENSA: +10 por atención oportuna, -50 si se da de alta a un crítico
#               (más penalizaciones menores por usar mal los recursos)
#   TRANSICIÓN: llega un paciente nuevo y la saturación cambia según la acción
#
# CONCEPTOS CLAVE:
#   Q(s, a)  : valor esperado de tomar la acción a en el estado s.
#   ACTUALIZACIÓN:
#     Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]
#     alpha = tasa de aprendizaje | gamma = importancia del futuro
#   EPSILON-GREEDY: con prob. epsilon explora (acción al azar); si no, elige
#     la mejor acción conocida. Epsilon baja con el tiempo.
# ============================================================================

import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
if not matplotlib.get_backend().lower().startswith(("tk", "qt", "macosx", "wx")):
    matplotlib.use("Agg")

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "src"))
RUTA_DOCS = RAIZ / "docs"
RUTA_MODELOS = RAIZ / "models"
RUTA_DOCS.mkdir(exist_ok=True)
RUTA_MODELOS.mkdir(exist_ok=True)

SEMILLA = 42
rng = np.random.default_rng(SEMILLA)

# ============================================================================
# PASO 1: DEFINIR EL MDP
# ============================================================================
RIESGOS = ["bajo", "medio", "alto"]                       # nivel de riesgo del paciente
SATURACIONES = ["baja", "media", "alta"]                  # ocupación de urgencias
ACCIONES = ["alta_casa", "observacion", "urgencia_inmediata"]
N_RIESGO, N_SAT, N_ACC = len(RIESGOS), len(SATURACIONES), len(ACCIONES)
N_ESTADOS = N_RIESGO * N_SAT


def a_indice(riesgo, saturacion):
    """Convierte (riesgo, saturación) en un número de estado 0..8."""
    return riesgo * N_SAT + saturacion


def de_indice(estado):
    """Operación inversa: estado -> (riesgo, saturación)."""
    return divmod(estado, N_SAT)


# Recompensa base por (riesgo, acción). Filas: bajo, medio, alto.
#                     alta_casa  observacion  urgencia_inmediata
RECOMPENSA_BASE = np.array([
    [+10,   +3,   -5],   # riesgo bajo : lo oportuno es dar de alta
    [-20,  +10,   +5],   # riesgo medio: lo oportuno es observación
    [-50,  -10,  +10],   # riesgo alto : dar de alta es el peor error (-50)
])
# Penalización por saturar urgencias con quien no es crítico
PENALIZACION_SATURACION = 4


def recompensa(riesgo, saturacion, accion):
    """Recompensa inmediata de tomar 'accion' en el estado dado."""
    r = RECOMPENSA_BASE[riesgo, accion]
    # Mandar a urgencias con el servicio saturado a un paciente NO crítico
    # le quita camas a quien sí las necesita.
    if accion == 2 and saturacion == 2 and riesgo < 2:
        r -= PENALIZACION_SATURACION
    return r


# Distribución del riesgo de los pacientes que llegan.
# Se calibra con el dataset real usando el motor de reglas (Módulo 1):
#   sin reglas de riesgo -> bajo | confianza < 0.90 -> medio | >= 0.90 -> alto
def calibrar_llegadas():
    por_defecto = np.array([0.50, 0.30, 0.20])
    try:
        from motor_reglas import MotorReglas, RUTA_DATASET
        motor = MotorReglas().cargar_reglas()
        df = pd.read_csv(RUTA_DATASET).drop(columns="target")
        niveles = []
        for _, fila in df.iterrows():
            riesgo = [d["confianza"] for d in motor.inferir(fila.to_dict())
                      if d["conclusion"] != "sin_alerta_clinica"]
            c = max(riesgo) if riesgo else 0.0
            niveles.append(0 if c == 0 else (1 if c < 0.90 else 2))
        p = np.bincount(niveles, minlength=3) / len(niveles)
        return p, "dataset + motor de reglas"
    except Exception as e:                               # si algo falla, usar valores fijos
        print(f"(no se pudo calibrar con el dataset: {e})")
        return por_defecto, "valores por defecto"


P_RIESGO, origen = calibrar_llegadas()
print(f"Llegada de pacientes ({origen}):")
for nombre, p in zip(RIESGOS, P_RIESGO):
    print(f"  riesgo {nombre:<5}: {p:.1%}")


def siguiente_estado(riesgo, saturacion, accion):
    """
    Transición estocástica:
      - llega un paciente nuevo con riesgo al azar (según P_RIESGO)
      - la saturación cambia según lo que se hizo
    """
    nuevo_riesgo = rng.choice(N_RIESGO, p=P_RIESGO)
    if accion == 2:                                     # urgencia: ocupa camas
        sube = rng.random() < 0.60
        nueva_sat = min(saturacion + 1, 2) if sube else saturacion
    elif accion == 0:                                   # alta: libera camas
        baja = rng.random() < 0.50
        nueva_sat = max(saturacion - 1, 0) if baja else saturacion
    else:                                               # observación: ocupa un poco
        sube = rng.random() < 0.30
        nueva_sat = min(saturacion + 1, 2) if sube else saturacion
    return nuevo_riesgo, nueva_sat


# ============================================================================
# PASO 2: ENTRENAR EL AGENTE Q-LEARNING
# ============================================================================
EPISODIOS = 3000            # cada episodio = un turno de 20 pacientes
PASOS_POR_EPISODIO = 20
ALPHA = 0.10                # tasa de aprendizaje
GAMMA = 0.90                # factor de descuento
EPS_INICIAL, EPS_FINAL = 1.0, 0.05
DECAIMIENTO = 0.998         # epsilon *= 0.998 por episodio

Q = np.zeros((N_ESTADOS, N_ACC))        # tabla Q: 9 estados x 3 acciones
epsilon = EPS_INICIAL
recompensas_episodio = []
altas_criticas_entrenamiento = []

for ep in range(EPISODIOS):
    riesgo = rng.choice(N_RIESGO, p=P_RIESGO)
    saturacion = int(rng.integers(0, N_SAT))
    total, errores = 0.0, 0

    for _ in range(PASOS_POR_EPISODIO):
        s = a_indice(riesgo, saturacion)

        # epsilon-greedy: explorar o explotar
        if rng.random() < epsilon:
            accion = int(rng.integers(0, N_ACC))
        else:
            accion = int(np.argmax(Q[s]))

        r = recompensa(riesgo, saturacion, accion)
        if riesgo == 2 and accion == 0:
            errores += 1                                 # alta a un paciente crítico

        nuevo_riesgo, nueva_sat = siguiente_estado(riesgo, saturacion, accion)
        s_nuevo = a_indice(nuevo_riesgo, nueva_sat)

        # Ecuación de Q-Learning
        Q[s, accion] += ALPHA * (r + GAMMA * np.max(Q[s_nuevo]) - Q[s, accion])

        riesgo, saturacion = nuevo_riesgo, nueva_sat
        total += r

    recompensas_episodio.append(total)
    altas_criticas_entrenamiento.append(errores)
    epsilon = max(EPS_FINAL, epsilon * DECAIMIENTO)

recompensas_episodio = np.array(recompensas_episodio)

# ============================================================================
# PASO 3: VERIFICAR CONVERGENCIA
# ============================================================================
ventana = 100
media_movil = np.convolve(recompensas_episodio, np.ones(ventana) / ventana, mode="valid")
r_inicio = recompensas_episodio[:300].mean()
r_final = recompensas_episodio[-300:].mean()
r_prev = recompensas_episodio[-600:-300].mean()

print("\n" + "=" * 66)
print("CONVERGENCIA")
print("=" * 66)
print(f"Recompensa media por episodio, primeros 300   : {r_inicio:8.1f}")
print(f"Recompensa media por episodio, 300 anteriores : {r_prev:8.1f}")
print(f"Recompensa media por episodio, últimos 300    : {r_final:8.1f}")
print(f"Variación entre los dos últimos bloques       : "
      f"{abs(r_final - r_prev) / abs(r_final) * 100:.1f}%")
print(f"Altas a críticos por episodio (primeros 300)  : "
      f"{np.mean(altas_criticas_entrenamiento[:300]):.2f}")
print(f"Altas a críticos por episodio (últimos 300)   : "
      f"{np.mean(altas_criticas_entrenamiento[-300:]):.2f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
ax1.plot(recompensas_episodio, alpha=0.25, label="Por episodio")
ax1.plot(np.arange(ventana - 1, EPISODIOS), media_movil, color="red",
         label=f"Media móvil ({ventana})")
ax1.set_title("Convergencia del Q-Learning")
ax1.set_xlabel("Episodio")
ax1.set_ylabel("Recompensa total del turno")
ax1.legend()
ax2.plot(np.convolve(altas_criticas_entrenamiento, np.ones(ventana) / ventana, mode="valid"),
         color="darkorange")
ax2.set_title("Altas a pacientes críticos por episodio")
ax2.set_xlabel("Episodio")
ax2.set_ylabel("Errores graves (media móvil)")
plt.tight_layout()
plt.savefig(RUTA_DOCS / "qlearning_convergencia.png", dpi=110)
if matplotlib.get_backend().lower() != "agg":
    plt.show()
plt.close()

# ============================================================================
# PASO 4: POLÍTICA ÓPTIMA APRENDIDA
# ============================================================================
politica = np.argmax(Q, axis=1)
tabla_politica = pd.DataFrame(
    [[ACCIONES[politica[a_indice(r, s)]] for s in range(N_SAT)] for r in range(N_RIESGO)],
    index=[f"riesgo {x}" for x in RIESGOS],
    columns=[f"saturación {x}" for x in SATURACIONES],
)
print("\n" + "=" * 66)
print("POLÍTICA ÓPTIMA APRENDIDA")
print("=" * 66)
print(tabla_politica.to_string())

tabla_q = pd.DataFrame(
    Q, columns=ACCIONES,
    index=[f"{RIESGOS[de_indice(e)[0]]}/{SATURACIONES[de_indice(e)[1]]}" for e in range(N_ESTADOS)],
).round(2)
print("\nTabla Q (estado = riesgo/saturación):")
print(tabla_q.to_string())
tabla_q.to_csv(RUTA_DOCS / "q_table.csv")
np.save(RUTA_MODELOS / "q_table.npy", Q)

# Mapa de calor de la política
colores_accion = np.array([[politica[a_indice(r, s)] for s in range(N_SAT)]
                           for r in range(N_RIESGO)])
plt.figure(figsize=(8, 4.5))
plt.imshow(colores_accion, cmap="RdYlGn_r", vmin=-0.5, vmax=2.5)
for r in range(N_RIESGO):
    for s in range(N_SAT):
        plt.text(s, r, ACCIONES[colores_accion[r, s]].replace("_", "\n"),
                 ha="center", va="center", fontsize=9, fontweight="bold")
plt.xticks(range(N_SAT), [f"sat. {x}" for x in SATURACIONES])
plt.yticks(range(N_RIESGO), [f"riesgo {x}" for x in RIESGOS])
plt.title("Política óptima aprendida por Q-Learning")
plt.tight_layout()
plt.savefig(RUTA_DOCS / "qlearning_politica.png", dpi=110)
if matplotlib.get_backend().lower() != "agg":
    plt.show()
plt.close()

# ============================================================================
# PASO 5: COMPARAR CONTRA ESTRATEGIAS SIMPLES (evaluación sin exploración)
# ============================================================================
def evaluar(elegir_accion, turnos=1000):
    """Simula turnos completos y devuelve (recompensa media, altas a críticos/turno)."""
    totales, errores_tot = [], []
    for _ in range(turnos):
        riesgo = rng.choice(N_RIESGO, p=P_RIESGO)
        saturacion = int(rng.integers(0, N_SAT))
        total, errores = 0.0, 0
        for _ in range(PASOS_POR_EPISODIO):
            accion = elegir_accion(riesgo, saturacion)
            total += recompensa(riesgo, saturacion, accion)
            errores += int(riesgo == 2 and accion == 0)
            riesgo, saturacion = siguiente_estado(riesgo, saturacion, accion)
        totales.append(total)
        errores_tot.append(errores)
    return np.mean(totales), np.mean(errores_tot)


estrategias = {
    "Q-Learning (política aprendida)": lambda r, s: int(politica[a_indice(r, s)]),
    "Siempre urgencia inmediata":      lambda r, s: 2,
    "Siempre dar de alta":             lambda r, s: 0,
    "Acción al azar":                  lambda r, s: int(rng.integers(0, N_ACC)),
}
print("\n" + "=" * 66)
print("COMPARACIÓN (1000 turnos de 20 pacientes, sin exploración)")
print("=" * 66)
print(f"{'Estrategia':<34}{'Recompensa/turno':>18}{'Altas a críticos':>16}")
for nombre, fn in estrategias.items():
    media, errores = evaluar(fn)
    print(f"{nombre:<34}{media:>18.1f}{errores:>16.2f}")

# ============================================================================
# RESUMEN
# ============================================================================
altas_a_criticos_politica = [
    ACCIONES[politica[a_indice(2, s)]] for s in range(N_SAT)
]
print("\n" + "=" * 66)
print("RESUMEN")
print("=" * 66)
print(f"Acción aprendida para riesgo alto: {altas_a_criticos_politica}")
print("Archivos generados:")
for nombre in ("qlearning_convergencia.png", "qlearning_politica.png", "q_table.csv"):
    print(f"  {'OK' if (RUTA_DOCS / nombre).exists() else 'FALTA'}  docs/{nombre}")
print(f"  {'OK' if (RUTA_MODELOS / 'q_table.npy').exists() else 'FALTA'}  models/q_table.npy")
