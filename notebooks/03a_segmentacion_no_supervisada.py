# ============================================================================
# UNIVERSIDAD TECNOLÓGICA DE LA COSTA
# Carrera: ITIID | Grupo: ITIID71
# Asignatura: Fundamentos de Inteligencia Artificial
# Proyecto Integrador | Sprint 3 | Módulo 3A: Aprendizaje No Supervisado
# Equipo: [Nombres de los integrantes]
#
# OBJETIVO:
#   Descubrir subgrupos naturales de pacientes SIN usar la etiqueta 'target'
#   con dos técnicas: K-Means (k elegido con el método del codo) y un Mapa
#   Autoorganizado (SOM). La etiqueta se usa DESPUÉS, solo para interpretar.
#
# EJECUCIÓN (desde la raíz del proyecto):
#   python notebooks/03a_segmentacion_no_supervisada.py
#
# CONCEPTOS CLAVE:
#   1. K-MEANS     : agrupa en k clústeres minimizando la distancia de cada
#                    paciente al centro (centroide) de su grupo.
#   2. INERCIA     : suma de distancias^2 a los centroides. Siempre baja al
#                    subir k; el "codo" es donde deja de bajar rápido.
#   3. SILUETA     : mide qué tan separados están los grupos (-1 a 1).
#   4. SOM         : red de neuronas en una rejilla 2D. Pacientes parecidos
#                    caen en neuronas vecinas, así se ve la "topología".
#   5. U-MATRIX    : en el SOM, zonas claras = frontera entre grupos.
# ============================================================================

import warnings
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from minisom import MiniSom
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
if not matplotlib.get_backend().lower().startswith(("tk", "qt", "macosx", "wx")):
    matplotlib.use("Agg")

RAIZ = Path(__file__).resolve().parent.parent
RUTA_DATASET = RAIZ / "data" / "processed" / "dataset_clean.csv"
RUTA_DOCS = RAIZ / "docs"
RUTA_MODELOS = RAIZ / "models"
RUTA_DOCS.mkdir(exist_ok=True)
RUTA_MODELOS.mkdir(exist_ok=True)
SEMILLA = 42


def mostrar(nombre_archivo):
    """Guarda la figura actual y la muestra si hay pantalla."""
    plt.tight_layout()
    plt.savefig(RUTA_DOCS / nombre_archivo, dpi=110)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close()


# ============================================================================
# PASO 1: CARGAR DATOS Y OCULTAR LA ETIQUETA
# ============================================================================
df = pd.read_csv(RUTA_DATASET)
etiqueta = df["target"].copy()            # se guarda aparte, NO se usa para agrupar
X = df.drop(columns="target")             # solo las 7 variables clínicas

# K-Means y SOM usan distancias: sin escalar, la glucosa (70-200) pesaría
# mucho más que tos_seca (0-1). StandardScaler deja todas con media 0, desv 1.
scaler = StandardScaler()
X_esc = scaler.fit_transform(X)
print(f"Pacientes: {X.shape[0]} | Variables: {list(X.columns)}")
print("Etiqueta 'target' oculta para el agrupamiento.")

# ============================================================================
# PASO 2: MÉTODO DEL CODO PARA ELEGIR k
# ============================================================================
ks = list(range(1, 11))
inercias = []
siluetas = {}
for k in ks:
    modelo = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA).fit(X_esc)
    inercias.append(modelo.inertia_)
    if k >= 2:
        siluetas[k] = silhouette_score(X_esc, modelo.labels_)

# Detección automática del codo: el punto más alejado de la recta que une el
# primer y el último punto de la curva de inercia (ambos ejes normalizados).
x_norm = (np.array(ks) - ks[0]) / (ks[-1] - ks[0])
y_norm = (np.array(inercias) - inercias[-1]) / (inercias[0] - inercias[-1])
distancias = np.abs(x_norm + y_norm - 1) / np.sqrt(2)   # distancia a la recta y = 1 - x
k_codo = ks[int(np.argmax(distancias))]
k_silueta = max(siluetas, key=siluetas.get)

print("\n" + "=" * 62)
print("MÉTODO DEL CODO")
print("=" * 62)
print(f"{'k':>3} {'Inercia':>12} {'Silueta':>10}")
for k, inercia in zip(ks, inercias):
    s = f"{siluetas[k]:.3f}" if k in siluetas else "-"
    marca = "  <- codo" if k == k_codo else ""
    print(f"{k:>3} {inercia:>12.1f} {s:>10}{marca}")
print(f"\nk por método del codo: {k_codo} | k con mejor silueta: {k_silueta}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
ax1.plot(ks, inercias, "o-")
ax1.axvline(k_codo, color="red", linestyle="--", label=f"codo: k={k_codo}")
ax1.set_title("Método del codo")
ax1.set_xlabel("Número de clústeres k")
ax1.set_ylabel("Inercia")
ax1.legend()
ax2.plot(list(siluetas.keys()), list(siluetas.values()), "o-", color="green")
ax2.set_title("Coeficiente de silueta")
ax2.set_xlabel("Número de clústeres k")
ax2.set_ylabel("Silueta")
mostrar("kmeans_codo.png")

# ============================================================================
# PASO 3: K-MEANS FINAL Y PERFIL DE CADA CLÚSTER
# ============================================================================
K = k_codo
kmeans = KMeans(n_clusters=K, n_init=10, random_state=SEMILLA).fit(X_esc)
df["cluster"] = kmeans.labels_

# Perfil: promedio de cada variable por clúster (en unidades originales)
perfil = df.groupby("cluster")[list(X.columns)].mean().round(2)
perfil["pacientes"] = df.groupby("cluster").size()
# La etiqueta se usa solo ahora, para INTERPRETAR (no para agrupar)
perfil["%_riesgo_real"] = (df.groupby("cluster")["target"].mean() * 100).round(1)

print("\n" + "=" * 62)
print(f"PERFIL DE LOS {K} CLÚSTERS (K-Means)")
print("=" * 62)
print(perfil.to_string())
perfil.to_csv(RUTA_DOCS / "perfiles_clusters.csv")

# Visualización: PCA reduce 7 dimensiones a 2 para poder graficar
pca = PCA(n_components=2, random_state=SEMILLA)
X_2d = pca.fit_transform(X_esc)
centros_2d = pca.transform(kmeans.cluster_centers_)
plt.figure(figsize=(7.5, 5.5))
dispersion = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=kmeans.labels_, cmap="tab10", s=22)
plt.scatter(centros_2d[:, 0], centros_2d[:, 1], c="black", marker="X", s=180, label="Centroides")
plt.title(f"K-Means (k={K}) proyectado con PCA "
          f"({pca.explained_variance_ratio_.sum():.0%} de varianza)")
plt.xlabel("Componente principal 1")
plt.ylabel("Componente principal 2")
plt.legend(*dispersion.legend_elements(), title="Clúster", loc="upper right")
mostrar("kmeans_clusters_pca.png")

# ============================================================================
# PASO 4: MAPA AUTOORGANIZADO (SOM)
# ============================================================================
FILAS, COLUMNAS = 6, 6   # 36 neuronas para 300 pacientes (~8 pacientes por neurona)
som = MiniSom(
    FILAS, COLUMNAS, X_esc.shape[1],
    sigma=1.5,                 # radio de vecindad inicial (cuántas neuronas vecinas se mueven)
    learning_rate=0.5,         # qué tanto se mueve la neurona ganadora al inicio
    neighborhood_function="gaussian",
    random_seed=SEMILLA,
)
som.pca_weights_init(X_esc)    # inicialización con PCA: resultado más estable
som.train_random(X_esc, 5000)  # 5000 iteraciones tomando pacientes al azar

error_cuantizacion = som.quantization_error(X_esc)
error_topografico = som.topographic_error(X_esc)
print("\n" + "=" * 62)
print(f"SOM {FILAS}x{COLUMNAS}")
print("=" * 62)
print(f"Error de cuantización: {error_cuantizacion:.3f}  (distancia media paciente-neurona)")
print(f"Error topográfico    : {error_topografico:.3f}  (0 = la topología se conserva)")

# Neurona ganadora (BMU) de cada paciente
bmu = np.array([som.winner(x) for x in X_esc])
df["som_fila"], df["som_col"] = bmu[:, 0], bmu[:, 1]

# Mapas por neurona: cuántos pacientes y qué % tiene riesgo real
conteo = np.zeros((FILAS, COLUMNAS))
riesgo = np.full((FILAS, COLUMNAS), np.nan)
for i in range(FILAS):
    for j in range(COLUMNAS):
        mascara = (df["som_fila"] == i) & (df["som_col"] == j)
        conteo[i, j] = mascara.sum()
        if mascara.sum() > 0:
            riesgo[i, j] = df.loc[mascara, "target"].mean()

fig, ejes = plt.subplots(1, 3, figsize=(17, 5))
# (a) U-Matrix
u = ejes[0].pcolor(som.distance_map().T, cmap="bone_r")
ejes[0].set_title("U-Matrix (oscuro = frontera entre grupos)")
plt.colorbar(u, ax=ejes[0])
# (b) Mapa de frecuencia
f = ejes[1].pcolor(conteo.T, cmap="Blues")
ejes[1].set_title("Pacientes por neurona")
plt.colorbar(f, ax=ejes[1])
# (c) Mapa de riesgo real (interpretación posterior)
r = ejes[2].pcolor(np.nan_to_num(riesgo, nan=0).T, cmap="Reds", vmin=0, vmax=1)
ejes[2].set_title("% de pacientes con riesgo real por neurona")
plt.colorbar(r, ax=ejes[2])
for eje in ejes:
    eje.set_xlabel("Fila de la rejilla")
    eje.set_ylabel("Columna de la rejilla")
mostrar("som_mapas.png")

# Agrupar las neuronas del SOM en k grupos para comparar con K-Means
kmeans_som = KMeans(n_clusters=K, n_init=10, random_state=SEMILLA).fit(
    som.get_weights().reshape(-1, X_esc.shape[1]))
neurona_a_grupo = kmeans_som.labels_.reshape(FILAS, COLUMNAS)
df["som_grupo"] = [neurona_a_grupo[i, j] for i, j in bmu]
perfil_som = df.groupby("som_grupo")[list(X.columns)].mean().round(2)
perfil_som["pacientes"] = df.groupby("som_grupo").size()
perfil_som["%_riesgo_real"] = (df.groupby("som_grupo")["target"].mean() * 100).round(1)
print(f"\nPerfil de los {K} grupos del SOM:")
print(perfil_som.to_string())
perfil_som.to_csv(RUTA_DOCS / "perfiles_som.csv")

# ============================================================================
# PASO 5: GUARDAR RESULTADOS Y RESUMEN
# ============================================================================
joblib.dump({"scaler": scaler, "kmeans": kmeans, "columnas": list(X.columns)},
            RUTA_MODELOS / "kmeans.pkl")
df.to_csv(RUTA_DOCS / "pacientes_con_clusters.csv", index=False)

print("\n" + "=" * 62)
print("RESUMEN")
print("=" * 62)
print(f"k elegido (codo): {K} | silueta con k={K}: {siluetas.get(K, float('nan')):.3f}")
print("La silueta es baja si los grupos no están bien separados: el dataset")
print("es sintético y sus variables son aleatorias independientes, por lo que")
print("no existen subgrupos naturales marcados. Es una limitación a reportar.")
print("\nArchivos generados:")
for nombre in ("kmeans_codo.png", "kmeans_clusters_pca.png", "som_mapas.png",
               "perfiles_clusters.csv", "perfiles_som.csv", "pacientes_con_clusters.csv"):
    print(f"  {'OK' if (RUTA_DOCS / nombre).exists() else 'FALTA'}  docs/{nombre}")
print(f"  {'OK' if (RUTA_MODELOS / 'kmeans.pkl').exists() else 'FALTA'}  models/kmeans.pkl")
