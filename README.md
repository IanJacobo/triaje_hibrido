# Sistema Inteligente Híbrido de Triaje Clínico

**Universidad Tecnológica de la Costa · ITIID · Grupo ITIID71**
**Asignatura:** Fundamentos de Inteligencia Artificial · Unidad 4 (Proyecto Integrador)
**Integrantes:** Marlon Ian Salazar Jacobo · Yahir Oswaldo Estrada Rodríguez 
**Docente:** Félix Alberto Díaz Moreno
**Fecha de entrega:** 2 de diciembre de 2026

> **Aviso:** prototipo académico. No es un dispositivo médico y no sustituye el juicio clínico. Los datos tabulares son sintéticos.

---

## 1. Descripción

Sistema de apoyo al triaje de pacientes con sospecha de neumonía que combina cuatro paradigmas de IA:

| Módulo | Paradigma | Técnicas |
|---|---|---|
| 1 | Razonamiento simbólico | 11 reglas IF-THEN en JSON con factor de confianza |
| 2 | Aprendizaje supervisado | KNN, SVM y MLP (Pipeline + GridSearchCV) y fusión con las reglas |
| 3 | No supervisado y por refuerzo | K-Means (método del codo), SOM (MiniSom) y MDP con Q-Learning |
| 4 | Aprendizaje profundo | CNN con Transfer Learning (MobileNetV2) sobre radiografías de tórax |

El sistema recibe siete variables clínicas (`fiebre`, `edad`, `presion_sistolica`, `presion_diastolica`, `bmi`, `glucosa`, `tos_seca`) y, opcionalmente, una radiografía. Emite una alerta **BAJA / MEDIA / ALTA**:

- **Fusión tabular:** `puntaje = 0.5 · P(ML) + 0.5 · confianza_reglas`
- **Fusión multimodal:** `puntaje_final = 0.6 · puntaje_tabular + 0.4 · P(CNN)`
- **Umbrales:** ≥ 0.75 ALTA, ≥ 0.40 MEDIA, menor a 0.40 BAJA.
- Si las fuentes difieren en más de 0.40, un caso BAJA sube a MEDIA para revisión médica.

## 2. Estructura del repositorio

```
triaje_hibrido/
├── main.py                          ← programa principal (menú)
├── requirements.txt
├── README.md
├── rules/
│   └── reglas_experto.json          ← base de conocimiento (11 reglas)
├── src/
│   ├── motor_reglas.py              ← motor de inferencia (sin eval)
│   ├── fusion_hibrida.py            ← fusión ML + reglas
│   └── reporte_multimodal.py        ← tabular + reglas + radiografía
├── notebooks/
│   ├── data_cleaning.py             ← genera y limpia el dataset
│   ├── 02_modelos_supervisados.py   ← KNN, SVM, MLP
│   ├── 03a_segmentacion_no_supervisada.py   ← K-Means y SOM
│   ├── 03b_qlearning_urgencias.py   ← MDP y Q-Learning
│   ├── 04_cnn_radiografias.py       ← CNN (MobileNetV2)
│   └── data_preprocessing.py, model_training.py, evaluacion_modelos.py
│                                      (unidad 3, solo referencia)
├── tests/
│   └── test_reglas.py               ← 13 pruebas unitarias
├── data/
│   ├── processed/                   ← dataset_clean.csv
│   └── raw/chest_xray/              ← radiografías (no se sube a Git)
├── models/                          ← modelos entrenados (*.pkl no se suben a Git)
└── docs/                            ← gráficas, métricas y reportes generados
```

## 3. Requisitos

- Python 3.10 o superior (probado con 3.14).
- Dependencias: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib`, `minisom`, `tensorflow`.
- Para la CNN se recomienda **Google Colab con GPU**. En algunos equipos Windows la directiva de control de aplicaciones bloquea la DLL de TensorFlow; si ocurre, usa Colab (ver sección 6).

## 4. Instalación

Desde la raíz del proyecto:

```bash
python -m pip install -r requirements.txt
```

> Se usa `python -m pip` porque en Git Bash de Windows el comando `pip` a veces no se reconoce.

### Dataset de radiografías (Módulo 4)

1. Descarga **Chest X-Ray Images (Pneumonia)** (Paul Mooney) desde Kaggle.
2. Descomprímelo para que quede así:

```
data/raw/chest_xray/train/NORMAL/
data/raw/chest_xray/train/PNEUMONIA/
data/raw/chest_xray/test/NORMAL/
data/raw/chest_xray/test/PNEUMONIA/
```

(El zip suele traer una carpeta `chest_xray` anidada y una carpeta `__MACOSX`; elimina esta última y sube un nivel si hace falta. La carpeta `val` no se usa.)

## 5. Ejecución (en orden, desde la raíz)

Los modelos `.pkl` no están en Git: se regeneran con los pasos 2 y 4.

```bash
# 1. Generar y limpiar el dataset (este script se ejecuta desde notebooks/)
cd notebooks && python data_cleaning.py && cd ..

# 2. Reglas expertas: pruebas y demo del motor
python tests/test_reglas.py
python src/motor_reglas.py

# 3. Módulo 2: entrenar KNN, SVM, MLP y guardar el mejor modelo
python notebooks/02_modelos_supervisados.py
python src/fusion_hibrida.py

# 4. Módulo 3: segmentación y Q-Learning
python notebooks/03a_segmentacion_no_supervisada.py
python notebooks/03b_qlearning_urgencias.py

# 5. Programa principal (menú interactivo)
python main.py
```

Los scripts abren ventanas de gráficas: ciérralas para que continúe la ejecución. Todas las salidas se guardan también en `docs/`.

**Menú de `main.py`:**

| Opción | Acción |
|---|---|
| 1 | Evalúa los 3 pacientes de la demo (sano, caso límite, caso crítico) |
| 2 | Captura un paciente nuevo variable por variable (con validación de rangos) |
| 3 | Reporte multimodal: datos + reglas + radiografía (requiere el modelo de la CNN) |
| 4 | Salir |

## 6. Módulo 4 (CNN) en Google Colab

En una notebook de Colab con **GPU** (Entorno de ejecución → Cambiar tipo de entorno → T4):

```python
!git clone https://github.com/IanJacobo/triaje_hibrido.git
%cd triaje_hibrido
!pip install -q minisom kagglehub

import kagglehub
ruta = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
!mkdir -p data/raw
!cp -r "{ruta}/chest_xray" data/raw/chest_xray
```

```python
!cd notebooks && python data_cleaning.py
!python notebooks/02_modelos_supervisados.py
!python notebooks/04_cnn_radiografias.py
!python src/reporte_multimodal.py
```

Para llevarte los resultados antes de cerrar la sesión (Colab borra los archivos):

```python
!zip -r resultados.zip docs models/cnn_neumonia.keras
from google.colab import files
files.download("resultados.zip")
```

## 7. Resultados principales

**Módulo 2: supervisado** (60 pacientes de prueba, clase positiva = riesgo, semilla 42)

| Modelo | VP | VN | FP | FN | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| KNN | 15 | 42 | 1 | 2 | 0.950 | 0.938 | 0.882 | 0.909 |
| SVM | 17 | 42 | 1 | 0 | 0.983 | 0.944 | 1.000 | 0.971 |
| MLP | 17 | 42 | 1 | 0 | 0.983 | 0.944 | 1.000 | 0.971 |

**Módulo 3:** K-Means con k = 4 (método del codo); SOM de 6×6 con error de cuantización 1.495 y error topográfico 0.273. El agente Q-Learning converge (recompensa por turno de −58.7 a 179.7) y aprende: riesgo bajo → `alta_casa`, riesgo medio → `observacion`, riesgo alto → `urgencia_inmediata`.

**Módulo 4: CNN** (484 radiografías de prueba, clase positiva = PNEUMONIA)

| Accuracy | Precision | Recall | F1 | VP | VN | FP | FN |
|---|---|---|---|---|---|---|---|
| 0.833 | 0.916 | 0.744 | 0.821 | 186 | 217 | 17 | 64 |

El Recall de 0.744 deja 64 Falsos Negativos; es la principal limitación del modelo y se discute en el informe.

## 8. Limitaciones y ética

- El dataset tabular es **sintético** y su etiqueta se definió con una regla (fiebre > 38.5 y tos seca): las métricas altas no demuestran capacidad clínica.
- Los datos tabulares simulan adultos y las radiografías son de un solo centro con población pediátrica: combinarlos es solo demostrativo.
- No hay variables demográficas (sexo, origen) para auditar sesgos; la edad interviene en algunas reglas.
- Un Falso Negativo es más grave que un Falso Positivo: ninguna fuente decide sola, y toda alerta debe validarla un profesional de la salud.
- No se usaron datos de personas reales identificables.

## 9. Uso de inteligencia artificial

Se usó Claude como copiloto técnico. Todo el código se ejecutó, se verificó y se comentó con palabras propias. La bitácora de prompts está en la sección 8 del informe técnico.

## 10. Avance

- [x] Sprint 1: reglas expertas + motor de inferencia + pruebas
- [x] Sprint 2: KNN, SVM, MLP + fusión híbrida + `main.py`
- [x] Sprint 3: K-Means, SOM y Q-Learning
- [x] Sprint 4: CNN + reporte multimodal + informe + bitácora de IA

## 11. Referencias

- Kermany, D. S., et al. (2018). *Identifying medical diagnoses and treatable diseases by image-based deep learning.* Cell, 172(5), 1122–1131.
- Sandler, M., et al. (2018). *MobileNetV2: Inverted residuals and linear bottlenecks.* IEEE/CVF CVPR.
- Watkins, C. J. C. H., & Dayan, P. (1992). *Q-learning.* Machine Learning, 8(3–4), 279–292.
- Kohonen, T. (1982). *Self-organized formation of topologically correct feature maps.* Biological Cybernetics, 43(1), 59–69.
- Pedregosa, F., et al. (2011). *Scikit-learn: Machine learning in Python.* JMLR, 12, 2825–2830.
