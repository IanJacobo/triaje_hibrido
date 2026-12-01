# ============================================================================
# UNIVERSIDAD TECNOLÓGICA DE LA COSTA
# Carrera: ITIID | Grupo: ITIID71
# Asignatura: Fundamentos de Inteligencia Artificial
# Unidad 3: Motor de Reglas (Encadenamiento hacia Adelante)
# Equipo: [Nombres de los integrantes]
# Fecha: 17 de noviembre de 2026
#
# OBJETIVO:
#   Implementar el motor de reglas con encadenamiento hacia adelante.
#   Carga las reglas del JSON, evalúa condiciones y deriva conclusiones.
#
# INSTRUCCIONES:
#   1. ANTES de ejecutar, asegúrate de haber corrido el lunes 16
#      (base_conocimiento.json) y tener el archivo en rules/.
#   2. Pega TODO este archivo en una celda de Google Colab.
#   3. Ejecuta la celda (Shift + Enter).
#   4. Al final verás un bloque "✅ RESUMEN DE SALIDA".
#   5. Toma captura. Súbela a Classroom.
#
# CONCEPTOS CLAVE:
#   1. ENCADENAMIENTO HACIA ADELANTE (Forward Chaining):
#        Parte de hechos conocidos → aplica reglas → deriva conclusiones
#        → repite hasta que no haya cambios.
#   2. EVAL SEGURO:
#        eval(condicion, {"__builtins__": {}}, hechos) permite evaluar
#        expresiones como "fiebre > 38.5" usando las variables del
#        diccionario `hechos`. Bloquea funciones peligrosas como __import__.
#   3. CICLO DE INFERENCIA:
#        Mientras haya cambios, seguir aplicando reglas.
# ============================================================================


# ============================================================================
# PASO 0: INSTALAR DEPENDENCIAS (solo si faltan)
# ============================================================================
import sys, subprocess
try:
    import json  # noqa: F401
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"])


# ============================================================================
# PASO 1: IMPORTAR LIBRERÍAS
# ============================================================================
import os
import json

print("✅ Librerías cargadas")


# ============================================================================
# PASO 2: DEFINIR LA CLASE RULEENGINE
# ============================================================================
class RuleEngine:
    """
    Motor de reglas con encadenamiento hacia adelante.
    """

    def __init__(self):
        # EXPLICACIÓN: __init__ es el constructor de la clase.
        # Se ejecuta automáticamente al crear un objeto RuleEngine().
        self.reglas       = []    # Lista de reglas cargadas del JSON
        self.hechos       = {}    # Diccionario de hechos conocidos
        self.conclusiones = []    # Lista de conclusiones derivadas

    def cargar_reglas(self, archivo_json):
        """Carga las reglas desde un archivo JSON."""
        with open(archivo_json, 'r', encoding='utf-8') as f:
            # EXPLICACIÓN:
            # - open(): abre el archivo
            # - 'r': modo lectura
            # - encoding='utf-8': soporta acentos y ñ
            # - with: cierra el archivo automáticamente al salir
            data = json.load(f)
            # EXPLICACIÓN: json.load() convierte el JSON en dict Python

        self.reglas = data['reglas']
        print(f"✅ {len(self.reglas)} reglas cargadas desde {archivo_json}")

    def evaluar_condicion(self, condicion, hechos):
        """
        Evalúa si una condición se cumple con los hechos dados.

        Ejemplo: condicion = "fiebre > 38 and tos_seca == 1"

        ⚠️ Usamos eval() con __builtins__ deshabilitado para evitar
        ejecución de código arbitrario. En un curso introductorio es
        aceptable; en producción usar librerías como `simpleeval`.
        """
        try:
            return bool(eval(condicion, {"__builtins__": {}}, hechos))
            # EXPLICACIÓN:
            # - eval() ejecuta una expresión Python
            # - {"__builtins__": {}} bloquea funciones peligrosas
            # - hechos es el diccionario con las variables
            # - bool() asegura que retorne True/False
        except Exception as e:
            print(f"⚠️ Error evaluando '{condicion}': {e}")
            return False

    def aplicar_reglas(self, hechos_entrada):
        """
        Aplica encadenamiento hacia adelante.

        Retorna: hechos finales con conclusiones derivadas.
        """
        print("\n" + "=" * 60)
        print("🔁 INICIANDO ENCADENAMIENTO HACIA ADELANTE")
        print("=" * 60)

        hechos = hechos_entrada.copy()
        # EXPLICACIÓN: .copy() crea una copia para no modificar el original

        self.hechos       = hechos
        self.conclusiones = []

        cambio    = True
        # EXPLICACIÓN: bandera para controlar el ciclo
        iteracion = 0

        while cambio:
            # EXPLICACIÓN: ciclo que se repite mientras haya cambios
            cambio = False
            iteracion += 1
            print(f"\n--- Iteración {iteracion} ---")

            for regla in self.reglas:
                if self.evaluar_condicion(regla['condicion'], hechos):
                    # Si la condición se cumple, aplicar conclusión
                    conclusion = regla['conclusion']
                    variable   = conclusion['variable']
                    valor      = conclusion['valor']

                    if variable not in hechos:
                        # Solo agregar si no existe (evita sobrescribir)
                        hechos[variable] = valor
                        self.conclusiones.append(
                            f"{regla['id']}: {variable} = {valor}"
                        )
                        print(f"  ✅ {regla['id']}: {variable} = {valor}")
                        cambio = True
                        # EXPLICACIÓN: hubo cambio, otra iteración

        print(f"\n📊 Total de conclusiones derivadas: {len(self.conclusiones)}")
        return hechos

    def validar_prediccion_ml(self, prediccion_ml, hechos):
        """Valida la predicción del ML con las reglas."""
        print("\n" + "=" * 60)
        print("🔍 VALIDANDO PREDICCIÓN ML CON REGLAS")
        print("=" * 60)

        # Agregar la predicción del ML como un hecho más
        hechos['prediccion_ml'] = prediccion_ml

        # Aplicar encadenamiento hacia adelante
        hechos_finales = self.aplicar_reglas(hechos)

        resultado = {
            'prediccion_ml':    prediccion_ml,
            'prediccion_final': hechos_finales.get('diagnostico_final', prediccion_ml),
            # EXPLICACIÓN: .get() retorna el valor si existe, sino el default
            'validacion':       hechos_finales.get('validacion', 'sin validar'),
            'reglas_aplicadas': self.conclusiones,
        }

        print(f"\n🎯 RESULTADO DE VALIDACIÓN:")
        print(f"   ML:    {prediccion_ml}")
        print(f"   Final: {resultado['prediccion_final']}")

        return resultado


# ============================================================================
# PASO 3: PRUEBA DEL MOTOR DE REGLAS
# ============================================================================
print("\n" + "=" * 60)
print("🧪 PRUEBA DEL MOTOR DE REGLAS")
print("=" * 60)

# Verificar que el JSON del lunes 16 exista
ruta_reglas = '../rules/base_conocimiento.json'
if not os.path.exists(ruta_reglas):
    ruta_reglas = 'rules/base_conocimiento.json'  # por si está en raíz

if not os.path.exists(ruta_reglas):
    raise FileNotFoundError(
        f"❌ No se encontró {ruta_reglas}.\n"
        "   Ejecuta primero la actividad del lunes 16 (base_conocimiento.json)."
    )

# Crear el motor y cargar reglas
motor = RuleEngine()
motor.cargar_reglas(ruta_reglas)

# Hechos de prueba
hechos_prueba = {
    'fiebre': 39.5,
    'tos_seca': 1,
    'edad': 65,
    'presion_sistolica': 145,
    'presion_diastolica': 92,
    'bmi': 28.0,
    'glucosa': 150,
}

print("\n" + "=" * 60)
print("📋 HECHOS DE ENTRADA")
print("=" * 60)
for k, v in hechos_prueba.items():
    print(f"  {k}: {v}")

# Aplicar reglas
hechos_finales = motor.aplicar_reglas(hechos_prueba)

# Validar una predicción ML de prueba
resultado = motor.validar_prediccion_ml("1", hechos_prueba)


# ============================================================================
# ✅ RESUMEN DE SALIDA (captura esto para Classroom)
# ============================================================================
print("\n" + "=" * 60)
print("✅ RESUMEN DE SALIDA")
print("=" * 60)

print(f"📄 Reglas cargadas: {len(motor.reglas)}")
print(f"📊 Conclusiones derivadas: {len(motor.conclusiones)}")
print(f"\n🔁 Reglas que se dispararon:")
for c in motor.conclusiones:
    print(f"  • {c}")

print(f"\n🎯 Diagnóstico final: {resultado['prediccion_final']}")

print("\n" + "=" * 60)
print("🎉 ACTIVIDAD COMPLETADA")
print("📸 Toma captura de este bloque y súbela a Classroom.")
print("=" * 60)