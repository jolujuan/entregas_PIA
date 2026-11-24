"""
IES SIMARRO:
Redes Neuronales - Práctica 03: API REST Celsius → Fahrenheit
Paradigma 1: Modelo en backend Flask

Requisitos:
    pip install flask tensorflow        (entorno limpio)
    conda create -n ud06_api python=3.10 && conda activate ud06_api
    pip install flask tensorflow        (recomendado)

Ejecución:
    python RedesNeuronales_03_api_celsius.py

Pruebas:
    curl http://localhost:5000/
    curl http://localhost:5000/health
    curl -X POST http://localhost:5000/predict \
         -H "Content-Type: application/json" \
         -d '{"celsius": 100}'
    curl -X POST http://localhost:5000/batch \
         -H "Content-Type: application/json" \
         -d '{"valores": [0, 25, 100]}'
"""

# =============================================================================
# COMPROBACIONES PREVIAS (antes de cargar librerías pesadas)
# =============================================================================
import sys
import os

# ── 1. Comprobar que existe el modelo ANTES de importar TensorFlow ──────────
RUTA_MODELO = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'modelo_celsius_fahrenheit')

if not os.path.exists(RUTA_MODELO):
    print()
    print("=" * 60)
    print("  ERROR: Modelo no encontrado")
    print("=" * 60)
    print(f"  Ruta buscada: {RUTA_MODELO}")
    print()
    print("  SOLUCIÓN:")
    print("  1. Abre el notebook:")
    print("     RedesNeuronales_03_Practica_Completa.ipynb")
    print("  2. Ejecuta todas las celdas (Kernel → Restart & Run All)")
    print("  3. Vuelve a ejecutar este script")
    print("=" * 60)
    sys.exit(1)

# ── 2. Comprobar versión de NumPy antes de importar TensorFlow ──────────────
try:
    import numpy as np
    numpy_major = int(np.__version__.split('.')[0])
    if numpy_major >= 2:
        # Detectar si el TensorFlow instalado es compatible con NumPy 2.x
        # TF >= 2.16 soporta NumPy 2.x; versiones anteriores no.
        try:
            import importlib.metadata
            tf_version = importlib.metadata.version("tensorflow")
            tf_major, tf_minor = [int(x) for x in tf_version.split('.')[:2]]
            if tf_major < 2 or (tf_major == 2 and tf_minor < 16):
                print()
                print("=" * 60)
                print("  ERROR: Incompatibilidad NumPy 2.x / TensorFlow")
                print("=" * 60)
                print(f"  NumPy instalado   : {np.__version__}  (2.x)")
                print(f"  TensorFlow versión: {tf_version}  (requiere NumPy <2)")
                print()
                print("  SOLUCIÓN A (entorno dedicado, recomendado):")
                print("    conda create -n RedesNeuronales_api python=3.10 -y")
                print("    conda activate RedesNeuronales_api")
                print("    pip install flask tensorflow")
                print("    python RedesNeuronales_03_api_celsius.py")
                print()
                print("  SOLUCIÓN B (rápida, modifica entorno base):")
                print('    pip install "numpy<2"')
                print("    python RedesNeuronales_03_api_celsius.py")
                print("=" * 60)
                sys.exit(1)
        except Exception:
            pass  # Si no podemos leer la versión de TF, intentamos igualmente
except ImportError:
    print("ERROR: NumPy no está instalado. Ejecuta: pip install numpy")
    sys.exit(1)

# =============================================================================
# IMPORTS PRINCIPALES (solo si pasaron las comprobaciones)
# =============================================================================
try:
    import tensorflow as tf
except Exception as e:
    print()
    print("=" * 60)
    print("  ERROR al importar TensorFlow")
    print("=" * 60)
    print(f"  Detalle: {e}")
    print()
    print("  Causas frecuentes:")
    print("  · NumPy 2.x incompatible con TensorFlow antiguo")
    print("  · TensorFlow no instalado")
    print()
    print("  SOLUCIÓN recomendada (entorno limpio):")
    print("    conda create -n RedesNeuronales_api python=3.10 -y")
    print("    conda activate RedesNeuronales_api")
    print("    pip install flask tensorflow")
    print("=" * 60)
    sys.exit(1)

from flask import Flask, request, jsonify
import time

app = Flask(__name__)
modelo = None


# =============================================================================
# CARGA DEL MODELO
# =============================================================================
def cargar_modelo():
    global modelo
    print(f"📦 Cargando modelo desde {RUTA_MODELO} ...")
    modelo = tf.saved_model.load(RUTA_MODELO)
    print("✅ Modelo cargado correctamente")
    print(f"   TensorFlow : {tf.__version__}")
    print(f"   NumPy      : {np.__version__}")
    print(f"   Python     : {sys.version.split()[0]}")


# =============================================================================
# ENDPOINTS
# =============================================================================
@app.route('/')
def home():
    return jsonify({
        "servicio": "API Celsius → Fahrenheit",
        "version": "1.0",
        "modelo": "TensorFlow SavedModel",
        "endpoints": {
            "GET  /":        "Documentación",
            "GET  /health":  "Estado del servidor",
            "POST /predict": {"entrada": {"celsius": "float"},
                              "salida":  {"fahrenheit": "float"}},
            "POST /batch":   {"entrada": {"valores": ["float"]},
                              "salida":  {"resultados": []}},
        }
    })


@app.route('/health')
def health():
    return jsonify({
        "status": "ok",
        "modelo_cargado": modelo is not None,
        "tensorflow": tf.__version__,
        "numpy": np.__version__,
    })


@app.route('/predict', methods=['POST'])
def predecir():
    if not request.json or 'celsius' not in request.json:
        return jsonify({"error": "Falta el campo 'celsius'"}), 400
    try:
        celsius = float(request.json['celsius'])
    except (ValueError, TypeError):
        return jsonify({"error": "'celsius' debe ser un número"}), 400

    inicio = time.time()
    entrada = tf.constant([[celsius]], dtype=tf.float32)
    fahrenheit = float(modelo(entrada).numpy()[0][0])
    ms = (time.time() - inicio) * 1000

    return jsonify({
        "celsius":        celsius,
        "fahrenheit":     round(fahrenheit, 2),
        "formula_exacta": round(celsius * 1.8 + 32, 2),
        "error_grados":   round(abs(fahrenheit - (celsius * 1.8 + 32)), 4),
        "tiempo_ms":      round(ms, 2),
    })


@app.route('/batch', methods=['POST'])
def batch():
    if not request.json or 'valores' not in request.json:
        return jsonify({"error": "Falta la lista 'valores'"}), 400
    valores = request.json['valores']
    if not isinstance(valores, list) or len(valores) == 0:
        return jsonify({"error": "'valores' debe ser una lista no vacía"}), 400

    try:
        entrada = tf.constant([[float(v)] for v in valores], dtype=tf.float32)
        preds = modelo(entrada).numpy()
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({
        "total": len(valores),
        "resultados": [
            {"celsius": float(valores[i]), "fahrenheit": round(float(preds[i][0]), 2)}
            for i in range(len(valores))
        ]
    })


# =============================================================================
# ARRANQUE
# =============================================================================
if __name__ == '__main__':
    cargar_modelo()
    print()
    print("=" * 55)
    print("  🚀 Servidor Flask iniciado")
    print("  📍 http://localhost:5000")
    print("  📖 Documentación: http://localhost:5000")
    print("=" * 55)
    print()
    app.run(debug=True, host='0.0.0.0', port=5000)
