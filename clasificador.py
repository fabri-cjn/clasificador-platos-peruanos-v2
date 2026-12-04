"""Carga el modelo final y clasifica una foto, SIN reentrenar nada.

Todo lo que necesita sale de la carpeta `modelo_final/` (creada en la Fase V):
  - modelo_final.json         -> qué modelo ganó (CNN o Tradicional), clases y métricas
  - preprocesamiento.json     -> tamaño de imagen y forma de redimensionar (igual que en la Fase I)
  - modelo_cnn.keras          -> si ganó la CNN
  - modelo_tradicional.joblib + representaciones.py -> si ganó el modelo tradicional
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

RAIZ = Path(__file__).resolve().parent
MODELO_DIR = RAIZ / "modelo_final"


def cargar_modelo(model_dir=MODELO_DIR):
    """Devuelve (modelo, info, prep). Importa TensorFlow o scikit-learn solo si hace falta."""
    model_dir = Path(model_dir)
    info = json.loads((model_dir / "modelo_final.json").read_text(encoding="utf-8"))
    prep = json.loads((model_dir / "preprocesamiento.json").read_text(encoding="utf-8"))
    if info["modelo_final"] == "CNN":
        import keras
        modelo = keras.models.load_model(model_dir / "modelo_cnn.keras", compile=False)
    else:
        sys.path.insert(0, str(model_dir))          # para poder importar representaciones.py al deserializar
        import joblib
        modelo = joblib.load(model_dir / "modelo_tradicional.joblib")
    return modelo, info, prep


def preparar(img: Image.Image, prep: dict) -> np.ndarray:
    """Mismo preprocesamiento que en la Fase I: RGB y estirar a un cuadrado size x size con LANCZOS.
    Devuelve uint8 (size, size, 3). Además se corrige la orientación EXIF (fotos de celular)."""
    size = int(prep["img_size"])
    img = ImageOps.exif_transpose(img).convert("RGB")
    return np.asarray(img.resize((size, size), Image.LANCZOS), dtype=np.uint8)


def predecir(modelo, info: dict, arr: np.ndarray) -> np.ndarray:
    """Probabilidades de las clases (suman 1), en el orden de info['clases']."""
    x = arr[None]
    if info["modelo_final"] == "CNN":
        p = np.asarray(modelo(x.astype("float32"), training=False))[0]
    else:
        p = modelo.predict_proba(x)[0]
    p = np.asarray(p, dtype=float)
    assert p.shape == (len(info["clases"]),) and abs(p.sum() - 1) < 1e-3, "salida de modelo inesperada"
    return p
