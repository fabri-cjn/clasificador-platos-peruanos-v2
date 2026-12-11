"""
PC3 · Clasificador de comida peruana (app de Streamlit).

Usa el modelo final elegido en la Fase V (PC3_v2_faseV.ipynb): una CNN entrenada desde cero.
Ejecutar desde la carpeta del proyecto:   streamlit run app_streamlit/app.py
"""
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

DIR_APP = Path(__file__).resolve().parent
DIR_MODELO = DIR_APP / "modelo"
DIR_EJEMPLOS = DIR_APP / "ejemplos"
UMBRAL_DUDA = 0.50          # por debajo de esta probabilidad, la app avisa que no está segura

st.set_page_config(page_title="Clasificador de comida peruana", page_icon="🍽️", layout="centered")


@st.cache_resource(show_spinner="Cargando el modelo...")
def cargar_modelo():
    import keras
    info = json.loads((DIR_MODELO / "modelo_final.json").read_text(encoding="utf-8"))
    prepro = json.loads((DIR_MODELO / "preprocesamiento.json").read_text(encoding="utf-8"))
    assert info["modelo_final"] == "CNN", "Esta app está preparada para el modelo final CNN"
    modelo = keras.models.load_model(DIR_MODELO / "modelo_cnn.keras")
    assert modelo.input_shape[1] == prepro["img_size"] and info["clases"] == prepro["clases"]
    return modelo, info, prepro


def preparar(img: Image.Image, size: int) -> np.ndarray:
    """Igual que en el entrenamiento: RGB y estirar a size×size con LANCZOS. Valores 0-255 (el modelo normaliza)."""
    img = ImageOps.exif_transpose(img)          # fotos de celular: respetar la orientación con que se tomaron
    arr = np.asarray(img.convert("RGB").resize((size, size), Image.LANCZOS), dtype=np.float32)
    return arr[None]                            # (1, size, size, 3)


modelo, info, prepro = cargar_modelo()
CLASES, SIZE = info["clases"], prepro["img_size"]

# ---------------------------------------------------------------- Barra lateral: el modelo
with st.sidebar:
    st.header("Sobre el modelo")
    st.markdown(f"**{info['descripcion']}**")
    st.markdown(
        f"- F1 macro en test: **{info['f1_macro_test']['CNN']:.3f}**\n"
        f"- Accuracy en test: **{info['accuracy_test']['CNN']:.3f}**\n"
        f"- Test: {info['n_test']} fotos que el modelo nunca vio\n"
        f"- Modelo tradicional (comparación): F1 macro {info['f1_macro_test']['Tradicional']:.3f}"
    )
    st.caption(
        "Se eligió por mayor F1 macro en test, como pide el enunciado. La ventaja sobre el modelo tradicional "
        "no es estadísticamente significativa con 187 fotos de test."
    )
    st.subheader("Platos que reconoce")
    st.markdown("\n".join(f"- {c}" for c in CLASES))
    st.caption(
        "Limitación: el modelo siempre responde con uno de estos 5 platos, aunque la foto sea de otra cosa. "
        "Si la probabilidad es baja, conviene desconfiar."
    )

# ---------------------------------------------------------------- Entrada de la foto
st.title("🍽️ Clasificador de comida peruana")
st.write("Sube una foto de un plato y el modelo dirá cuál de los 5 platos es, con la probabilidad de cada uno.")

origen = st.radio("¿De dónde sale la foto?", ["Subir una foto", "Tomar una foto", "Usar una foto de ejemplo"], horizontal=True)
img = None
if origen == "Subir una foto":
    archivo = st.file_uploader("Foto del plato (JPG, PNG o WEBP)", type=["jpg", "jpeg", "png", "webp"])
    if archivo is not None:
        img = Image.open(archivo)
elif origen == "Tomar una foto":
    foto = st.camera_input("Toma la foto del plato")
    if foto is not None:
        img = Image.open(foto)
else:
    ejemplos = sorted(p.name for p in DIR_EJEMPLOS.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    elegido = st.selectbox("Foto de ejemplo (no están en el dataset de entrenamiento)", ejemplos)
    if elegido:
        img = Image.open(DIR_EJEMPLOS / elegido)

# ---------------------------------------------------------------- Predicción
if img is None:
    st.info("Esperando una foto.")
    st.stop()

with st.spinner("Clasificando..."):
    prob = modelo.predict(preparar(img, SIZE), verbose=0)[0]
orden = np.argsort(-prob)
ganadora, p_max = CLASES[orden[0]], float(prob[orden[0]])

col_img, col_res = st.columns([1, 1.2])
with col_img:
    st.image(ImageOps.exif_transpose(img).convert("RGB"), width="stretch")
with col_res:
    st.subheader("Predicción")
    st.markdown(f"### {ganadora}")
    st.markdown(f"Probabilidad: **{p_max:.0%}**")
    if p_max < UMBRAL_DUDA:
        st.warning(
            f"El modelo no está seguro (menos de {UMBRAL_DUDA:.0%}). Puede que la foto sea difícil "
            f"o que no sea uno de los 5 platos. Segunda opción: {CLASES[orden[1]]} ({prob[orden[1]]:.0%})."
        )
    st.markdown("**Probabilidad de cada plato**")
    for i in orden:
        st.progress(float(prob[i]), text=f"{CLASES[i]}: {prob[i]:.1%}")

st.caption(
    f"La foto se redimensiona a {SIZE}×{SIZE} píxeles, igual que en el entrenamiento. "
    "Las probabilidades suman 100 %."
)
