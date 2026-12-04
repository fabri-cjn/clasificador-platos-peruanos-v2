import pandas as pd
import altair as alt
import streamlit as st
from PIL import Image, UnidentifiedImageError

import clasificador as clf

# ---------------- Datos del proyecto (edítalos aquí) ----------------
INTEGRANTES = ["César Fabrizio Salas Molina", "Chavez Ccorahua Fabricio Joaquin", "Romero Cuenca Mary Carmen"]
CURSO = "Universidad Nacional Agraria La Molina (UNALM)"
UMBRAL_DUDA = 0.40          # por debajo de esta confianza la app avisa que el modelo no está seguro
                            # (la CNN v2 se entrenó con label smoothing: sus probabilidades son más moderadas)
COLOR_PRED, COLOR_RESTO = "#008a17", "#c9ccd1"

st.set_page_config(page_title="Clasificador de comida peruana", page_icon="🍽️", layout="wide")

# color de los porcentajes del gráfico: legible tanto en tema claro como oscuro
try:
    COLOR_TEXTO = "#fafafa" if st.context.theme.type == "dark" else "#31333f"
except Exception:                       # versiones viejas de Streamlit: un gris que se lee en ambos temas
    COLOR_TEXTO = "#8a8f98"


@st.cache_resource(show_spinner="Cargando el modelo…")
def modelo_cargado():
    return clf.cargar_modelo()


try:
    modelo, info, prep = modelo_cargado()
except Exception as e:                                   # falta la carpeta modelo_final/ o versiones incompatibles
    st.error("No se pudo cargar el modelo. Revisa que la carpeta `modelo_final/` esté junto a `app.py` "
             "y que las versiones de las librerías coincidan con las de `modelo_final.json`.")
    st.exception(e)
    st.stop()

CLASES = info["clases"]
NOMBRE = info["modelo_final"]
DATOS = info["datos"]                 # cantidad de fotos y fuentes, guardados por el notebook (PC3_v2.ipynb)
LADO = int(prep["img_size"])
F1 = info["f1_macro_test"][NOMBRE]
ACC = info["accuracy_test"][NOMBRE]

# ---------------- Barra lateral ----------------
with st.sidebar:
    st.header("Modelo en uso")
    st.write(f"**{'Red neuronal convolucional (CNN)' if NOMBRE == 'CNN' else 'Modelo tradicional de ML'}**")
    st.metric("F1 macro (test)", f"{F1:.3f}")
    st.metric("Accuracy (test)", f"{ACC:.3f}")
    st.caption(f"Medido en {DATOS['test']} fotos que el modelo nunca vio durante el entrenamiento.")
    st.divider()
    st.write("**Platos que reconoce**")
    for c in CLASES:
        st.write(f"• {c}")

# ---------------- Contenido ----------------
st.title("🍽️ Clasificador de platos peruanos")
st.write("Sube una foto y el modelo dirá cuál de estos 5 platos cree que es, con la probabilidad de cada uno.")

tab_clasif, tab_proy = st.tabs(["Clasificar fotos", "Sobre el proyecto"])

with tab_clasif:
    archivos = st.file_uploader("Elige una o varias fotos (JPG, PNG o WEBP)", type=["jpg", "jpeg", "png", "webp"],
                                accept_multiple_files=True)
    if not archivos:
        st.info("Aún no hay fotos. Súbelas arriba para ver las predicciones.")
    for arch in archivos or []:
        st.divider()
        try:
            img = Image.open(arch)
            img.load()
            arr = clf.preparar(img, prep)
            p = clf.predecir(modelo, info, arr)
        except (UnidentifiedImageError, OSError, ValueError) as e:
            st.error(f"No se pudo leer **{arch.name}** como imagen ({e}).")
            continue
        k = int(p.argmax())
        izq, der = st.columns([1, 1.5], gap="large")
        with izq:
            st.image(img, caption=arch.name)
            st.subheader(CLASES[k])
            st.write(f"Confianza: **{p[k]:.0%}**")
            if p[k] < UMBRAL_DUDA:
                st.warning("El modelo no está seguro de esta foto: las probabilidades están muy repartidas.")
        with der:
            df = pd.DataFrame({"Plato": CLASES, "Probabilidad": p, "Predicho": [i == k for i in range(len(CLASES))]})
            base = alt.Chart(df).encode(
                y=alt.Y("Plato:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
                x=alt.X("Probabilidad:Q", scale=alt.Scale(domain=[0, 1.12]), title="Probabilidad",
                        axis=alt.Axis(format="%", values=[0, .25, .5, .75, 1])))
            barras = base.mark_bar(size=20, cornerRadiusEnd=3).encode(
                color=alt.condition("datum.Predicho", alt.value(COLOR_PRED), alt.value(COLOR_RESTO)),
                tooltip=["Plato", alt.Tooltip("Probabilidad:Q", format=".1%")])
            texto = base.mark_text(align="left", dx=4, color=COLOR_TEXTO).encode(text=alt.Text("Probabilidad:Q", format=".0%"))
            st.altair_chart((barras + texto).properties(width="container", height=210), theme=None)
            with st.expander("Ver tabla y lo que realmente 've' el modelo"):
                st.dataframe(df[["Plato", "Probabilidad"]].style.format({"Probabilidad": "{:.1%}"}), hide_index=True)
                st.image(arr, caption=f"Foto reducida a {arr.shape[1]}×{arr.shape[0]} px (así entra al modelo)", width=160)
    if archivos:
        st.caption("El modelo solo conoce estos 5 platos: si subes otra comida, igual responderá con uno de ellos. "
                   "Además, sus porcentajes pueden ser más altos de lo que merece (sobreconfianza).")

with tab_proy:
    st.header("Qué hace este proyecto")
    st.write(
        "Clasificamos fotos de **5 platos peruanos** (anticucho, arroz chaufa de pollo, causa rellena, cebiche de pescado "
        "y lomo saltado con arroz) y comparamos dos enfoques: **aprendizaje automático tradicional** (características "
        "diseñadas a mano + un clasificador) frente a una **red neuronal convolucional entrenada desde cero**. "
        "La métrica principal es el **F1 macro**, que da el mismo peso a las 5 clases.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Fotos del dataset", DATOS["imagenes"])
    c2.metric("Entrenamiento / validación / prueba", f"{DATOS['train']} / {DATOS['val']} / {DATOS['test']}")
    c3.metric("Clases", len(CLASES))
    st.subheader("Cómo se hizo")
    st.markdown(
        f"""
1. **Datos:** fotos de {DATOS['fuentes']}, revisadas a mano, sin duplicados ni casi duplicados, con la fuente y la
   licencia de cada imagen registradas.
2. **Preparación:** partición fija y estratificada en entrenamiento, validación y prueba (70 / 10 / 20 %). La CNN trabaja
   con fotos de {LADO}×{LADO} px y el modelo tradicional con fotos de 128×128 px.
3. **Modelo tradicional:** se extraen colores, bordes (HOG), texturas (LBP y GLCM) y puntos de interés (SIFT) y se
   prueban varios algoritmos con validación cruzada.
4. **CNN desde cero:** cuatro bloques convolucionales con aumento de datos, normalización por lotes, *dropout*, pesos
   por clase y *label smoothing*.
5. **Evaluación final:** ambos modelos se evaluaron **una sola vez** sobre las mismas {DATOS['test']} fotos de prueba, con
   intervalos de confianza y la prueba de McNemar para comparar los dos modelos.
        """)
    st.subheader("Resultado en las fotos de prueba")
    tabla = pd.DataFrame({"F1 macro": info["f1_macro_test"], "Accuracy": info["accuracy_test"]}).round(3)
    tabla.index.name = "Modelo"
    st.dataframe(tabla)
    st.write(f"Se eligió el modelo **{NOMBRE}** por tener el mayor F1 macro"
             + (f" (la diferencia es estadísticamente significativa: prueba de McNemar, p = {info['p_valor_mcnemar']:.1g})."
                if info.get("diferencia_significativa")
                else " (la diferencia con el otro modelo **no** fue estadísticamente apreciable: es un empate técnico)."))
    st.subheader("Limitaciones")
    st.markdown(
        """
- Solo distingue 5 platos; ante cualquier otra imagen igual elegirá uno.
- El conjunto de prueba es pequeño, así que las métricas tienen un margen de error de unos ±5 puntos.
- Su confusión más frecuente es entre **anticucho y lomo saltado** (los dos son carne oscura y dorada), y el arroz
  chaufa a veces se confunde con el lomo saltado.
- Las fotos verticales se estiran a un cuadrado y salen deformadas; recortarlas al plato ayuda.
- Las probabilidades son orientativas: el modelo puede equivocarse con bastante confianza.
        """)
    st.subheader("Equipo")
    st.write(f"{CURSO}  \n" + "  \n".join(INTEGRANTES))
