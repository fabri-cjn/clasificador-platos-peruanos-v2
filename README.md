# App de Streamlit · Clasificador de comida peruana

Clasifica una foto en uno de los 5 platos con el modelo final del proyecto: una CNN entrenada desde cero, elegida en
`PC3_v2_faseV.ipynb` por tener el mayor F1 macro en test (0.803). La app muestra la clase predicha y la probabilidad de
cada plato, y avisa cuando la probabilidad más alta es menor que 50 %.

## Contenido

- `app.py`: la app.
- `modelo/`: copia de `salidas_v2/fase5/modelo_final/`, con el modelo (`modelo_cnn.keras`), su preprocesamiento (192 px) y sus métricas.
- `ejemplos/`: las fotos de `imagenes_prueba/`, que no están en el dataset.
- `requirements.txt`: las versiones que necesita la app.

## Ejecutar en local

Desde la carpeta del proyecto, con el entorno `.venv`:

```
.venv\Scripts\python.exe -m streamlit run app_streamlit/app.py
```

Se abre en http://localhost:8501.

## Publicar en Streamlit Community Cloud

1. Sube la carpeta `app_streamlit/` a un repositorio de GitHub. Pesa unos 4 MB, así que el modelo cabe sin Git LFS.
2. En https://share.streamlit.io elige *Create app*, el repositorio y `app_streamlit/app.py` como archivo principal.
3. En *Advanced settings*, elige Python 3.11 o 3.12. Las dependencias se instalan desde `app_streamlit/requirements.txt`.

Si se vuelve a ejecutar la Fase V y cambia el modelo final, hay que copiar de nuevo `salidas_v2/fase5/modelo_final/` a `app_streamlit/modelo/`.
