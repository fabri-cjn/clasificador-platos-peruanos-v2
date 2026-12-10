# Clasificador de platos peruanos (v2)

App de Streamlit del Proyecto PC3: sube una foto y la app muestra cuál de estos 5 platos peruanos es y la probabilidad de cada uno.

- Anticucho
- Arroz chaufa de pollo
- Causa rellena
- Cebiche de pescado
- Lomo saltado con arroz

**App en línea:** https://clasificador-platos-peruanos-v2-k33ymjojay4lqsgffu9jom.streamlit.app/

## Modelo
Es una red neuronal convolucional (CNN) entrenada desde cero, con entrada de 192×192 px.

- **Resultados en test (232 fotos):** F1 macro de **0.795** y accuracy de **0.797**.
- **Frente al mejor modelo tradicional** (Random Forest con características RGB, HOG, LBP, GLCM y SIFT-BoVW), que obtuvo F1 macro de 0.584, la diferencia es significativa (McNemar, p < 0.001).
- **Datos:** 1157 fotos de Roboflow Universe, Wikimedia Commons y Openverse (licencias CC).

La app **no reentrena nada**: carga el modelo guardado en `modelo_final/`, que generó el notebook `PC3_v2.ipynb`.

## Estructura
```
app.py                  interfaz
clasificador.py         carga del modelo y preprocesamiento (igual que en el entrenamiento)
requirements.txt        librerías (mismas versiones que al entrenar)
.streamlit/config.toml  tema
modelo_final/           modelo_cnn.keras + preprocesamiento.json + modelo_final.json
```

## Ejecutar en local
```
pip install -r requirements.txt
streamlit run app.py
```

## Versión anterior
La versión 1 (CNN a 128 px, entrenada con 926 fotos) está en el repositorio original `clasificacion-platos-peruanos`.
