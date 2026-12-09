# Proyecto Final: Introducción a Deep Learning

Implementación y evaluación de tres arquitecturas de redes neuronales profundas (MLP, CNN y RNN) sobre datasets de tres dominios distintos: agricultura, observación satelital y calidad del aire. Como implementación adicional se desarrolla un Transformer encoder. Todos los modelos se implementaron y entrenaron desde cero en PyTorch y se compararon contra una línea base sin deep learning.

**Estudiante:** Pablo Agreda, carné 17001969

## Contenido del repositorio

```
.
├── notebooks/
│   ├── 01_MLP.ipynb            Clasificación de variedades de frijol con un perceptrón multicapa
│   ├── 02_CNN.ipynb            Clasificación de uso de suelo en imágenes satelitales
│   ├── 03_RNN.ipynb            Pronóstico de PM2.5 con LSTM y GRU
│   └── 04_Transformer.ipynb    Pronóstico de PM2.5 con Transformer (puntos extra)
├── src/
│   └── utils.py                Funciones compartidas de entrenamiento, evaluación y gráficas
├── reports/
│   ├── figures/                Figuras generadas por los notebooks
│   └── resultados_*.json       Métricas finales de cada modelo
├── data/                       Datos descargados por los notebooks (no versionados)
├── models/                     Checkpoints de los modelos (no versionados)
└── requirements.txt
```

Cada notebook sigue la misma estructura: introducción, análisis exploratorio, preprocesamiento, línea base, definición del modelo, entrenamiento, evaluación, análisis de errores y conclusiones.

## Datasets

| Notebook | Dataset | Fuente | Tamaño | Tarea |
|---|---|---|---|---|
| 01_MLP | Dry Bean Dataset (Koklu y Ozkan, 2020) | [UCI ML Repository, id 602](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) | 13.611 granos, 16 variables | Clasificación en 7 clases |
| 02_CNN | EuroSAT RGB (Helber et al., 2019) | [torchvision / Sentinel-2](https://github.com/phelber/EuroSAT) | 27.000 imágenes de 64 x 64 | Clasificación en 10 clases |
| 03_RNN y 04_Transformer | Beijing PM2.5 Data (Liang et al., 2015) | [UCI ML Repository, id 381](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data) | 43.824 registros horarios | Pronóstico de series de tiempo |

**Dry Bean.** Granos de frijol seco de siete variedades registradas en Turquía, fotografiados con una cámara de alta resolución. Cada grano se describe con 12 medidas geométricas (área, perímetro, ejes, excentricidad, entre otras) y 4 factores de forma. Presenta un desbalance moderado (la clase mayoritaria es 6,8 veces la minoritaria) y alta colinealidad entre las variables de tamaño.

**EuroSAT.** Imágenes del satélite Sentinel-2 del programa Copernicus, tomadas en 34 países europeos. Cada imagen cubre 640 x 640 metros (10 metros por píxel). Las clases son cultivo anual, bosque, vegetación herbácea, autopista, zona industrial, pastizal, cultivo permanente, zona residencial, río y mar o lago.

**Beijing PM2.5.** Concentración horaria de partículas finas PM2.5 medida en la Embajada de Estados Unidos en Beijing entre 2010 y 2014, junto con variables meteorológicas (temperatura, punto de rocío, presión, dirección y velocidad del viento, horas de lluvia y nieve). El 4,7 % de las mediciones de PM2.5 falta, con rachas de hasta 155 horas.

Los tres datasets se descargan automáticamente al ejecutar los notebooks.

## Modelos

### 01. Multi-Layer Perceptron

- **Arquitectura:** 16 entradas, tres capas ocultas de 128, 64 y 32 neuronas (cada una con Batch Normalization, ReLU y Dropout de 0,2) y 7 salidas. 13.191 parámetros.
- **Entrenamiento:** CrossEntropyLoss, Adam (learning rate 0,001, weight decay 0,0001), ReduceLROnPlateau y early stopping.
- **Preprocesamiento:** eliminación de 68 duplicados, división estratificada 70 / 15 / 15 y estandarización ajustada solo con el conjunto de entrenamiento.
- **Línea base:** regresión logística multinomial.

### 02. Red convolucional

- **Arquitectura:** cuatro bloques convolucionales (dos convoluciones de 3 x 3 con Batch Normalization y ReLU, más max pooling por bloque) con 32, 64, 128 y 256 filtros, seguidos de Global Average Pooling, Dropout de 0,3 y una capa lineal. 1.175.786 parámetros, entrenada desde cero sin pesos pre-entrenados.
- **Entrenamiento:** CrossEntropyLoss con label smoothing de 0,05, AdamW, cosine annealing, 25 épocas en GPU (Apple MPS).
- **Data augmentation:** volteos horizontales y verticales y rotaciones de 90 grados, válidos porque las imágenes satelitales no tienen orientación fija.
- **Línea base:** regresión logística sobre histogramas de color (48 variables), para medir el aporte de la información espacial.

### 03. Redes recurrentes (LSTM y GRU)

- **Tarea:** pronosticar PM2.5 en cada una de las próximas 6 horas a partir de las 24 horas anteriores (15 variables por hora).
- **Arquitectura:** dos capas recurrentes apiladas de 64 unidades (LSTM o GRU), seguidas de una capa densa y 6 salidas. 58.566 parámetros la LSTM y 45.062 la GRU.
- **Preprocesamiento:** interpolación de faltantes solo para las entradas, one-hot de la dirección del viento, codificación cíclica de hora y mes, transformación logarítmica de PM2.5 y división cronológica (2010 a 2012 entrenamiento, 2013 validación, 2014 prueba). Solo se usan ventanas cuyos valores objetivo fueron medidos realmente.
- **Formulación residual:** la red predice el cambio respecto a la última hora observada. Esta decisión surgió de un primer experimento en el que el modelo, al predecir el nivel directamente, resultaba peor que la línea base a 1 hora.
- **Línea base:** persistencia (el valor futuro es igual al último observado).

### 04. Transformer (puntos extra)

- **Arquitectura:** proyección lineal a 64 dimensiones, positional encoding sinusoidal, tres bloques encoder pre-LayerNorm (atención multi-cabeza con 4 cabezas y red feedforward de 128 unidades con GELU) y una capa lineal de salida. 101.958 parámetros.
- **Implementación:** el positional encoding, el bloque encoder y el modelo completo son módulos propios. Para el cálculo de la atención se usa `nn.MultiheadAttention` de PyTorch. No se usan pesos pre-entrenados.
- **Entrenamiento:** AdamW con warmup lineal y decaimiento coseno, con los mismos datos, ventanas y formulación residual del notebook 03 para que la comparación sea directa.
- **Interpretabilidad:** se analizan los pesos de atención para identificar qué horas de la ventana usa el modelo.

## Resultados

### Clasificación

| Modelo | Dataset | Accuracy test | F1 macro test | Línea base (accuracy / F1 macro) |
|---|---|---|---|---|
| MLP | Dry Bean | 92,32 % | 93,67 % | 92,18 % / 93,49 % (regresión logística) |
| CNN | EuroSAT | 97,80 % | 97,75 % | 63,14 % / 61,75 % (logística sobre histogramas de color) |

### Pronóstico de PM2.5 (test 2014, error en µg/m³)

| Modelo | MAE | RMSE | R² | RMSE a 1 h | RMSE a 6 h | Parámetros |
|---|---|---|---|---|---|---|
| Persistencia (línea base) | 26,77 | 46,18 | 0,757 | 22,13 | 61,45 | - |
| LSTM | 25,55 | 43,48 | 0,784 | 22,09 | 56,02 | 58.566 |
| GRU | 25,63 | 43,31 | 0,786 | 22,34 | 55,95 | 45.062 |
| Transformer | 25,03 | 42,49 | 0,794 | 21,81 | 55,04 | 101.958 |

### Figuras principales

| MLP: matriz de confusión | CNN: matriz de confusión |
|---|---|
| ![MLP](reports/figures/mlp_matriz_confusion.png) | ![CNN](reports/figures/cnn_matriz_confusion.png) |

**CNN: predicciones incorrectas con mayor confianza**

![Errores CNN](reports/figures/cnn_errores.png)

**RNN: pronóstico a 1 y 6 horas en el conjunto de prueba**

![Predicciones RNN](reports/figures/rnn_predicciones.png)

| Error por horizonte de los cuatro modelos | Atención del Transformer |
|---|---|
| ![Comparación](reports/figures/transformer_comparacion.png) | ![Atención](reports/figures/transformer_atencion.png) |

## Instalación y ejecución

Requisitos: Python 3.11. El proyecto se desarrolló con PyTorch 2.15, torchvision 0.29 y scikit-learn 1.9.

```bash
git clone https://github.com/pagreda888/deep-learning-final-proj-2026.git
cd deep-learning-final-proj-2026
python -m venv .venv
source .venv/bin/activate          # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Los notebooks se ejecutan desde la carpeta `notebooks/`, en orden. **El notebook 04 requiere ejecutar antes el 03**, porque reutiliza las ventanas de datos que este guarda en `data/processed/`.

Cada notebook descarga su dataset en `data/raw/` la primera vez. Los modelos pequeños (MLP, RNN y Transformer) se entrenan en CPU, que en estos casos resulta más rápida que la GPU y da resultados reproducibles. La CNN usa la GPU disponible (CUDA o Apple MPS) o, si no hay, la CPU. Todos los notebooks fijan la semilla 42.

Tiempos aproximados en un MacBook Pro M4 Pro: MLP 30 segundos, CNN 4 minutos, RNN 1 minuto y Transformer 1 minuto.

**Google Colab:** clonar el repositorio en una celda (`!git clone ...` y `%cd deep-learning-final-proj-2026/notebooks`), instalar dependencias con `!pip install torchinfo ucimlrepo` y ejecutar el notebook.

## Conclusiones y aprendizajes

1. **La línea base define si un modelo es bueno.** En Dry Bean, el MLP supera a la regresión logística por solo 0,15 puntos, lo que indica que las clases son casi separables de forma lineal con esas variables. En PM2.5, la primera versión de la LSTM parecía razonable, pero era peor que la persistencia a 1 hora. Sin una referencia simple, ninguno de estos hallazgos habría sido visible.

2. **La arquitectura debe corresponder a la estructura de los datos.** La CNN supera a la línea base de color por 35 puntos porque las convoluciones capturan texturas y formas, que es donde está la información para distinguir el uso de suelo. En cambio, para datos tabulares de pocas variables, una red profunda aporta poco sobre un modelo lineal.

3. **La formulación del problema importa tanto como el modelo.** Predecir el cambio de PM2.5 en lugar de su nivel y reducir el learning rate tuvo más impacto que cambiar entre LSTM, GRU y Transformer, cuyas diferencias finales son pequeñas (menos de 2 % de RMSE).

4. **El límite suele estar en los datos.** En los tres problemas, los errores restantes se explican por información que el modelo no tiene: variables de color y textura en los granos, bandas multiespectrales y escenas mixtas en las imágenes, y pronósticos de viento en la contaminación.

5. **El análisis de errores orienta las mejoras.** Las matrices de confusión, los ejemplos mal clasificados, los residuales por nivel de contaminación y los pesos de atención permitieron identificar dónde falla cada modelo y por qué, más allá de una métrica global.

6. **Prácticas que facilitaron el trabajo:** semillas fijas, división correcta de los datos (estratificada en clasificación y cronológica en series de tiempo), estandarización ajustada solo con entrenamiento, early stopping con checkpoints y funciones compartidas en `src/utils.py` para entrenar y evaluar de la misma forma en todos los notebooks.
