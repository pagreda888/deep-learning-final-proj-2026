# Proyecto Final: Introducción a Deep Learning

Implementación y evaluación de tres arquitecturas de redes neuronales profundas (MLP, CNN y RNN) sobre datasets de dominios distintos, más un modelo Transformer como implementación adicional. Todo el desarrollo se realizó en PyTorch.

**Estudiante:** Pablo Agreda, carné 17001969

## Contenido del repositorio

```
.
├── notebooks/
│   ├── 01_MLP.ipynb            Clasificación tabular con perceptrón multicapa
│   ├── 02_CNN.ipynb            Clasificación de imágenes satelitales
│   ├── 03_RNN.ipynb            Pronóstico de series de tiempo con LSTM y GRU
│   └── 04_Transformer.ipynb    Pronóstico con Transformer (puntos extra)
├── src/
│   └── utils.py                Funciones compartidas de entrenamiento y visualización
├── data/                       Datos descargados por los notebooks (no versionados)
├── models/                     Checkpoints de los modelos (no versionados)
├── reports/figures/            Figuras principales
└── requirements.txt
```

## Datasets

| Notebook | Dataset | Fuente | Descripción |
|---|---|---|---|
| 01_MLP | | | |
| 02_CNN | | | |
| 03_RNN | | | |

## Modelos

### 01. Multi-Layer Perceptron

### 02. Red convolucional

### 03. Red recurrente

### 04. Transformer

## Resultados

| Modelo | Dataset | Métrica | Test | Baseline |
|---|---|---|---|---|
| | | | | |

## Instalación y ejecución

Requisitos: Python 3.11.

```bash
git clone https://github.com/<usuario>/<repositorio>.git
cd <repositorio>
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Cada notebook descarga su dataset en `data/raw/` la primera vez que se ejecuta. Los notebooks detectan automáticamente el dispositivo disponible (CUDA, Apple MPS o CPU).

## Conclusiones y aprendizajes
