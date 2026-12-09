# 🧬 Selección de Características con Algoritmos Bioinspirados: ACO vs. PSO

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-success)
![Domain](https://img.shields.io/badge/Domain-Metaheuristics%20%26%20Machine%20Learning-purple)

## 📋 Descripción General

Este proyecto implementa, ejecuta y compara el desempeño de dos algoritmos metaheurísticos bioinspirados —**Optimización por Colonia de Hormigas (ACO)** y **Optimización por Enjambre de Partículas (PSO)**— aplicados al problema de **Selección de Características (*Feature Selection*)** en aprendizaje automático supervisado.

El objetivo principal es reducir la dimensionalidad del conjunto de datos clínico **`Sleep_health_and_lifestyle_dataset.csv`**, identificando los subconjuntos de variables más relevantes para la clasificación de trastornos del sueño (como Insomnio y Apnea del Sueño), maximizando la precisión predictiva del modelo mientras se penaliza el uso excesivo de atributos.

---

## 🎯 Objetivos del Proyecto

* **Reducción de dimensionalidad:** Eliminar características redundantes o irrelevantes para disminuir el costo computacional y prevenir el sobreajuste (*overfitting*).
* **Comparativa metaheurística:** Evaluar las diferencias de convergencia, estabilidad y capacidad de exploración/explotación entre un enfoque discreto basado en feromonas (**ACO**) y uno basado en movimiento de partículas (**PSO**).
* **Trazabilidad experimental:** Registrar automáticamente métricas cuantitativas, registros de ejecución y visualizaciones evolutivas para cada algoritmo.

---

## 🏗️ Arquitectura y Estructura del Repositorio

El proyecto está organizado de forma modular, separando la lógica de cada metaheurística de sus componentes de preprocesamiento, evaluación y visualización:

```text
Proyecto/
├── ACO/                                     # Módulo de Optimización por Colonia de Hormigas
│   ├── main.py                              # Punto de entrada y orquestador de ejecución para ACO
│   └── src/
│       ├── aco.py                           # Implementación del agente hormiga, feromonas y reglas de transición
│       ├── dataProcessing.py                # Carga, limpieza, imputación, codificación y escalado de datos
│       ├── evaluation.py                    # Cálculo de métricas de clasificación y validación
│       ├── fitness.py                       # Función objetivo que pondera rendimiento vs. número de variables
│       ├── model.py                         # Instanciación y configuración del clasificador base
│       └── visualization.py                 # Generación automática de gráficas de evolución e importancia
│
├── PSO/                                     # Módulo de Optimización por Enjambre de Partículas
│   ├── main.py                              # Punto de entrada y orquestador de ejecución para PSO
│   └── src/
│       ├── pso.py                           # Implementación de partículas, actualización de velocidad/posición y gBest/pBest
│       ├── dataProcessing.py                # Pipeline de preprocesamiento consistente con ACO
│       ├── evaluation.py                    # Cálculo de métricas de clasificación y validación
│       ├── fitness.py                       # Función objetivo compartida para comparación equitativa
│       ├── model.py                         # Instanciación y configuración del clasificador base
│       └── visualization.py                 # Generación automática de gráficas de evolución e importancia
│
├── Resultados/                              # Directorio de salidas experimentales generadas
│   ├── ACO/
│   │   ├── graficas/                        # Gráficas de convergencia y relevancia de características
│   │   ├── metricas/                        # aco_results.json y aco_summary.csv
│   │   └── log_consola.txt                  # Registro completo de la corrida en terminal
│   └── PSO/
│       ├── graficas/                        # Gráficas de convergencia y relevancia de características
│       ├── metricas/                        # pso_results.json y pso_summary.csv
│       └── log_consola.txt                  # Registro completo de la corrida en terminal
│
└── Sleep_health_and_lifestyle_dataset.csv    # Dataset clínico base utilizado en los experimentos# SleepHealthandLifestyle