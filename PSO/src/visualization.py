import os
from typing import Dict, List
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def generateAllPlots(
    history: Dict[str, List[float]],
    selectedFeatureNames: List[str],
    featureImportances: np.ndarray,
    outputDir: str = "results/figures",
    algorithmName: str = "ACO",
) -> None:
    os.makedirs(outputDir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    iterations = history["iteration"]

    # 1. Evolución del mejor fitness por iteración
    plt.figure(figsize=(8, 5))
    plt.plot(iterations, history["bestFitness"], marker="o", color="#1f77b4", linewidth=2)
    plt.title(f"Evolución del Mejor Fitness por Iteración ({algorithmName})")
    plt.xlabel("Iteración")
    plt.ylabel("Mejor Fitness")
    plt.xticks(iterations)
    plt.tight_layout()
    plt.savefig(os.path.join(outputDir, "1_best_fitness_evolution.png"), dpi=300)
    plt.close()

    # 2. Evolución del promedio de fitness por iteración
    plt.figure(figsize=(8, 5))
    plt.plot(iterations, history["avgFitness"], marker="s", color="#ff7f0e", linewidth=2, label="Promedio Población")
    plt.plot(iterations, history["bestFitness"], linestyle="--", color="#1f77b4", alpha=0.7, label="Mejor Global")
    plt.title(f"Fitness Promedio vs Mejor Fitness por Iteración ({algorithmName})")
    plt.xlabel("Iteración")
    plt.ylabel("Fitness")
    plt.xticks(iterations)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outputDir, "2_avg_fitness_evolution.png"), dpi=300)
    plt.close()

    # 3. Cantidad de características seleccionadas por iteración
    plt.figure(figsize=(8, 5))
    plt.plot(iterations, history["bestNumFeatures"], marker="^", color="#2ca02c", linewidth=2, label="Mejor Solución")
    plt.plot(iterations, history["avgNumFeatures"], marker="o", linestyle=":", color="#9467bd", label="Promedio Población")
    plt.title(f"Características Seleccionadas por Iteración ({algorithmName})")
    plt.xlabel("Iteración")
    plt.ylabel("Número de Características")
    plt.xticks(iterations)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outputDir, "3_selected_features_evolution.png"), dpi=300)
    plt.close()

    # 4. Importancia de las características seleccionadas (Random Forest)
    sortedIdx = np.argsort(featureImportances)
    cleanNames = [selectedFeatureNames[i].replace("num__", "").replace("cat__", "") for i in sortedIdx]
    sortedImp = featureImportances[sortedIdx]

    plt.figure(figsize=(9, 5))
    plt.barh(cleanNames, sortedImp, color="#17becf")
    plt.title(f"Importancia de las Características Seleccionadas por {algorithmName} (Random Forest)")
    plt.xlabel("Importancia (Gini Importance)")
    plt.tight_layout()
    plt.savefig(os.path.join(outputDir, "4_selected_feature_importance.png"), dpi=300)
    plt.close()