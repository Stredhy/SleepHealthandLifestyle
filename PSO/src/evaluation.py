import json
import os
from typing import Dict, List
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def computeExperimentMetrics(
    experimentName: str,
    yTrue: np.ndarray,
    yPred: np.ndarray,
    cvF1Macro: float,
    nSelected: int,
    nTotal: int,
    executionTimeSec: float,
    selectedFeatureNames: List[str],
) -> Dict:
    acc = float(accuracy_score(yTrue, yPred))
    precMacro = float(precision_score(yTrue, yPred, average="macro", zero_division=0))
    recMacro = float(recall_score(yTrue, yPred, average="macro", zero_division=0))
    f1Weighted = float(f1_score(yTrue, yPred, average="weighted", zero_division=0))
    f1Macro = float(f1_score(yTrue, yPred, average="macro", zero_division=0))
    cm = confusion_matrix(yTrue, yPred)
    reportStr = classification_report(
        yTrue, yPred, target_names=["Insomnia", "Sleep Apnea"], digits=4
    )
    reductionPct = float((1.0 - (nSelected / nTotal)) * 100.0)

    return {
        "experimentName": experimentName,
        "cvF1MacroTrain": round(cvF1Macro, 4),
        "testAccuracy": round(acc, 4),
        "testPrecisionMacro": round(precMacro, 4),
        "testRecallMacro": round(recMacro, 4),
        "testF1Weighted": round(f1Weighted, 4),
        "testF1Macro": round(f1Macro, 4),
        "selectedFeaturesCount": int(nSelected),
        "totalFeaturesCount": int(nTotal),
        "featureReductionPct": round(reductionPct, 2),
        "executionTimeSec": round(executionTimeSec, 4),
        "confusionMatrix": cm.tolist(),
        "classificationReport": reportStr,
        "selectedFeatureNames": selectedFeatureNames,
    }


def printAndSaveMetrics(
    optMetrics: Dict,
    outputDir: str = "results/metrics",
    algorithmName: str = "ACO",
) -> None:
    filePrefix = algorithmName.lower()
    os.makedirs(outputDir, exist_ok=True)

    print("\n" + "=" * 65)
    print(f"RESULTADOS: {optMetrics['experimentName']}")
    print("=" * 65)
    print(f"F1-macro Validación Cruzada (Train): {optMetrics['cvF1MacroTrain']:.4f}")
    print(f"Test Accuracy:                       {optMetrics['testAccuracy']:.4f}")
    print(f"Test Precision (macro):              {optMetrics['testPrecisionMacro']:.4f}")
    print(f"Test Recall (macro):                 {optMetrics['testRecallMacro']:.4f}")
    print(f"Test F1-score (weighted):            {optMetrics['testF1Weighted']:.4f}")
    print(f"Test F1-macro:                       {optMetrics['testF1Macro']:.4f}")
    print(
        f"Características seleccionadas:       {optMetrics['selectedFeaturesCount']}/{optMetrics['totalFeaturesCount']} "
        f"(Reducción: {optMetrics['featureReductionPct']:.2f}%)"
    )
    print(f"Tiempo de ejecución:                 {optMetrics['executionTimeSec']:.4f} s")
    print(f"\nMatriz de Confusión (Test):\n{np.array(optMetrics['confusionMatrix'])}")
    print(f"\nClassification Report (Test):\n{optMetrics['classificationReport']}")
    print(f"\nCaracterísticas seleccionadas por {algorithmName}:")
    for feat in optMetrics["selectedFeatureNames"]:
        print(f"  - {feat.replace('num__', '').replace('cat__', '')}")

    with open(os.path.join(outputDir, f"{filePrefix}_results.json"), "w", encoding="utf-8") as f:
        json.dump(optMetrics, f, indent=4)

    summaryRow = {
        k: v
        for k, v in optMetrics.items()
        if k not in ["confusionMatrix", "classificationReport", "selectedFeatureNames"]
    }
    pd.DataFrame([summaryRow]).to_csv(
        os.path.join(outputDir, f"{filePrefix}_summary.csv"), index=False
    )