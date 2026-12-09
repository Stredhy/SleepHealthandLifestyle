import time
from pathlib import Path
import numpy as np
from src.aco import BinaryAntColonyOptimization
from src.dataProcessing import (
    loadAndCleanDataset,
    prepareStratifiedFolds,
    splitTrainTest,
    transformFinalTrainTest,
)
from src.evaluation import computeExperimentMetrics, printAndSaveMetrics
from src.fitness import FitnessEvaluator, computeHeuristicInformation
from src.model import buildBaseClassifier
from src.visualization import generateAllPlots

# --- Rutas (relativas a la carpeta Proyecto/, funcionan desde cualquier directorio) ---
PROJECT_DIR = Path(__file__).resolve().parent.parent      # .../Proyecto
DATA_PATH = PROJECT_DIR / "Sleep_health_and_lifestyle_dataset.csv"
RESULTS_DIR = PROJECT_DIR / "Resultados" / "ACO"           # .../Proyecto/Resultados/ACO
METRICS_DIR = RESULTS_DIR / "metricas"
FIGURES_DIR = RESULTS_DIR / "graficas"


def main() -> None:
    config = {
        "dataPath": DATA_PATH,
        "testSize": 0.20,
        "cvSplits": 5,
        "nAnts": 20,
        "maxIter": 30,
        "alpha": 1.0,
        "beta": 1.5,
        "rho": 0.15,
        "qDeposit": 0.5,
        "lambdaPenalty": 0.05,
        "tauMin": 0.05,
        "tauMax": 0.95,
        "patience": 10,
        "randomSeed": 42,
    }

    # 1. Carga y limpieza inicial
    X, y, missingSummary = loadAndCleanDataset(config["dataPath"])
    print(f"Registros válidos etiquetados: {len(X)} | Valores faltantes originales: {missingSummary['Sleep Disorder']}")

    # 2. División estratificada Train (80%) / Test independiente (20%)
    XTrain, XTest, yTrain, yTest = splitTrainTest(
        X, y, testSize=config["testSize"], randomSeed=config["randomSeed"]
    )

    # 3. Preparación de folds de validación cruzada sin data leakage
    foldsData, featureNames = prepareStratifiedFolds(
        XTrain, yTrain, nSplits=config["cvSplits"], randomSeed=config["randomSeed"]
    )
    nTotalFeatures = len(featureNames)
    print(f"Total de características tras preprocesamiento: {nTotalFeatures}")

    XTrainFinal, XTestFinal = transformFinalTrainTest(XTrain, XTest, featureNames)

    evaluator = FitnessEvaluator(
        foldsData=foldsData,
        lambdaPenalty=config["lambdaPenalty"],
        randomSeed=config["randomSeed"],
    )

    # =========================================================================
    # OPTIMIZACIÓN Y EVALUACIÓN CON ACO
    # =========================================================================
    startAco = time.time()
    heuristicEta, _ = computeHeuristicInformation(
        foldsData=foldsData, randomSeed=config["randomSeed"]
    )

    acoOptimizer = BinaryAntColonyOptimization(
        nFeatures=nTotalFeatures,
        heuristic=heuristicEta,
        evaluator=evaluator,
        nAnts=config["nAnts"],
        maxIter=config["maxIter"],
        alpha=config["alpha"],
        beta=config["beta"],
        rho=config["rho"],
        qDeposit=config["qDeposit"],
        tauMin=config["tauMin"],
        tauMax=config["tauMax"],
        patience=config["patience"],
        randomSeed=config["randomSeed"],
    )

    bestMask, bestFitness, bestCvF1, history = acoOptimizer.run()
    selectedIndices = np.where(bestMask == 1)[0]
    selectedNames = [featureNames[i] for i in selectedIndices]

    optModel = buildBaseClassifier(randomSeed=config["randomSeed"])
    optModel.fit(XTrainFinal[:, selectedIndices], yTrain.values)
    yPredOpt = optModel.predict(XTestFinal[:, selectedIndices])
    optExecTime = time.time() - startAco

    optMetrics = computeExperimentMetrics(
        experimentName="Modelo Optimizado con ACO",
        yTrue=yTest.values,
        yPred=yPredOpt,
        cvF1Macro=bestCvF1,
        nSelected=len(selectedIndices),
        nTotal=nTotalFeatures,
        executionTimeSec=optExecTime,
        selectedFeatureNames=selectedNames,
    )

    printAndSaveMetrics(optMetrics, outputDir=METRICS_DIR, algorithmName="ACO")
    generateAllPlots(
        history=history,
        selectedFeatureNames=selectedNames,
        featureImportances=optModel.feature_importances_,
        outputDir=FIGURES_DIR,
        algorithmName="ACO",
    )


if __name__ == "__main__":
    main()