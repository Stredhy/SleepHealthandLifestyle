import time
from pathlib import Path
import numpy as np
from src.dataProcessing import (
    loadAndCleanDataset,
    prepareStratifiedFolds,
    splitTrainTest,
    transformFinalTrainTest,
)
from src.evaluation import computeExperimentMetrics, printAndSaveMetrics
from src.fitness import FitnessEvaluator, computeHeuristicInformation
from src.model import buildBaseClassifier
from src.pso import BinaryParticleSwarmOptimization
from src.visualization import generateAllPlots


# =============================================================================
# CONFIGURACIÓN DEL EXPERIMENTO (modifica aquí los parámetros)
# =============================================================================

# --- Rutas (relativas a la carpeta Proyecto/, funcionan desde cualquier directorio) ---
PROJECT_DIR = Path(__file__).resolve().parent.parent      # .../Proyecto
DATA_PATH = PROJECT_DIR / "Sleep_health_and_lifestyle_dataset.csv"
RESULTS_DIR = PROJECT_DIR / "Resultados" / "PSO"           # .../Proyecto/Resultados/PSO

# --- Datos y validación ---
TEST_SIZE = 0.20          # Proporción del conjunto de prueba independiente
CV_SPLITS = 5             # Número de folds de validación cruzada
RANDOM_SEED = 42          # Semilla para reproducibilidad

# --- Función objetivo ---
LAMBDA_PENALTY = 0.05     # Penalización por nº de características: F1 - lambda * (k / n)

# --- Enjambre ---
N_PARTICLES = 20          # Número de partículas (equivalente a nAnts en ACO)
MAX_ITER = 30             # Número máximo de iteraciones
PATIENCE = 10             # Iteraciones sin mejora del gBest antes de detenerse

# --- Movimiento de las partículas ---
W_MAX = 0.9               # Inercia inicial (más exploración)
W_MIN = 0.4               # Inercia final (más explotación); usa W_MIN = W_MAX para inercia fija
C1 = 2.0                  # Coeficiente cognitivo (atracción al mejor personal, pBest)
C2 = 2.0                  # Coeficiente social (atracción al mejor global, gBest)
V_MAX = 4.0               # Límite de velocidad [-V_MAX, V_MAX]

# --- Binarización e inicialización ---
TRANSFER_FUNCTION = "sigmoid"  # "sigmoid" (S-shaped) o "vshape" (V-shaped, |tanh(v)|)
INIT_PROB = 0.5                # Probabilidad promedio de seleccionar una característica al inicio
USE_HEURISTIC_INIT = True      # True: la inicialización favorece variables con mayor información mutua

# --- Salidas ---
ALGORITHM_NAME = "PSO"
METRICS_DIR = RESULTS_DIR / "metricas"
FIGURES_DIR = RESULTS_DIR / "graficas"

# =============================================================================


def main() -> None:
    # 1. Carga y limpieza inicial
    X, y, missingSummary = loadAndCleanDataset(DATA_PATH)
    print(
        f"Registros válidos etiquetados: {len(X)} | "
        f"Valores faltantes originales: {missingSummary['Sleep Disorder']}"
    )

    # 2. División estratificada Train / Test independiente
    XTrain, XTest, yTrain, yTest = splitTrainTest(
        X, y, testSize=TEST_SIZE, randomSeed=RANDOM_SEED
    )

    # 3. Preparación de folds de validación cruzada sin data leakage
    foldsData, featureNames = prepareStratifiedFolds(
        XTrain, yTrain, nSplits=CV_SPLITS, randomSeed=RANDOM_SEED
    )
    nTotalFeatures = len(featureNames)
    print(f"Total de características tras preprocesamiento: {nTotalFeatures}")

    XTrainFinal, XTestFinal = transformFinalTrainTest(XTrain, XTest, featureNames)

    evaluator = FitnessEvaluator(
        foldsData=foldsData,
        lambdaPenalty=LAMBDA_PENALTY,
        randomSeed=RANDOM_SEED,
    )

    # =========================================================================
    # OPTIMIZACIÓN Y EVALUACIÓN CON PSO
    # =========================================================================
    startPso = time.time()
    heuristicEta, _ = computeHeuristicInformation(
        foldsData=foldsData, randomSeed=RANDOM_SEED
    )

    psoOptimizer = BinaryParticleSwarmOptimization(
        nFeatures=nTotalFeatures,
        evaluator=evaluator,
        heuristic=heuristicEta,
        nParticles=N_PARTICLES,
        maxIter=MAX_ITER,
        wMax=W_MAX,
        wMin=W_MIN,
        c1=C1,
        c2=C2,
        vMax=V_MAX,
        transferFunction=TRANSFER_FUNCTION,
        initProb=INIT_PROB,
        useHeuristicInit=USE_HEURISTIC_INIT,
        patience=PATIENCE,
        randomSeed=RANDOM_SEED,
    )

    bestMask, bestFitness, bestCvF1, history = psoOptimizer.run()
    selectedIndices = np.where(bestMask == 1)[0]
    selectedNames = [featureNames[i] for i in selectedIndices]

    optModel = buildBaseClassifier(randomSeed=RANDOM_SEED)
    optModel.fit(XTrainFinal[:, selectedIndices], yTrain.values)
    yPredOpt = optModel.predict(XTestFinal[:, selectedIndices])
    optExecTime = time.time() - startPso

    optMetrics = computeExperimentMetrics(
        experimentName=f"Modelo Optimizado con {ALGORITHM_NAME}",
        yTrue=yTest.values,
        yPred=yPredOpt,
        cvF1Macro=bestCvF1,
        nSelected=len(selectedIndices),
        nTotal=nTotalFeatures,
        executionTimeSec=optExecTime,
        selectedFeatureNames=selectedNames,
    )

    printAndSaveMetrics(optMetrics, outputDir=METRICS_DIR, algorithmName=ALGORITHM_NAME)
    generateAllPlots(
        history=history,
        selectedFeatureNames=selectedNames,
        featureImportances=optModel.feature_importances_,
        outputDir=FIGURES_DIR,
        algorithmName=ALGORITHM_NAME,
    )


if __name__ == "__main__":
    main()
