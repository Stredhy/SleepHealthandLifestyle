from typing import Dict, List, Tuple
import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score
from src.model import buildBaseClassifier


def computeHeuristicInformation(
    foldsData: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    randomSeed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calcula la información heurística (eta) utilizando Información Mutua promedio
    exclusivamente sobre los subconjuntos de entrenamiento de cada fold.
    """
    miPerFold = []
    for XTr, yTr, _, _ in foldsData:
        mi = mutual_info_classif(XTr, yTr, random_state=randomSeed)
        miPerFold.append(mi)

    meanMi = np.mean(miPerFold, axis=0)
    miMin, miMax = float(np.min(meanMi)), float(np.max(meanMi))

    # Escalamiento suave a [0.1, 1.0] para no anular completamente características con MI=0
    if miMax > miMin:
        eta = 0.1 + 0.9 * (meanMi - miMin) / (miMax - miMin)
    else:
        eta = np.ones_like(meanMi, dtype=float)

    return eta, meanMi


class FitnessEvaluator:
    """
    Evalúa subconjuntos binarios de características mediante validación cruzada
    estratificada y calcula la función objetivo multiobjetivo penalizada.
    """

    def __init__(
        self,
        foldsData: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        lambdaPenalty: float = 0.05,
        randomSeed: int = 42,
    ):
        if not (0.0 <= lambdaPenalty <= 1.0):
            raise ValueError("lambdaPenalty debe estar en el rango [0.0, 1.0].")
        self.foldsData = foldsData
        self.lambdaPenalty = lambdaPenalty
        self.randomSeed = randomSeed
        self.cache: Dict[Tuple[int, ...], Tuple[float, float]] = {}

    def evaluateSubsetCV(self, binaryMask: np.ndarray) -> float:
        """
        Calcula el F1-macro promedio en validación cruzada estratificada
        para las características indicadas por binaryMask.
        """
        selectedIdx = np.where(binaryMask == 1)[0]
        if len(selectedIdx) == 0:
            return 0.0

        f1Scores = []
        for XTr, yTr, XVal, yVal in self.foldsData:
            clf = buildBaseClassifier(randomSeed=self.randomSeed)
            clf.fit(XTr[:, selectedIdx], yTr)
            yPred = clf.predict(XVal[:, selectedIdx])
            score = f1_score(yVal, yPred, average="macro", zero_division=0)
            f1Scores.append(score)

        return float(np.mean(f1Scores))

    def evaluateFitness(self, binaryMask: np.ndarray) -> Tuple[float, float]:
        """
        Calcula Fitness = F1_macro - lambda * (nSelected / nTotal).
        Utiliza caché para evitar reevaluar máscaras idénticas.
        """
        maskKey = tuple(int(bit) for bit in binaryMask)
        if maskKey in self.cache:
            return self.cache[maskKey]

        nSelected = int(np.sum(binaryMask))
        nTotal = len(binaryMask)

        if nSelected == 0:
            result = (-1.0, 0.0)
            self.cache[maskKey] = result
            return result

        meanF1Macro = self.evaluateSubsetCV(binaryMask)
        penalty = self.lambdaPenalty * (nSelected / nTotal)
        fitnessValue = float(meanF1Macro - penalty)

        result = (fitnessValue, float(meanF1Macro))
        self.cache[maskKey] = result
        return result