from typing import Dict, List, Tuple
import numpy as np
from src.fitness import FitnessEvaluator


class BinaryAntColonyOptimization:
    """
    Implementación manual desde cero del algoritmo Binary Ant Colony Optimization (BACO)
    con control de límites de feromonas (MMAS) para selección de características.
    """

    def __init__(
        self,
        nFeatures: int,
        heuristic: np.ndarray,
        evaluator: FitnessEvaluator,
        nAnts: int = 20,
        maxIter: int = 30,
        alpha: float = 1.0,
        beta: float = 1.5,
        rho: float = 0.15,
        qDeposit: float = 0.5,
        tauMin: float = 0.05,
        tauMax: float = 0.95,
        patience: int = 10,
        randomSeed: int = 42,
    ):
        if nFeatures <= 0:
            raise ValueError("nFeatures debe ser mayor a 0.")
        if len(heuristic) != nFeatures:
            raise ValueError("La dimensión de heuristic debe coincidir con nFeatures.")
        if not (0.0 < rho < 1.0):
            raise ValueError("La tasa de evaporación rho debe estar en (0, 1).")

        self.nFeatures = nFeatures
        self.heuristic = np.asarray(heuristic, dtype=float)
        self.evaluator = evaluator
        self.nAnts = nAnts
        self.maxIter = maxIter
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.qDeposit = qDeposit
        self.tauMin = tauMin
        self.tauMax = tauMax
        self.patience = patience
        self.rng = np.random.default_rng(randomSeed)

        # 4.1. Inicialización uniforme de feromonas en 0.5 (máxima incertidumbre inicial)
        self.pheromones = np.full(self.nFeatures, 0.5, dtype=float)

        self.bestSolution: np.ndarray = np.ones(self.nFeatures, dtype=int)
        self.bestFitness: float = -np.inf
        self.bestF1Macro: float = 0.0

        self.history: Dict[str, List[float]] = {
            "iteration": [],
            "bestFitness": [],
            "avgFitness": [],
            "bestNumFeatures": [],
            "avgNumFeatures": [],
        }

    def constructAntSolution(self) -> np.ndarray:
        """
        4.2. Construcción probabilística de una solución binaria para una hormiga,
        combinando rastro de feromona (tau) e información heurística (eta).
        """
        desireSelect = (self.pheromones ** self.alpha) * (self.heuristic ** self.beta)
        desireDiscard = ((1.0 - self.pheromones) ** self.alpha) * (0.5 ** self.beta)

        selectionProbs = desireSelect / (desireSelect + desireDiscard + 1e-12)
        randomDraws = self.rng.random(self.nFeatures)
        solution = (randomDraws < selectionProbs).astype(int)

        # Garantizar que al menos 1 característica sea seleccionada
        if np.sum(solution) == 0:
            normalizedProbs = selectionProbs / np.sum(selectionProbs)
            chosenIdx = int(self.rng.choice(self.nFeatures, p=normalizedProbs))
            solution[chosenIdx] = 1

        return solution

    def updatePheromones(
        self, antSolutions: List[np.ndarray], antFitnesses: List[float]
    ) -> None:
        """
        4.5. Actualización de feromonas mediante evaporación, depósito elitista
        (mejor de la iteración + mejor global) y acotamiento [tauMin, tauMax].
        """
        self.pheromones = (1.0 - self.rho) * self.pheromones

        iterBestIdx = int(np.argmax(antFitnesses))
        iterBestSolution = antSolutions[iterBestIdx]
        iterBestFitness = max(0.0, antFitnesses[iterBestIdx])

        deltaIter = self.qDeposit * iterBestFitness * iterBestSolution
        deltaGlobal = self.qDeposit * max(0.0, self.bestFitness) * self.bestSolution

        self.pheromones = self.pheromones + 0.5 * deltaIter + 0.5 * deltaGlobal
        self.pheromones = np.clip(self.pheromones, self.tauMin, self.tauMax)

    def run(self) -> Tuple[np.ndarray, float, float, Dict[str, List[float]]]:
        """
        Ejecuta el ciclo principal de optimización de la colonia de hormigas.
        """
        stagnationCounter = 0

        for iteration in range(1, self.maxIter + 1):
            antSolutions: List[np.ndarray] = []
            antFitnesses: List[float] = []
            antFeatureCounts: List[int] = []
            improvedInIter = False

            for _ in range(self.nAnts):
                solution = self.constructAntSolution()
                fitnessVal, f1Val = self.evaluator.evaluateFitness(solution)

                antSolutions.append(solution)
                antFitnesses.append(fitnessVal)
                antFeatureCounts.append(int(np.sum(solution)))

                if fitnessVal > self.bestFitness:
                    self.bestFitness = fitnessVal
                    self.bestF1Macro = f1Val
                    self.bestSolution = solution.copy()
                    improvedInIter = True

            stagnationCounter = 0 if improvedInIter else stagnationCounter + 1
            self.updatePheromones(antSolutions, antFitnesses)

            self.history["iteration"].append(iteration)
            self.history["bestFitness"].append(float(self.bestFitness))
            self.history["avgFitness"].append(float(np.mean(antFitnesses)))
            self.history["bestNumFeatures"].append(int(np.sum(self.bestSolution)))
            self.history["avgNumFeatures"].append(float(np.mean(antFeatureCounts)))

            print(
                f"[Iter {iteration:02d}/{self.maxIter:02d}] "
                f"Mejor Fitness: {self.bestFitness:.4f} | "
                f"Fitness Promedio: {np.mean(antFitnesses):.4f} | "
                f"Características (Mejor): {int(np.sum(self.bestSolution))}/{self.nFeatures}"
            )

            if stagnationCounter >= self.patience:
                print(
                    f"Convergencia alcanzada tras {self.patience} iteraciones sin mejora."
                )
                break

        return self.bestSolution, self.bestFitness, self.bestF1Macro, self.history