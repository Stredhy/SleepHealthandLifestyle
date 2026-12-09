from typing import Dict, List, Tuple
import numpy as np
from src.fitness import FitnessEvaluator


class BinaryParticleSwarmOptimization:
    """
    Implementación manual desde cero del algoritmo Binary Particle Swarm Optimization (BPSO)
    para selección de características.

    Cada partícula representa un subconjunto de características mediante un vector binario
    (1 = característica seleccionada, 0 = descartada). La velocidad es continua y se
    transforma en probabilidad mediante una función de transferencia:

      - "sigmoid" (S-shaped, Kennedy & Eberhart, 1997):
            x_ij = 1 si rand < 1 / (1 + exp(-v_ij)), en otro caso 0
      - "vshape"  (V-shaped, Mirjalili & Lewis, 2013):
            el bit x_ij se invierte si rand < |tanh(v_ij)|

    La inercia decrece linealmente de wMax a wMin para pasar de exploración a explotación.
    """

    def __init__(
        self,
        nFeatures: int,
        evaluator: FitnessEvaluator,
        heuristic: np.ndarray = None,
        nParticles: int = 20,
        maxIter: int = 30,
        wMax: float = 0.9,
        wMin: float = 0.4,
        c1: float = 2.0,
        c2: float = 2.0,
        vMax: float = 4.0,
        transferFunction: str = "sigmoid",
        initProb: float = 0.5,
        useHeuristicInit: bool = True,
        patience: int = 10,
        randomSeed: int = 42,
    ):
        if nFeatures <= 0:
            raise ValueError("nFeatures debe ser mayor a 0.")
        if heuristic is not None and len(heuristic) != nFeatures:
            raise ValueError("La dimensión de heuristic debe coincidir con nFeatures.")
        if not (0.0 <= wMin <= wMax):
            raise ValueError("Se requiere 0 <= wMin <= wMax.")
        if vMax <= 0:
            raise ValueError("vMax debe ser mayor a 0.")
        if transferFunction not in ("sigmoid", "vshape"):
            raise ValueError("transferFunction debe ser 'sigmoid' o 'vshape'.")
        if not (0.0 < initProb < 1.0):
            raise ValueError("initProb debe estar en (0, 1).")
        if useHeuristicInit and heuristic is None:
            raise ValueError("useHeuristicInit=True requiere un vector heuristic.")

        self.nFeatures = nFeatures
        self.evaluator = evaluator
        self.heuristic = None if heuristic is None else np.asarray(heuristic, dtype=float)
        self.nParticles = nParticles
        self.maxIter = maxIter
        self.wMax = wMax
        self.wMin = wMin
        self.c1 = c1
        self.c2 = c2
        self.vMax = vMax
        self.transferFunction = transferFunction
        self.initProb = initProb
        self.useHeuristicInit = useHeuristicInit
        self.patience = patience
        self.rng = np.random.default_rng(randomSeed)

        # Estado del enjambre (se inicializa en run())
        self.positions: np.ndarray = np.zeros((nParticles, nFeatures), dtype=int)
        self.velocities: np.ndarray = np.zeros((nParticles, nFeatures), dtype=float)
        self.pBestPositions: np.ndarray = np.zeros((nParticles, nFeatures), dtype=int)
        self.pBestFitness: np.ndarray = np.full(nParticles, -np.inf)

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

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------
    def _ensureAtLeastOne(self, position: np.ndarray) -> np.ndarray:
        """Garantiza que al menos 1 característica esté seleccionada."""
        if np.sum(position) == 0:
            if self.heuristic is not None:
                probs = self.heuristic / np.sum(self.heuristic)
                idx = int(self.rng.choice(self.nFeatures, p=probs))
            else:
                idx = int(self.rng.integers(self.nFeatures))
            position[idx] = 1
        return position

    def _inertia(self, iteration: int) -> float:
        """Inercia con decaimiento lineal de wMax (iteración 1) a wMin (última)."""
        if self.maxIter <= 1:
            return self.wMax
        return self.wMax - (self.wMax - self.wMin) * (iteration - 1) / (self.maxIter - 1)

    # ------------------------------------------------------------------
    # Fases del algoritmo
    # ------------------------------------------------------------------
    def initializeSwarm(self) -> None:
        """
        Inicializa posiciones binarias y velocidades continuas.
        Si useHeuristicInit=True, la probabilidad de seleccionar cada característica
        al inicio es proporcional a su información mutua escalada (eta en [0.1, 1]).
        """
        if self.useHeuristicInit:
            # Centrar alrededor de initProb manteniendo el orden de la heurística
            selectProbs = np.clip(self.initProb * self.heuristic / np.mean(self.heuristic), 0.05, 0.95)
        else:
            selectProbs = np.full(self.nFeatures, self.initProb)

        draws = self.rng.random((self.nParticles, self.nFeatures))
        self.positions = (draws < selectProbs).astype(int)
        for i in range(self.nParticles):
            self.positions[i] = self._ensureAtLeastOne(self.positions[i])

        self.velocities = self.rng.uniform(-1.0, 1.0, size=(self.nParticles, self.nFeatures))

    def updateVelocities(self, iteration: int) -> None:
        """
        v = w*v + c1*r1*(pBest - x) + c2*r2*(gBest - x), acotada a [-vMax, vMax].
        """
        w = self._inertia(iteration)
        r1 = self.rng.random((self.nParticles, self.nFeatures))
        r2 = self.rng.random((self.nParticles, self.nFeatures))

        cognitive = self.c1 * r1 * (self.pBestPositions - self.positions)
        social = self.c2 * r2 * (self.bestSolution[np.newaxis, :] - self.positions)

        self.velocities = w * self.velocities + cognitive + social
        self.velocities = np.clip(self.velocities, -self.vMax, self.vMax)

    def updatePositions(self) -> None:
        """Convierte velocidades en posiciones binarias con la función de transferencia."""
        draws = self.rng.random((self.nParticles, self.nFeatures))

        if self.transferFunction == "sigmoid":
            probs = 1.0 / (1.0 + np.exp(-self.velocities))
            self.positions = (draws < probs).astype(int)
        else:  # vshape: invertir el bit actual con probabilidad |tanh(v)|
            flipProbs = np.abs(np.tanh(self.velocities))
            flip = draws < flipProbs
            self.positions = np.where(flip, 1 - self.positions, self.positions).astype(int)

        for i in range(self.nParticles):
            self.positions[i] = self._ensureAtLeastOne(self.positions[i])

    def evaluateSwarm(self) -> Tuple[List[float], List[int], bool]:
        """Evalúa cada partícula y actualiza pBest y gBest."""
        fitnesses: List[float] = []
        featureCounts: List[int] = []
        improved = False

        for i in range(self.nParticles):
            fitnessVal, f1Val = self.evaluator.evaluateFitness(self.positions[i])
            fitnesses.append(fitnessVal)
            featureCounts.append(int(np.sum(self.positions[i])))

            if fitnessVal > self.pBestFitness[i]:
                self.pBestFitness[i] = fitnessVal
                self.pBestPositions[i] = self.positions[i].copy()

            if fitnessVal > self.bestFitness:
                self.bestFitness = fitnessVal
                self.bestF1Macro = f1Val
                self.bestSolution = self.positions[i].copy()
                improved = True

        return fitnesses, featureCounts, improved

    # ------------------------------------------------------------------
    # Ciclo principal
    # ------------------------------------------------------------------
    def run(self) -> Tuple[np.ndarray, float, float, Dict[str, List[float]]]:
        """
        Ejecuta el ciclo principal del enjambre.
        La iteración 1 evalúa el enjambre inicial; las siguientes mueven las partículas
        y las reevalúan. Así el total de evaluaciones es nParticles * maxIter,
        igual que nAnts * maxIter en el ACO (comparación justa).
        """
        stagnationCounter = 0

        for iteration in range(1, self.maxIter + 1):
            if iteration == 1:
                self.initializeSwarm()
            else:
                self.updateVelocities(iteration)
                self.updatePositions()

            fitnesses, featureCounts, improvedInIter = self.evaluateSwarm()
            stagnationCounter = 0 if improvedInIter else stagnationCounter + 1

            self.history["iteration"].append(iteration)
            self.history["bestFitness"].append(float(self.bestFitness))
            self.history["avgFitness"].append(float(np.mean(fitnesses)))
            self.history["bestNumFeatures"].append(int(np.sum(self.bestSolution)))
            self.history["avgNumFeatures"].append(float(np.mean(featureCounts)))

            print(
                f"[Iter {iteration:02d}/{self.maxIter:02d}] "
                f"w={self._inertia(iteration):.3f} | "
                f"Mejor Fitness: {self.bestFitness:.4f} | "
                f"Fitness Promedio: {np.mean(fitnesses):.4f} | "
                f"Características (Mejor): {int(np.sum(self.bestSolution))}/{self.nFeatures}"
            )

            if stagnationCounter >= self.patience:
                print(f"Convergencia alcanzada tras {self.patience} iteraciones sin mejora.")
                break

        return self.bestSolution, self.bestFitness, self.bestF1Macro, self.history
