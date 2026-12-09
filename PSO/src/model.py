from sklearn.ensemble import RandomForestClassifier


def buildBaseClassifier(randomSeed: int = 42) -> RandomForestClassifier:
    """
    Crea el clasificador Random Forest base con hiperparámetros fijos
    para aislar el impacto de la selección de características mediante ACO.
    """
    return RandomForestClassifier(
        n_estimators=100,
        random_state=randomSeed,
        n_jobs=1,
    )