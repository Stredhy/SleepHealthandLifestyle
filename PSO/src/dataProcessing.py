import os
from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def loadAndCleanDataset(filePath: str) -> Tuple[pd.DataFrame, pd.Series, dict]:
    """
    Carga el dataset, inspecciona valores faltantes, elimina identificadores,
    unifica categorías redundantes de IMC y descompone la presión arterial.
    """
    if not os.path.exists(filePath):
        raise FileNotFoundError(f"No se encontró el archivo en la ruta: {filePath}")

    df = pd.read_csv(filePath)
    missingSummary = df.isnull().sum().to_dict()

    # Filtrar únicamente registros con etiqueta conocida en Sleep Disorder (sin imputar)
    dfClean = df.dropna(subset=["Sleep Disorder"]).copy()

    # Eliminar Person ID por ser un identificador sin valor predictivo
    if "Person ID" in dfClean.columns:
        dfClean = dfClean.drop(columns=["Person ID"])

    # Unificar 'Normal Weight' con 'Normal' (sinonimia clínica OMS; evita dispersión en OHE)
    dfClean["BMI Category"] = dfClean["BMI Category"].replace({"Normal Weight": "Normal"})

    # Separar Blood Pressure ('126/83') en dos variables numéricas continuas
    bpParts = dfClean["Blood Pressure"].astype(str).str.split("/", expand=True)
    if bpParts.shape[1] != 2:
        raise ValueError("Formato inesperado en la columna 'Blood Pressure'.")

    dfClean["SystolicPressure"] = pd.to_numeric(bpParts[0], errors="raise") # presion sistoica
    dfClean["DiastolicPressure"] = pd.to_numeric(bpParts[1], errors="raise") # presion diastolica
    dfClean = dfClean.drop(columns=["Blood Pressure"])

    # Codificar variable objetivo binaria
    targetMapping = {"Insomnia": 0, "Sleep Apnea": 1}
    y = dfClean["Sleep Disorder"].map(targetMapping)
    if y.isnull().any():
        raise ValueError("Existen etiquetas desconocidas en 'Sleep Disorder'.")

    X = dfClean.drop(columns=["Sleep Disorder"])
    return X, y, missingSummary


def createPreprocessor() -> ColumnTransformer:
    """
    Construye el ColumnTransformer para estandarizar variables numéricas
    y aplicar One-Hot Encoding a las variables categóricas.
    """
    numericCols = [
        "Age",
        "Sleep Duration",
        "Quality of Sleep",
        "Physical Activity Level",
        "Stress Level",
        "Heart Rate",
        "Daily Steps",
        "SystolicPressure",
        "DiastolicPressure",
    ]
    categoricalCols = ["Gender", "Occupation", "BMI Category"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numericCols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categoricalCols),
        ],
        remainder="drop",
    )
    return preprocessor


def splitTrainTest(
    X: pd.DataFrame, y: pd.Series, testSize: float = 0.20, randomSeed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Divide los datos de forma estratificada en conjunto de entrenamiento/búsqueda
    y conjunto de prueba independiente.
    """
    return train_test_split(
        X, y, test_size=testSize, random_state=randomSeed, stratify=y
    )


def prepareStratifiedFolds(
    XTrain: pd.DataFrame, yTrain: pd.Series, nSplits: int = 5, randomSeed: int = 42
) -> Tuple[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], List[str]]:
    """
    Prepara los folds de validación cruzada estratificada ajustando el preprocesamiento
    estrictamente sobre los datos de entrenamiento de cada fold para evitar data leakage.
    """
    # Esquema de nombres canónicos derivado exclusivamente de XTrain
    refPreprocessor = createPreprocessor()
    refPreprocessor.fit(XTrain)
    canonicalFeatureNames = list(refPreprocessor.get_feature_names_out())

    skf = StratifiedKFold(n_splits=nSplits, shuffle=True, random_state=randomSeed)
    foldsData = []

    for trainIdx, valIdx in skf.split(XTrain, yTrain):
        XTrFold = XTrain.iloc[trainIdx]
        XValFold = XTrain.iloc[valIdx]
        yTrFold = yTrain.iloc[trainIdx].values
        yValFold = yTrain.iloc[valIdx].values

        # Ajuste exclusivo en el fold de entrenamiento
        foldPreprocessor = createPreprocessor()
        XTrRaw = foldPreprocessor.fit_transform(XTrFold)
        XValRaw = foldPreprocessor.transform(XValFold)
        foldCols = list(foldPreprocessor.get_feature_names_out())

        # Alineación de columnas en caso de que una categoría minoritaria no aparezca en el fold
        XTrAligned = (
            pd.DataFrame(XTrRaw, columns=foldCols)
            .reindex(columns=canonicalFeatureNames, fill_value=0.0)
            .values
        )
        XValAligned = (
            pd.DataFrame(XValRaw, columns=foldCols)
            .reindex(columns=canonicalFeatureNames, fill_value=0.0)
            .values
        )

        foldsData.append((XTrAligned, yTrFold, XValAligned, yValFold))

    return foldsData, canonicalFeatureNames


def transformFinalTrainTest(
    XTrain: pd.DataFrame, XTest: pd.DataFrame, canonicalFeatureNames: List[str]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Ajusta el preprocesador únicamente en XTrain completo y transforma XTrain y XTest
    para la evaluación final independiente.
    """
    finalPreprocessor = createPreprocessor()
    XTrRaw = finalPreprocessor.fit_transform(XTrain)
    XTeRaw = finalPreprocessor.transform(XTest)
    cols = list(finalPreprocessor.get_feature_names_out())

    XTrFinal = (
        pd.DataFrame(XTrRaw, columns=cols)
        .reindex(columns=canonicalFeatureNames, fill_value=0.0)
        .values
    )
    XTeFinal = (
        pd.DataFrame(XTeRaw, columns=cols)
        .reindex(columns=canonicalFeatureNames, fill_value=0.0)
        .values
    )
    return XTrFinal, XTeFinal