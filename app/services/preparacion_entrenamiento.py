from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


# Ruta absoluta calculada desde este archivo:
# app/services/preparacion_entrenamiento.py
RUTA_DATASET = (
    Path(__file__).resolve().parents[1]
    / "datasets"
    / "procesados"
    / "prosys_dataset_final_v1.csv"
)


VARIABLES_NEUMONIA = [
    "grupo_edad",
    "fiebre_cat",
    "dolor_toracico_cat",
    "temperatura_cat",
    "rr_cat",
    "spo2_cat",
    "ant_neumonia",
]

OBJETIVO_NEUMONIA = "dx_neumonia"


def cargar_dataset() -> pd.DataFrame:
    """
    Carga el dataset completo de ProSys.
    """

    if not RUTA_DATASET.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset en: {RUTA_DATASET}"
        )

    dataframe = pd.read_csv(RUTA_DATASET)

    if dataframe.empty:
        raise ValueError("El dataset está vacío.")

    return dataframe


def validar_columnas(
    dataframe: pd.DataFrame,
    variables: list[str],
    objetivo: str,
) -> None:
    """
    Comprueba que existan los identificadores, predictores y objetivo.
    """

    columnas_requeridas = [
        "subject_id",
        *variables,
        objetivo,
    ]

    columnas_faltantes = [
        columna
        for columna in columnas_requeridas
        if columna not in dataframe.columns
    ]

    if columnas_faltantes:
        raise ValueError(
            "Faltan columnas requeridas: "
            + ", ".join(columnas_faltantes)
        )


def preparar_datos_neumonia(
    proporcion_prueba: float = 0.20,
    semilla: int = 42,
):
    """
    Prepara entrenamiento y prueba para el modelo de neumonía.

    La división se realiza por subject_id para impedir que consultas
    del mismo paciente aparezcan en entrenamiento y prueba.
    """

    dataframe = cargar_dataset()

    validar_columnas(
        dataframe=dataframe,
        variables=VARIABLES_NEUMONIA,
        objetivo=OBJETIVO_NEUMONIA,
    )

    grupos = dataframe["subject_id"]

    divisor = GroupShuffleSplit(
        n_splits=1,
        test_size=proporcion_prueba,
        random_state=semilla,
    )

    indices_entrenamiento, indices_prueba = next(
        divisor.split(
            dataframe,
            dataframe[OBJETIVO_NEUMONIA],
            groups=grupos,
        )
    )

    datos_entrenamiento = dataframe.iloc[
        indices_entrenamiento
    ].copy()

    datos_prueba = dataframe.iloc[
        indices_prueba
    ].copy()

    # Confirmar que ningún paciente esté en ambos grupos.
    pacientes_entrenamiento = set(
        datos_entrenamiento["subject_id"]
    )

    pacientes_prueba = set(
        datos_prueba["subject_id"]
    )

    pacientes_repetidos = (
        pacientes_entrenamiento
        & pacientes_prueba
    )

    if pacientes_repetidos:
        raise ValueError(
            "Se encontraron pacientes presentes en "
            "entrenamiento y prueba."
        )

    # DataFrames que utilizará la red bayesiana.
    columnas_modelo = [
        *VARIABLES_NEUMONIA,
        OBJETIVO_NEUMONIA,
    ]

    train = datos_entrenamiento[
        columnas_modelo
    ].copy()

    test = datos_prueba[
        columnas_modelo
    ].copy()

    return {
        "train": train,
        "test": test,
        "train_subject_ids": pacientes_entrenamiento,
        "test_subject_ids": pacientes_prueba,
        "variables": VARIABLES_NEUMONIA,
        "objetivo": OBJETIVO_NEUMONIA,
    }


if __name__ == "__main__":
    resultado = preparar_datos_neumonia()

    train = resultado["train"]
    test = resultado["test"]

    print("Preparación del modelo de neumonía")
    print("----------------------------------")
    print(f"Ruta del dataset: {RUTA_DATASET}")
    print(f"Casos de entrenamiento: {len(train)}")
    print(f"Casos de prueba: {len(test)}")

    print(
        "Pacientes de entrenamiento:",
        len(resultado["train_subject_ids"]),
    )

    print(
        "Pacientes de prueba:",
        len(resultado["test_subject_ids"]),
    )

    print(
        "Positivos de neumonía en entrenamiento:",
        int(train[OBJETIVO_NEUMONIA].sum()),
    )

    print(
        "Positivos de neumonía en prueba:",
        int(test[OBJETIVO_NEUMONIA].sum()),
    )

    print(
        "Pacientes repetidos entre conjuntos:",
        len(
            resultado["train_subject_ids"]
            & resultado["test_subject_ids"]
        ),
    )

    print("\nVariables utilizadas:")
    for variable in resultado["variables"]:
        print(f"- {variable}")