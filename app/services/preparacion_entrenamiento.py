from pathlib import Path

import pandas as pd

from sklearn.model_selection import (
    GroupShuffleSplit,
)


RUTA_DATASET = (
    Path(__file__).resolve().parents[1]
    / "datasets"
    / "procesados"
    / "prosys_dataset_final_v1.csv"
)


CONFIGURACIONES_MODELOS = {
    "neumonia": {
        "nombre": "prosys_neumonia_v1",
        "objetivo": "dx_neumonia",
        "variables": [
            "grupo_edad",
            "fiebre_cat",
            "dolor_toracico_cat",
            "temperatura_cat",
            "rr_cat",
            "spo2_cat",
            "ant_neumonia",
        ],
    },
    "insuficiencia_respiratoria": {
        "nombre": (
            "prosys_insuficiencia_"
            "respiratoria_v1"
        ),
        "objetivo": (
            "dx_insuficiencia_respiratoria"
        ),
        "variables": [
            "grupo_edad",
            "hipoxia_motivo_cat",
            "rr_cat",
            "spo2_cat",
            "fc_cat",
            "ant_insuficiencia_respiratoria",
            "ant_epoc",
        ],
    },
    "epoc": {
        "nombre": "prosys_epoc_v1",
        "objetivo": "dx_epoc",
        "variables": [
            "grupo_edad",
            "sexo_cat",
            "disnea_cat",
            "rr_cat",
            "spo2_cat",
            "ant_epoc",
        ],
    },
    "asma": {
        "nombre": "prosys_asma_v1",
        "objetivo": "dx_asma",
        "variables": [
            "grupo_edad",
            "disnea_cat",
            "rr_cat",
            "spo2_cat",
            "ant_asma",
        ],
    },
}


OBJETIVO_NEUMONIA = (
    CONFIGURACIONES_MODELOS[
        "neumonia"
    ]["objetivo"]
)

VARIABLES_NEUMONIA = (
    CONFIGURACIONES_MODELOS[
        "neumonia"
    ]["variables"]
)


def cargar_dataset() -> pd.DataFrame:
    """
    Carga el dataset completo de ProSys.
    """

    if not RUTA_DATASET.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset en: "
            f"{RUTA_DATASET}"
        )

    dataframe = pd.read_csv(
        RUTA_DATASET
    )

    if dataframe.empty:
        raise ValueError(
            "El dataset está vacío."
        )

    return dataframe


def obtener_configuracion_modelo(
    enfermedad: str,
) -> dict:
    """
    Obtiene la configuración del modelo
    solicitado.
    """

    enfermedad_normalizada = (
        enfermedad
        .strip()
        .lower()
    )

    if (
        enfermedad_normalizada
        not in CONFIGURACIONES_MODELOS
    ):
        modelos_disponibles = ", ".join(
            CONFIGURACIONES_MODELOS.keys()
        )

        raise ValueError(
            f"Modelo no reconocido: "
            f"{enfermedad}. "
            f"Modelos disponibles: "
            f"{modelos_disponibles}"
        )

    configuracion = (
        CONFIGURACIONES_MODELOS[
            enfermedad_normalizada
        ].copy()
    )

    configuracion[
        "enfermedad"
    ] = enfermedad_normalizada

    return configuracion


def validar_columnas(
    dataframe: pd.DataFrame,
    variables: list[str],
    objetivo: str,
) -> None:
    """
    Comprueba que existan los identificadores,
    predictores y objetivo.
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
            + ", ".join(
                columnas_faltantes
            )
        )


def validar_objetivo_binario(
    dataframe: pd.DataFrame,
    objetivo: str,
) -> None:
    """
    Comprueba que el objetivo contenga
    únicamente los estados binarios 0 y 1.
    """

    estados = set(
        dataframe[
            objetivo
        ]
        .dropna()
        .unique()
        .tolist()
    )

    if not estados.issubset({0, 1}):
        raise ValueError(
            f"El objetivo {objetivo} "
            f"contiene estados no válidos: "
            f"{estados}"
        )

    if estados != {0, 1}:
        raise ValueError(
            f"El objetivo {objetivo} "
            "debe contener casos positivos "
            "y negativos."
        )


def buscar_division_valida(
    dataframe: pd.DataFrame,
    objetivo: str,
    proporcion_prueba: float,
    semilla_inicial: int,
    intentos_maximos: int = 200,
):
    """
    Busca una división por subject_id que
    mantenga casos positivos y negativos
    tanto en entrenamiento como en prueba.

    Esto resulta especialmente importante
    para EPOC y asma, que tienen pocos
    casos positivos.
    """

    grupos = dataframe[
        "subject_id"
    ]

    for desplazamiento in range(
        intentos_maximos
    ):
        semilla = (
            semilla_inicial
            + desplazamiento
        )

        divisor = GroupShuffleSplit(
            n_splits=1,
            test_size=proporcion_prueba,
            random_state=semilla,
        )

        (
            indices_entrenamiento,
            indices_prueba,
        ) = next(
            divisor.split(
                dataframe,
                dataframe[objetivo],
                groups=grupos,
            )
        )

        train_temporal = dataframe.iloc[
            indices_entrenamiento
        ]

        test_temporal = dataframe.iloc[
            indices_prueba
        ]

        estados_train = set(
            train_temporal[
                objetivo
            ].unique()
        )

        estados_test = set(
            test_temporal[
                objetivo
            ].unique()
        )

        if (
            estados_train == {0, 1}
            and estados_test == {0, 1}
        ):
            return {
                "indices_entrenamiento": (
                    indices_entrenamiento
                ),
                "indices_prueba": (
                    indices_prueba
                ),
                "semilla_utilizada": semilla,
            }

    raise ValueError(
        f"No se encontró una división válida "
        f"para {objetivo} después de "
        f"{intentos_maximos} intentos."
    )


def preparar_datos_modelo(
    enfermedad: str,
    proporcion_prueba: float = 0.20,
    semilla: int = 42,
) -> dict:
    """
    Prepara entrenamiento y prueba para
    cualquiera de los cuatro modelos.

    La división se realiza por subject_id
    para impedir que visitas del mismo
    paciente aparezcan en entrenamiento
    y prueba.
    """

    configuracion = (
        obtener_configuracion_modelo(
            enfermedad
        )
    )

    variables = configuracion[
        "variables"
    ]

    objetivo = configuracion[
        "objetivo"
    ]

    dataframe = cargar_dataset()

    validar_columnas(
        dataframe=dataframe,
        variables=variables,
        objetivo=objetivo,
    )

    validar_objetivo_binario(
        dataframe=dataframe,
        objetivo=objetivo,
    )

    division = buscar_division_valida(
        dataframe=dataframe,
        objetivo=objetivo,
        proporcion_prueba=(
            proporcion_prueba
        ),
        semilla_inicial=semilla,
    )

    datos_entrenamiento = dataframe.iloc[
        division[
            "indices_entrenamiento"
        ]
    ].copy()

    datos_prueba = dataframe.iloc[
        division[
            "indices_prueba"
        ]
    ].copy()

    pacientes_entrenamiento = set(
        datos_entrenamiento[
            "subject_id"
        ]
    )

    pacientes_prueba = set(
        datos_prueba[
            "subject_id"
        ]
    )

    pacientes_repetidos = (
        pacientes_entrenamiento
        & pacientes_prueba
    )

    if pacientes_repetidos:
        raise ValueError(
            "Se encontraron pacientes "
            "presentes en entrenamiento "
            "y prueba."
        )

    columnas_modelo = [
        *variables,
        objetivo,
    ]

    train = datos_entrenamiento[
        columnas_modelo
    ].copy()

    test = datos_prueba[
        columnas_modelo
    ].copy()

    if train.isna().any().any():
        raise ValueError(
            "El conjunto de entrenamiento "
            "contiene valores nulos técnicos."
        )

    if test.isna().any().any():
        raise ValueError(
            "El conjunto de prueba contiene "
            "valores nulos técnicos."
        )

    return {
        "enfermedad": configuracion[
            "enfermedad"
        ],
        "nombre_modelo": configuracion[
            "nombre"
        ],
        "train": train,
        "test": test,
        "train_subject_ids": (
            pacientes_entrenamiento
        ),
        "test_subject_ids": (
            pacientes_prueba
        ),
        "variables": variables,
        "objetivo": objetivo,
        "semilla_utilizada": division[
            "semilla_utilizada"
        ],
        "proporcion_prueba": (
            proporcion_prueba
        ),
    }


def preparar_datos_neumonia(
    proporcion_prueba: float = 0.20,
    semilla: int = 42,
) -> dict:
    """
    Mantiene compatibilidad con los servicios
    actuales de neumonía.
    """

    return preparar_datos_modelo(
        enfermedad="neumonia",
        proporcion_prueba=(
            proporcion_prueba
        ),
        semilla=semilla,
    )


def imprimir_resumen_preparacion(
    resultado: dict,
) -> None:
    """
    Muestra un resumen de la preparación
    de un modelo.
    """

    train = resultado["train"]
    test = resultado["test"]
    objetivo = resultado["objetivo"]

    pacientes_repetidos = (
        resultado[
            "train_subject_ids"
        ]
        & resultado[
            "test_subject_ids"
        ]
    )

    print(
        f"\nModelo: "
        f"{resultado['nombre_modelo']}"
    )

    print(
        f"Enfermedad: "
        f"{resultado['enfermedad']}"
    )

    print(
        f"Objetivo: {objetivo}"
    )

    print(
        f"Semilla utilizada: "
        f"{resultado['semilla_utilizada']}"
    )

    print(
        f"Casos de entrenamiento: "
        f"{len(train)}"
    )

    print(
        f"Casos de prueba: "
        f"{len(test)}"
    )

    print(
        "Pacientes de entrenamiento:",
        len(
            resultado[
                "train_subject_ids"
            ]
        ),
    )

    print(
        "Pacientes de prueba:",
        len(
            resultado[
                "test_subject_ids"
            ]
        ),
    )

    print(
        "Positivos en entrenamiento:",
        int(
            train[
                objetivo
            ].sum()
        ),
    )

    print(
        "Positivos en prueba:",
        int(
            test[
                objetivo
            ].sum()
        ),
    )

    print(
        "Pacientes repetidos:",
        len(pacientes_repetidos),
    )

    print(
        "Variables utilizadas:"
    )

    for variable in resultado[
        "variables"
    ]:
        print(
            f"- {variable}"
        )


if __name__ == "__main__":
    print(
        "Validando preparación de "
        "los cuatro modelos..."
    )

    print(
        "================================"
    )

    for enfermedad in (
        CONFIGURACIONES_MODELOS.keys()
    ):
        resultado = (
            preparar_datos_modelo(
                enfermedad=enfermedad,
                proporcion_prueba=0.20,
                semilla=42,
            )
        )

        imprimir_resumen_preparacion(
            resultado
        )

        print(
            "--------------------------------"
        )