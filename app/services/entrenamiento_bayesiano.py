import json
from datetime import datetime
from pathlib import Path

import joblib

from pgmpy.estimators import BayesianEstimator
from pgmpy.models import DiscreteBayesianNetwork

from app.services.preparacion_entrenamiento import (
    CONFIGURACIONES_MODELOS,
    preparar_datos_modelo,
)


RUTA_MODELOS_BAYESIANOS = (
    Path(__file__).resolve().parents[1]
    / "modelos_bayesianos"
)


def obtener_ruta_modelo(
    enfermedad: str,
) -> Path:
    """
    Devuelve la carpeta donde se guardarán
    los archivos de una enfermedad.
    """

    return (
        RUTA_MODELOS_BAYESIANOS
        / enfermedad
    )


def obtener_ruta_archivo_modelo(
    enfermedad: str,
) -> Path:
    """
    Construye la ruta del archivo PKL
    correspondiente a una enfermedad.
    """

    return (
        obtener_ruta_modelo(enfermedad)
        / f"modelo_{enfermedad}_v1.pkl"
    )


def obtener_ruta_configuracion(
    enfermedad: str,
) -> Path:
    """
    Construye la ruta del archivo JSON
    de configuración.
    """

    return (
        obtener_ruta_modelo(enfermedad)
        / "configuracion.json"
    )


def construir_dag(
    variables: list[str],
    objetivo: str,
) -> DiscreteBayesianNetwork:
    """
    Construye una red bayesiana discreta
    con estructura tipo Naive Bayes.

    El objetivo es el nodo padre y las
    variables clínicas son nodos hijos.
    """

    relaciones = [
        (
            objetivo,
            variable,
        )
        for variable in variables
    ]

    modelo = DiscreteBayesianNetwork(
        relaciones
    )

    return modelo


def aprender_parametros(
    modelo: DiscreteBayesianNetwork,
    train,
    equivalent_sample_size: int,
) -> None:
    """
    Aprende las CPT mediante estimación
    bayesiana con prior BDeu.

    Las CPT calculadas se agregan al modelo.
    """

    estimador = BayesianEstimator(
        modelo,
        train,
    )

    parametros = (
        estimador.get_parameters(
            prior_type="BDeu",
            equivalent_sample_size=(
                equivalent_sample_size
            ),
        )
    )

    modelo.add_cpds(
        *parametros
    )

    if not modelo.check_model():
        raise ValueError(
            "El modelo bayesiano generado "
            "no es válido."
        )


def entrenar_modelo(
    enfermedad: str,
    equivalent_sample_size: int = 5,
    proporcion_prueba: float = 0.20,
    semilla: int = 42,
) -> dict:
    """
    Prepara los datos, construye el DAG
    y aprende las CPT de una enfermedad.
    """

    preparacion = preparar_datos_modelo(
        enfermedad=enfermedad,
        proporcion_prueba=(
            proporcion_prueba
        ),
        semilla=semilla,
    )

    train = preparacion["train"]
    test = preparacion["test"]
    variables = preparacion["variables"]
    objetivo = preparacion["objetivo"]

    modelo = construir_dag(
        variables=variables,
        objetivo=objetivo,
    )

    aprender_parametros(
        modelo=modelo,
        train=train,
        equivalent_sample_size=(
            equivalent_sample_size
        ),
    )

    return {
        "enfermedad": enfermedad,
        "nombre_modelo": preparacion[
            "nombre_modelo"
        ],
        "modelo": modelo,
        "train": train,
        "test": test,
        "variables": variables,
        "objetivo": objetivo,
        "train_subject_ids": preparacion[
            "train_subject_ids"
        ],
        "test_subject_ids": preparacion[
            "test_subject_ids"
        ],
        "semilla_utilizada": preparacion[
            "semilla_utilizada"
        ],
        "proporcion_prueba": preparacion[
            "proporcion_prueba"
        ],
        "equivalent_sample_size": (
            equivalent_sample_size
        ),
    }


def guardar_modelo(
    resultado: dict,
) -> dict:
    """
    Guarda el modelo entrenado y su archivo
    de configuración.
    """

    enfermedad = resultado[
        "enfermedad"
    ]

    ruta_carpeta = obtener_ruta_modelo(
        enfermedad
    )

    ruta_modelo = (
        obtener_ruta_archivo_modelo(
            enfermedad
        )
    )

    ruta_configuracion = (
        obtener_ruta_configuracion(
            enfermedad
        )
    )

    ruta_carpeta.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        resultado["modelo"],
        ruta_modelo,
    )

    train = resultado["train"]
    test = resultado["test"]
    objetivo = resultado["objetivo"]

    configuracion = {
        "nombre": resultado[
            "nombre_modelo"
        ],
        "enfermedad": enfermedad,
        "version": "1.0.0",
        "objetivo": objetivo,
        "variables": resultado[
            "variables"
        ],
        "tipo_modelo": (
            "DiscreteBayesianNetwork"
        ),
        "estructura": "Naive Bayes",
        "estimador": "BayesianEstimator",
        "prior": "BDeu",
        "equivalent_sample_size": (
            resultado[
                "equivalent_sample_size"
            ]
        ),
        "semilla_utilizada": resultado[
            "semilla_utilizada"
        ],
        "proporcion_prueba": resultado[
            "proporcion_prueba"
        ],
        "casos_entrenamiento": len(
            train
        ),
        "casos_prueba": len(
            test
        ),
        "pacientes_entrenamiento": len(
            resultado[
                "train_subject_ids"
            ]
        ),
        "pacientes_prueba": len(
            resultado[
                "test_subject_ids"
            ]
        ),
        "positivos_entrenamiento": int(
            train[objetivo].sum()
        ),
        "positivos_prueba": int(
            test[objetivo].sum()
        ),
        "numero_nodos": len(
            resultado[
                "modelo"
            ].nodes()
        ),
        "numero_relaciones": len(
            resultado[
                "modelo"
            ].edges()
        ),
        "numero_cpt": len(
            resultado[
                "modelo"
            ].get_cpds()
        ),
        "fecha_entrenamiento": (
            datetime.now().isoformat()
        ),
        "estado": "CANDIDATO",
        "advertencia": (
            "Modelo experimental de uso "
            "académico. No constituye una "
            "herramienta clínica validada."
        ),
    }

    with open(
        ruta_configuracion,
        "w",
        encoding="utf-8",
    ) as archivo:
        json.dump(
            configuracion,
            archivo,
            indent=4,
            ensure_ascii=False,
        )

    return {
        "ruta_modelo": ruta_modelo,
        "ruta_configuracion": (
            ruta_configuracion
        ),
        "configuracion": configuracion,
    }


def entrenar_y_guardar_modelo(
    enfermedad: str,
    equivalent_sample_size: int = 5,
    proporcion_prueba: float = 0.20,
    semilla: int = 42,
) -> dict:
    """
    Ejecuta el flujo completo para una enfermedad:

    1. Prepara los datos.
    2. Construye el DAG.
    3. Aprende las CPT.
    4. Valida el modelo.
    5. Guarda el modelo y la configuración.
    """

    print(
        f"\nEntrenando modelo: "
        f"{enfermedad}"
    )

    print(
        "--------------------------------"
    )

    resultado = entrenar_modelo(
        enfermedad=enfermedad,
        equivalent_sample_size=(
            equivalent_sample_size
        ),
        proporcion_prueba=(
            proporcion_prueba
        ),
        semilla=semilla,
    )

    archivos = guardar_modelo(
        resultado
    )

    modelo = resultado["modelo"]
    objetivo = resultado["objetivo"]

    print(
        "Modelo entrenado correctamente."
    )

    print(
        f"Nombre: "
        f"{resultado['nombre_modelo']}"
    )

    print(
        f"Objetivo: {objetivo}"
    )

    print(
        f"Nodos: {len(modelo.nodes())}"
    )

    print(
        f"Relaciones: "
        f"{len(modelo.edges())}"
    )

    print(
        f"Número de CPT: "
        f"{len(modelo.get_cpds())}"
    )

    print(
        f"Modelo válido: "
        f"{modelo.check_model()}"
    )

    print(
        "Casos de entrenamiento:",
        len(resultado["train"]),
    )

    print(
        "Casos de prueba:",
        len(resultado["test"]),
    )

    print(
        "Positivos en entrenamiento:",
        int(
            resultado[
                "train"
            ][objetivo].sum()
        ),
    )

    print(
        "Positivos en prueba:",
        int(
            resultado[
                "test"
            ][objetivo].sum()
        ),
    )

    print(
        "Modelo guardado en:",
        archivos["ruta_modelo"],
    )

    print(
        "Configuración guardada en:",
        archivos[
            "ruta_configuracion"
        ],
    )

    return {
        **resultado,
        **archivos,
    }


def entrenar_todos_los_modelos(
    equivalent_sample_size: int = 5,
    proporcion_prueba: float = 0.20,
    semilla: int = 42,
) -> dict:
    """
    Entrena y guarda los cuatro modelos
    definidos en CONFIGURACIONES_MODELOS.
    """

    resultados = {}

    for enfermedad in (
        CONFIGURACIONES_MODELOS.keys()
    ):
        resultado = (
            entrenar_y_guardar_modelo(
                enfermedad=enfermedad,
                equivalent_sample_size=(
                    equivalent_sample_size
                ),
                proporcion_prueba=(
                    proporcion_prueba
                ),
                semilla=semilla,
            )
        )

        resultados[
            enfermedad
        ] = resultado

    return resultados


# Mantiene compatibilidad con el código
# anterior específico de neumonía.
def entrenar_modelo_neumonia(
    equivalent_sample_size: int = 5,
) -> dict:
    """
    Entrena solamente el modelo de neumonía.
    """

    return entrenar_modelo(
        enfermedad="neumonia",
        equivalent_sample_size=(
            equivalent_sample_size
        ),
        proporcion_prueba=0.20,
        semilla=42,
    )


def guardar_modelo_neumonia(
    resultado: dict,
) -> dict:
    """
    Guarda el modelo de neumonía manteniendo
    compatibilidad con el código anterior.
    """

    return guardar_modelo(
        resultado
    )


if __name__ == "__main__":
    print(
        "Entrenamiento de modelos "
        "bayesianos respiratorios"
    )

    print(
        "================================"
    )

    resultados = (
        entrenar_todos_los_modelos(
            equivalent_sample_size=5,
            proporcion_prueba=0.20,
            semilla=42,
        )
    )

    print(
        "\nResumen del entrenamiento"
    )

    print(
        "================================"
    )

    for enfermedad, resultado in (
        resultados.items()
    ):
        print(
            f"{enfermedad}: "
            f"modelo válido = "
            f"{resultado['modelo'].check_model()} | "
            f"CPT = "
            f"{len(resultado['modelo'].get_cpds())}"
        )

    print(
        "\nLos cuatro modelos quedaron "
        "en estado CANDIDATO."
    )

    print(
        "Advertencia: los modelos son "
        "prototipos académicos y aún "
        "deben ser evaluados."
    )