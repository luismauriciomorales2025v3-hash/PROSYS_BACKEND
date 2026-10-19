import json
from datetime import datetime
from pathlib import Path

import joblib

from pgmpy.estimators import BayesianEstimator
from pgmpy.models import DiscreteBayesianNetwork

from app.services.preparacion_entrenamiento import (
    OBJETIVO_NEUMONIA,
    preparar_datos_neumonia,
)


RUTA_MODELO_NEUMONIA = (
    Path(__file__).resolve().parents[1]
    / "modelos_bayesianos"
    / "neumonia"
)

ARCHIVO_MODELO = RUTA_MODELO_NEUMONIA / "modelo_neumonia_v1.pkl"
ARCHIVO_CONFIGURACION = RUTA_MODELO_NEUMONIA / "configuracion.json"


def construir_dag_neumonia(
    variables: list[str],
    objetivo: str,
) -> DiscreteBayesianNetwork:
    """
    Construye una red tipo Naive Bayes.

    El diagnóstico de neumonía será el nodo padre
    y las evidencias serán nodos hijos.
    """

    relaciones = [
        (objetivo, variable)
        for variable in variables
    ]

    modelo = DiscreteBayesianNetwork(relaciones)

    return modelo


def entrenar_modelo_neumonia(
    equivalent_sample_size: int = 5,
):
    """
    Prepara los datos, construye el DAG y aprende
    las CPT del modelo de neumonía.
    """

    resultado = preparar_datos_neumonia()

    train = resultado["train"]
    test = resultado["test"]
    variables = resultado["variables"]
    objetivo = resultado["objetivo"]

    modelo = construir_dag_neumonia(
        variables=variables,
        objetivo=objetivo,
    )

    estimador = BayesianEstimator(
    modelo,
    train,
    )

    parametros = estimador.get_parameters(
    prior_type="BDeu",
    equivalent_sample_size=equivalent_sample_size,
    )

    modelo.add_cpds(*parametros)

    if not modelo.check_model():
        raise ValueError(
            "El modelo bayesiano generado no es válido."
        )

    return {
        "modelo": modelo,
        "train": train,
        "test": test,
        "variables": variables,
        "objetivo": objetivo,
        "equivalent_sample_size": equivalent_sample_size,
    }


def guardar_modelo_neumonia(resultado: dict) -> None:
    """
    Guarda el modelo entrenado y su configuración.
    """

    RUTA_MODELO_NEUMONIA.mkdir(
        parents=True,
        exist_ok=True,
    )

    modelo = resultado["modelo"]

    joblib.dump(
        modelo,
        ARCHIVO_MODELO,
    )

    configuracion = {
        "nombre": "prosys_neumonia_v1",
        "version": "1.0.0",
        "objetivo": resultado["objetivo"],
        "variables": resultado["variables"],
        "tipo_modelo": "DiscreteBayesianNetwork",
        "estructura": "Naive Bayes",
        "estimador": "BayesianEstimator",
        "prior": "BDeu",
        "equivalent_sample_size": (
            resultado["equivalent_sample_size"]
        ),
        "casos_entrenamiento": len(
            resultado["train"]
        ),
        "casos_prueba": len(
            resultado["test"]
        ),
        "fecha_entrenamiento": (
            datetime.now().isoformat()
        ),
        "estado": "CANDIDATO",
    }

    with open(
        ARCHIVO_CONFIGURACION,
        "w",
        encoding="utf-8",
    ) as archivo:
        json.dump(
            configuracion,
            archivo,
            indent=4,
            ensure_ascii=False,
        )


if __name__ == "__main__":
    print("Entrenando modelo bayesiano de neumonía...")
    print("------------------------------------------")

    resultado = entrenar_modelo_neumonia(
        equivalent_sample_size=5,
    )

    guardar_modelo_neumonia(resultado)

    modelo = resultado["modelo"]

    print("Modelo entrenado correctamente.")
    print(f"Nodos: {list(modelo.nodes())}")
    print(f"Relaciones: {list(modelo.edges())}")

    print(
        "Número de CPT:",
        len(modelo.get_cpds()),
    )

    print(
        "Modelo válido:",
        modelo.check_model(),
    )

    print(
        "Modelo guardado en:",
        ARCHIVO_MODELO,
    )

    print(
        "Configuración guardada en:",
        ARCHIVO_CONFIGURACION,
    )

    print("\nCPT aprendidas:")

    for cpt in modelo.get_cpds():
        print("\n", cpt)