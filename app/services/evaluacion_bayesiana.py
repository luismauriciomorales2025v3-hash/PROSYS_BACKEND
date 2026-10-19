import json
from pathlib import Path

import joblib
import numpy as np

from pgmpy.inference import VariableElimination

from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app.services.preparacion_entrenamiento import (
    preparar_datos_neumonia,
)


RUTA_MODELO_NEUMONIA = (
    Path(__file__).resolve().parents[1]
    / "modelos_bayesianos"
    / "neumonia"
)

ARCHIVO_MODELO = (
    RUTA_MODELO_NEUMONIA
    / "modelo_neumonia_v1.pkl"
)

ARCHIVO_METRICAS = (
    RUTA_MODELO_NEUMONIA
    / "metricas.json"
)

ARCHIVO_COMPARACION_UMBRALES = (
    RUTA_MODELO_NEUMONIA
    / "comparacion_umbrales.json"
)


def cargar_modelo_neumonia():
    """
    Carga el modelo bayesiano entrenado
    para neumonía.
    """

    if not ARCHIVO_MODELO.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo en: "
            f"{ARCHIVO_MODELO}"
        )

    modelo = joblib.load(
        ARCHIVO_MODELO
    )

    if not modelo.check_model():
        raise ValueError(
            "El modelo cargado no es válido."
        )

    return modelo


def obtener_estados_validos(
    modelo,
    variable: str,
) -> set:
    """
    Obtiene los estados conocidos por el modelo
    para una variable.
    """

    cpt = modelo.get_cpds(variable)

    if cpt is None:
        return set()

    estados = cpt.state_names.get(
        variable,
        [],
    )

    return set(estados)


def construir_evidencia(
    fila,
    modelo,
    variables: list[str],
) -> dict:
    """
    Convierte una fila del dataset en evidencia
    compatible con los estados del modelo.

    Si un valor está ausente o no fue observado
    durante el entrenamiento, no se incorpora
    como evidencia.
    """

    evidencia = {}

    for variable in variables:
        valor = fila[variable]

        if valor is None:
            continue

        if (
            isinstance(valor, float)
            and np.isnan(valor)
        ):
            continue

        estados_validos = (
            obtener_estados_validos(
                modelo=modelo,
                variable=variable,
            )
        )

        if valor in estados_validos:
            evidencia[variable] = valor

    return evidencia


def obtener_probabilidad_positiva(
    resultado_inferencia,
    objetivo: str,
) -> float:
    """
    Extrae P(objetivo = 1) del resultado
    de la inferencia bayesiana.
    """

    estados = (
        resultado_inferencia
        .state_names[objetivo]
    )

    if 1 not in estados:
        raise ValueError(
            f"El estado positivo 1 no existe "
            f"para {objetivo}."
        )

    indice_positivo = estados.index(1)

    probabilidad = (
        resultado_inferencia.values[
            indice_positivo
        ]
    )

    return float(probabilidad)


def calcular_especificidad(
    matriz: np.ndarray,
) -> float:
    """
    Calcula la especificidad:

    TN / (TN + FP)
    """

    if matriz.shape != (2, 2):
        return 0.0

    verdadero_negativo = matriz[0, 0]
    falso_positivo = matriz[0, 1]

    denominador = (
        verdadero_negativo
        + falso_positivo
    )

    if denominador == 0:
        return 0.0

    return float(
        verdadero_negativo
        / denominador
    )


def ejecutar_inferencias_prueba() -> dict:
    """
    Carga el modelo y ejecuta una inferencia
    para cada caso del conjunto de prueba.

    Las probabilidades obtenidas se reutilizan
    después para evaluar distintos umbrales.
    """

    modelo = cargar_modelo_neumonia()

    preparacion = (
        preparar_datos_neumonia()
    )

    test = preparacion["test"]
    variables = preparacion["variables"]
    objetivo = preparacion["objetivo"]

    inferencia = VariableElimination(
        modelo
    )

    valores_reales = []
    probabilidades = []
    evidencias_utilizadas = []

    for _, fila in test.iterrows():
        evidencia = construir_evidencia(
            fila=fila,
            modelo=modelo,
            variables=variables,
        )

        resultado = inferencia.query(
            variables=[objetivo],
            evidence=evidencia,
            show_progress=False,
        )

        probabilidad_positiva = (
            obtener_probabilidad_positiva(
                resultado_inferencia=resultado,
                objetivo=objetivo,
            )
        )

        valor_real = int(
            fila[objetivo]
        )

        valores_reales.append(
            valor_real
        )

        probabilidades.append(
            probabilidad_positiva
        )

        evidencias_utilizadas.append(
            len(evidencia)
        )

    return {
        "test": test,
        "objetivo": objetivo,
        "valores_reales": valores_reales,
        "probabilidades": probabilidades,
        "evidencias_utilizadas": (
            evidencias_utilizadas
        ),
    }


def calcular_metricas_umbral(
    valores_reales: list[int],
    probabilidades: list[float],
    umbral: float,
) -> dict:
    """
    Calcula métricas de clasificación para
    un umbral determinado.
    """

    predicciones = [
        int(
            probabilidad >= umbral
        )
        for probabilidad in probabilidades
    ]

    matriz = confusion_matrix(
        valores_reales,
        predicciones,
        labels=[0, 1],
    )

    verdadero_negativo = int(
        matriz[0, 0]
    )

    falso_positivo = int(
        matriz[0, 1]
    )

    falso_negativo = int(
        matriz[1, 0]
    )

    verdadero_positivo = int(
        matriz[1, 1]
    )

    sensibilidad = float(
        recall_score(
            valores_reales,
            predicciones,
            zero_division=0,
        )
    )

    especificidad = (
        calcular_especificidad(matriz)
    )

    precision = float(
        precision_score(
            valores_reales,
            predicciones,
            zero_division=0,
        )
    )

    f1 = float(
        f1_score(
            valores_reales,
            predicciones,
            zero_division=0,
        )
    )

    accuracy = float(
        accuracy_score(
            valores_reales,
            predicciones,
        )
    )

    indice_youden = float(
        sensibilidad
        + especificidad
        - 1
    )

    return {
        "umbral": float(umbral),
        "matriz_confusion": {
            "verdaderos_negativos": (
                verdadero_negativo
            ),
            "falsos_positivos": (
                falso_positivo
            ),
            "falsos_negativos": (
                falso_negativo
            ),
            "verdaderos_positivos": (
                verdadero_positivo
            ),
        },
        "accuracy": accuracy,
        "sensibilidad_recall": (
            sensibilidad
        ),
        "especificidad": especificidad,
        "precision": precision,
        "f1_score": f1,
        "indice_youden": indice_youden,
        "positivos_predichos": int(
            sum(predicciones)
        ),
    }


def evaluar_modelo_neumonia(
    resultados_inferencia: dict,
    umbral: float = 0.50,
) -> dict:
    """
    Evalúa el modelo con el umbral principal.
    """

    valores_reales = (
        resultados_inferencia[
            "valores_reales"
        ]
    )

    probabilidades = (
        resultados_inferencia[
            "probabilidades"
        ]
    )

    objetivo = (
        resultados_inferencia[
            "objetivo"
        ]
    )

    test = (
        resultados_inferencia[
            "test"
        ]
    )

    evaluacion_umbral = (
        calcular_metricas_umbral(
            valores_reales=valores_reales,
            probabilidades=probabilidades,
            umbral=umbral,
        )
    )

    metricas = {
        "modelo": (
            "prosys_neumonia_v1"
        ),
        "objetivo": objetivo,
        "casos_prueba": len(test),
        "positivos_reales": int(
            sum(valores_reales)
        ),
        **evaluacion_umbral,
        "brier_score": float(
            brier_score_loss(
                valores_reales,
                probabilidades,
            )
        ),
        "log_loss": float(
            log_loss(
                valores_reales,
                probabilidades,
                labels=[0, 1],
            )
        ),
        "promedio_evidencias_utilizadas": (
            float(
                np.mean(
                    resultados_inferencia[
                        "evidencias_utilizadas"
                    ]
                )
            )
        ),
    }

    if len(set(valores_reales)) == 2:
        metricas["roc_auc"] = float(
            roc_auc_score(
                valores_reales,
                probabilidades,
            )
        )
    else:
        metricas["roc_auc"] = None

    return metricas


def comparar_umbrales_neumonia(
    resultados_inferencia: dict,
    umbrales: list[float] | None = None,
) -> dict:
    """
    Compara diferentes umbrales utilizando
    las mismas probabilidades de prueba.

    Esta función no vuelve a ejecutar las
    inferencias bayesianas.
    """

    if umbrales is None:
        umbrales = [
            0.10,
            0.15,
            0.20,
            0.25,
            0.30,
            0.35,
            0.40,
            0.45,
            0.50,
        ]

    valores_reales = (
        resultados_inferencia[
            "valores_reales"
        ]
    )

    probabilidades = (
        resultados_inferencia[
            "probabilidades"
        ]
    )

    objetivo = (
        resultados_inferencia[
            "objetivo"
        ]
    )

    test = (
        resultados_inferencia[
            "test"
        ]
    )

    resultados = []

    for umbral in umbrales:
        metricas_umbral = (
            calcular_metricas_umbral(
                valores_reales=valores_reales,
                probabilidades=probabilidades,
                umbral=umbral,
            )
        )

        resultados.append(
            metricas_umbral
        )

    mejor_por_f1 = max(
        resultados,
        key=lambda resultado: (
            resultado["f1_score"]
        ),
    )

    mejor_por_youden = max(
        resultados,
        key=lambda resultado: (
            resultado["indice_youden"]
        ),
    )

    roc_auc = None

    if len(set(valores_reales)) == 2:
        roc_auc = float(
            roc_auc_score(
                valores_reales,
                probabilidades,
            )
        )

    comparacion = {
        "modelo": (
            "prosys_neumonia_v1"
        ),
        "objetivo": objetivo,
        "casos_prueba": len(test),
        "positivos_reales": int(
            sum(valores_reales)
        ),
        "roc_auc": roc_auc,
        "brier_score": float(
            brier_score_loss(
                valores_reales,
                probabilidades,
            )
        ),
        "log_loss": float(
            log_loss(
                valores_reales,
                probabilidades,
                labels=[0, 1],
            )
        ),
        "mejor_umbral_por_f1": (
            mejor_por_f1
        ),
        "mejor_umbral_por_youden": (
            mejor_por_youden
        ),
        "resultados": resultados,
        "advertencia": (
            "Comparación académica. "
            "Los umbrales no han sido "
            "validados clínicamente."
        ),
    }

    return comparacion


def guardar_json(
    informacion: dict,
    ruta_archivo: Path,
) -> None:
    """
    Guarda información en formato JSON.
    """

    RUTA_MODELO_NEUMONIA.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        ruta_archivo,
        "w",
        encoding="utf-8",
    ) as archivo:
        json.dump(
            informacion,
            archivo,
            indent=4,
            ensure_ascii=False,
        )


def imprimir_resumen_umbrales(
    comparacion: dict,
) -> None:
    """
    Muestra un resumen compacto de los
    resultados para cada umbral.
    """

    print("\nResumen por umbral:")
    print("-------------------")

    for resultado in comparacion[
        "resultados"
    ]:
        matriz = resultado[
            "matriz_confusion"
        ]

        print(
            f"Umbral="
            f"{resultado['umbral']:.2f} | "
            f"Sensibilidad="
            f"{resultado['sensibilidad_recall']:.3f} | "
            f"Especificidad="
            f"{resultado['especificidad']:.3f} | "
            f"Precision="
            f"{resultado['precision']:.3f} | "
            f"F1="
            f"{resultado['f1_score']:.3f} | "
            f"VP="
            f"{matriz['verdaderos_positivos']} | "
            f"FP="
            f"{matriz['falsos_positivos']} | "
            f"FN="
            f"{matriz['falsos_negativos']}"
        )


if __name__ == "__main__":
    print(
        "Evaluando modelo bayesiano "
        "de neumonía..."
    )

    print(
        "--------------------------------"
    )

    # Las inferencias se ejecutan una vez.
    resultados_inferencia = (
        ejecutar_inferencias_prueba()
    )

    # Mantener la evaluación original
    # con umbral de 0.50.
    metricas = evaluar_modelo_neumonia(
        resultados_inferencia=(
            resultados_inferencia
        ),
        umbral=0.50,
    )

    guardar_json(
        informacion=metricas,
        ruta_archivo=ARCHIVO_METRICAS,
    )

    print(
        "\nMétricas originales "
        "con umbral 0.50:"
    )

    print(
        json.dumps(
            metricas,
            indent=4,
            ensure_ascii=False,
        )
    )

    print(
        "\nComparando distintos "
        "umbrales..."
    )

    comparacion = (
        comparar_umbrales_neumonia(
            resultados_inferencia=(
                resultados_inferencia
            )
        )
    )

    guardar_json(
        informacion=comparacion,
        ruta_archivo=(
            ARCHIVO_COMPARACION_UMBRALES
        ),
    )

    print(
        "\nMejor resultado "
        "por F1-score:"
    )

    print(
        json.dumps(
            comparacion[
                "mejor_umbral_por_f1"
            ],
            indent=4,
            ensure_ascii=False,
        )
    )

    print(
        "\nMejor equilibrio por "
        "índice de Youden:"
    )

    print(
        json.dumps(
            comparacion[
                "mejor_umbral_por_youden"
            ],
            indent=4,
            ensure_ascii=False,
        )
    )

    imprimir_resumen_umbrales(
        comparacion
    )

    print(
        "\nMétricas originales "
        "guardadas en:",
        ARCHIVO_METRICAS,
    )

    print(
        "Comparación de umbrales "
        "guardada en:",
        ARCHIVO_COMPARACION_UMBRALES,
    )

    print(
        "\nAdvertencia: los resultados "
        "pertenecen a un prototipo "
        "académico y no constituyen "
        "validación clínica."
    )