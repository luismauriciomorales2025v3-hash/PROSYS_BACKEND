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
    CONFIGURACIONES_MODELOS,
    preparar_datos_modelo,
)


RUTA_MODELOS_BAYESIANOS = (
    Path(__file__).resolve().parents[1]
    / "modelos_bayesianos"
)


UMBRALES_EXPERIMENTALES = [
    0.05,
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


def obtener_ruta_carpeta_modelo(
    enfermedad: str,
) -> Path:
    """
    Devuelve la carpeta correspondiente
    a una enfermedad.
    """

    return (
        RUTA_MODELOS_BAYESIANOS
        / enfermedad
    )


def obtener_ruta_archivo_modelo(
    enfermedad: str,
) -> Path:
    """
    Obtiene la ruta del modelo PKL.
    """

    return (
        obtener_ruta_carpeta_modelo(
            enfermedad
        )
        / f"modelo_{enfermedad}_v1.pkl"
    )


def obtener_ruta_metricas(
    enfermedad: str,
) -> Path:
    """
    Obtiene la ruta de metricas.json.
    """

    return (
        obtener_ruta_carpeta_modelo(
            enfermedad
        )
        / "metricas.json"
    )


def obtener_ruta_comparacion(
    enfermedad: str,
) -> Path:
    """
    Obtiene la ruta del archivo de
    comparación de umbrales.
    """

    return (
        obtener_ruta_carpeta_modelo(
            enfermedad
        )
        / "comparacion_umbrales.json"
    )


def cargar_modelo(
    enfermedad: str,
):
    """
    Carga y valida el modelo entrenado
    correspondiente a una enfermedad.
    """

    ruta_modelo = (
        obtener_ruta_archivo_modelo(
            enfermedad
        )
    )

    if not ruta_modelo.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo "
            f"de {enfermedad} en: "
            f"{ruta_modelo}"
        )

    modelo = joblib.load(
        ruta_modelo
    )

    if not modelo.check_model():
        raise ValueError(
            f"El modelo de {enfermedad} "
            "no es válido."
        )

    return modelo


def obtener_estados_validos(
    modelo,
    variable: str,
) -> set:
    """
    Obtiene los estados conocidos por
    el modelo para una variable.
    """

    cpt = modelo.get_cpds(
        variable
    )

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
    Convierte una fila del dataset en
    evidencia compatible con el modelo.

    Si el valor no existe en los estados
    aprendidos, la evidencia se omite.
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
            evidencia[
                variable
            ] = valor

    return evidencia


def obtener_probabilidad_positiva(
    resultado_inferencia,
    objetivo: str,
) -> float:
    """
    Extrae P(objetivo = 1) del resultado
    de la inferencia.
    """

    estados = (
        resultado_inferencia
        .state_names[objetivo]
    )

    if 1 not in estados:
        raise ValueError(
            f"El objetivo {objetivo} "
            "no contiene el estado positivo 1."
        )

    indice_positivo = estados.index(1)

    return float(
        resultado_inferencia.values[
            indice_positivo
        ]
    )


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


def ejecutar_inferencias_prueba(
    enfermedad: str,
) -> dict:
    """
    Ejecuta una inferencia para cada caso
    de prueba de una enfermedad.

    Las probabilidades se calculan una sola
    vez y después se reutilizan para los
    distintos umbrales.
    """

    modelo = cargar_modelo(
        enfermedad
    )

    preparacion = preparar_datos_modelo(
        enfermedad=enfermedad,
        proporcion_prueba=0.20,
        semilla=42,
    )

    test = preparacion["test"]
    variables = preparacion["variables"]
    objetivo = preparacion["objetivo"]

    motor_inferencia = (
        VariableElimination(modelo)
    )

    valores_reales = []
    probabilidades = []
    cantidad_evidencias = []

    for _, fila in test.iterrows():
        evidencia = construir_evidencia(
            fila=fila,
            modelo=modelo,
            variables=variables,
        )

        resultado = motor_inferencia.query(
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

        valores_reales.append(
            int(fila[objetivo])
        )

        probabilidades.append(
            probabilidad_positiva
        )

        cantidad_evidencias.append(
            len(evidencia)
        )

    return {
        "enfermedad": enfermedad,
        "nombre_modelo": preparacion[
            "nombre_modelo"
        ],
        "objetivo": objetivo,
        "test": test,
        "variables": variables,
        "valores_reales": valores_reales,
        "probabilidades": probabilidades,
        "cantidad_evidencias": (
            cantidad_evidencias
        ),
        "semilla_utilizada": preparacion[
            "semilla_utilizada"
        ],
    }


def calcular_metricas_umbral(
    valores_reales: list[int],
    probabilidades: list[float],
    umbral: float,
) -> dict:
    """
    Calcula las métricas para un umbral
    específico.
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
        calcular_especificidad(
            matriz
        )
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
        "indice_youden": (
            indice_youden
        ),
        "positivos_predichos": int(
            sum(predicciones)
        ),
    }


def calcular_metricas_probabilisticas(
    valores_reales: list[int],
    probabilidades: list[float],
) -> dict:
    """
    Calcula métricas que utilizan las
    probabilidades directamente.
    """

    resultado = {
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
    }

    if len(set(valores_reales)) == 2:
        resultado["roc_auc"] = float(
            roc_auc_score(
                valores_reales,
                probabilidades,
            )
        )
    else:
        resultado["roc_auc"] = None

    return resultado


def evaluar_modelo(
    resultados_inferencia: dict,
    umbral_principal: float = 0.50,
) -> dict:
    """
    Evalúa un modelo con el umbral principal.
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

    metricas_umbral = (
        calcular_metricas_umbral(
            valores_reales=valores_reales,
            probabilidades=probabilidades,
            umbral=umbral_principal,
        )
    )

    metricas_probabilisticas = (
        calcular_metricas_probabilisticas(
            valores_reales=valores_reales,
            probabilidades=probabilidades,
        )
    )

    return {
        "modelo": resultados_inferencia[
            "nombre_modelo"
        ],
        "enfermedad": resultados_inferencia[
            "enfermedad"
        ],
        "objetivo": resultados_inferencia[
            "objetivo"
        ],
        "casos_prueba": len(
            resultados_inferencia[
                "test"
            ]
        ),
        "positivos_reales": int(
            sum(valores_reales)
        ),
        "semilla_utilizada": (
            resultados_inferencia[
                "semilla_utilizada"
            ]
        ),
        "promedio_evidencias_utilizadas": (
            float(
                np.mean(
                    resultados_inferencia[
                        "cantidad_evidencias"
                    ]
                )
            )
        ),
        **metricas_umbral,
        **metricas_probabilisticas,
        "estado": "CANDIDATO",
        "advertencia": (
            "Evaluación académica. "
            "El modelo no posee "
            "validación clínica."
        ),
    }


def comparar_umbrales(
    resultados_inferencia: dict,
    umbrales: list[float] | None = None,
) -> dict:
    """
    Compara diferentes umbrales utilizando
    las mismas probabilidades.
    """

    if umbrales is None:
        umbrales = (
            UMBRALES_EXPERIMENTALES
        )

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

    resultados = []

    for umbral in umbrales:
        resultado_umbral = (
            calcular_metricas_umbral(
                valores_reales=(
                    valores_reales
                ),
                probabilidades=(
                    probabilidades
                ),
                umbral=umbral,
            )
        )

        resultados.append(
            resultado_umbral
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

    metricas_probabilisticas = (
        calcular_metricas_probabilisticas(
            valores_reales=valores_reales,
            probabilidades=probabilidades,
        )
    )

    return {
        "modelo": resultados_inferencia[
            "nombre_modelo"
        ],
        "enfermedad": (
            resultados_inferencia[
                "enfermedad"
            ]
        ),
        "objetivo": resultados_inferencia[
            "objetivo"
        ],
        "casos_prueba": len(
            resultados_inferencia[
                "test"
            ]
        ),
        "positivos_reales": int(
            sum(valores_reales)
        ),
        **metricas_probabilisticas,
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


def guardar_json(
    informacion: dict,
    ruta_archivo: Path,
) -> None:
    """
    Guarda información en formato JSON.
    """

    ruta_archivo.parent.mkdir(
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


def evaluar_y_guardar_modelo(
    enfermedad: str,
) -> dict:
    """
    Ejecuta la evaluación completa de una
    enfermedad y guarda sus resultados.
    """

    print(
        f"\nEvaluando modelo: "
        f"{enfermedad}"
    )

    print(
        "--------------------------------"
    )

    resultados_inferencia = (
        ejecutar_inferencias_prueba(
            enfermedad=enfermedad
        )
    )

    metricas = evaluar_modelo(
        resultados_inferencia=(
            resultados_inferencia
        ),
        umbral_principal=0.50,
    )

    comparacion = comparar_umbrales(
        resultados_inferencia=(
            resultados_inferencia
        )
    )

    ruta_metricas = (
        obtener_ruta_metricas(
            enfermedad
        )
    )

    ruta_comparacion = (
        obtener_ruta_comparacion(
            enfermedad
        )
    )

    guardar_json(
        informacion=metricas,
        ruta_archivo=ruta_metricas,
    )

    guardar_json(
        informacion=comparacion,
        ruta_archivo=ruta_comparacion,
    )

    mejor_f1 = comparacion[
        "mejor_umbral_por_f1"
    ]

    mejor_youden = comparacion[
        "mejor_umbral_por_youden"
    ]

    print(
        f"Casos de prueba: "
        f"{metricas['casos_prueba']}"
    )

    print(
        f"Positivos reales: "
        f"{metricas['positivos_reales']}"
    )

    print(
        f"ROC-AUC: "
        f"{metricas['roc_auc']}"
    )

    print(
        f"Brier score: "
        f"{metricas['brier_score']:.4f}"
    )

    print(
        "Mejor umbral por F1:",
        mejor_f1["umbral"],
    )

    print(
        f"F1 máximo: "
        f"{mejor_f1['f1_score']:.4f}"
    )

    print(
        f"Sensibilidad: "
        f"{mejor_f1['sensibilidad_recall']:.4f}"
    )

    print(
        f"Especificidad: "
        f"{mejor_f1['especificidad']:.4f}"
    )

    print(
        "Mejor umbral por Youden:",
        mejor_youden["umbral"],
    )

    print(
        "Métricas guardadas en:",
        ruta_metricas,
    )

    print(
        "Comparación guardada en:",
        ruta_comparacion,
    )

    return {
        "metricas": metricas,
        "comparacion": comparacion,
    }


def evaluar_todos_los_modelos() -> dict:
    """
    Evalúa todos los modelos definidos
    en CONFIGURACIONES_MODELOS.
    """

    resultados = {}

    for enfermedad in (
        CONFIGURACIONES_MODELOS.keys()
    ):
        resultados[
            enfermedad
        ] = evaluar_y_guardar_modelo(
            enfermedad=enfermedad
        )

    return resultados


def imprimir_resumen_general(
    resultados: dict,
) -> None:
    """
    Imprime una comparación resumida entre
    los cuatro modelos.
    """

    print(
        "\nResumen general de evaluación"
    )

    print(
        "================================"
    )

    for enfermedad, resultado in (
        resultados.items()
    ):
        metricas = resultado[
            "metricas"
        ]

        comparacion = resultado[
            "comparacion"
        ]

        mejor = comparacion[
            "mejor_umbral_por_f1"
        ]

        roc_auc = metricas.get(
            "roc_auc"
        )

        roc_texto = (
            f"{roc_auc:.4f}"
            if roc_auc is not None
            else "No disponible"
        )

        print(
            f"{enfermedad} | "
            f"ROC-AUC={roc_texto} | "
            f"Mejor umbral="
            f"{mejor['umbral']:.2f} | "
            f"F1={mejor['f1_score']:.4f} | "
            f"Sensibilidad="
            f"{mejor['sensibilidad_recall']:.4f} | "
            f"Especificidad="
            f"{mejor['especificidad']:.4f}"
        )


if __name__ == "__main__":
    print(
        "Evaluación de modelos "
        "bayesianos respiratorios"
    )

    print(
        "================================"
    )

    resultados = (
        evaluar_todos_los_modelos()
    )

    imprimir_resumen_general(
        resultados
    )

    print(
        "\nLos resultados corresponden "
        "a prototipos académicos."
    )

    print(
        "Los modelos continúan en "
        "estado CANDIDATO."
    )