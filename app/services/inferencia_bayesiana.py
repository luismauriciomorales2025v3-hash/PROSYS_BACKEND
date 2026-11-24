import copy
import json
from functools import lru_cache
from pathlib import Path

import joblib

from pgmpy.inference import VariableElimination

from app.services.preparacion_entrenamiento import (
    CONFIGURACIONES_MODELOS,
)


RUTA_MODELOS_BAYESIANOS = (
    Path(__file__).resolve().parents[1]
    / "modelos_bayesianos"
)

UMBRAL_PREDETERMINADO = 0.50


def obtener_ruta_carpeta_modelo(
    enfermedad: str,
) -> Path:
    """
    Devuelve la carpeta correspondiente
    al modelo de una enfermedad.
    """

    return (
        RUTA_MODELOS_BAYESIANOS
        / enfermedad
    )


def obtener_ruta_archivo_modelo(
    enfermedad: str,
) -> Path:
    """
    Devuelve la ruta del archivo PKL
    correspondiente a una enfermedad.
    """

    return (
        obtener_ruta_carpeta_modelo(
            enfermedad
        )
        / f"modelo_{enfermedad}_v1.pkl"
    )


def obtener_ruta_configuracion(
    enfermedad: str,
) -> Path:
    """
    Devuelve la ruta de configuracion.json.
    """

    return (
        obtener_ruta_carpeta_modelo(
            enfermedad
        )
        / "configuracion.json"
    )


def obtener_ruta_comparacion_umbrales(
    enfermedad: str,
) -> Path:
    """
    Devuelve la ruta de
    comparacion_umbrales.json.
    """

    return (
        obtener_ruta_carpeta_modelo(
            enfermedad
        )
        / "comparacion_umbrales.json"
    )


def obtener_ruta_metricas(
    enfermedad: str,
) -> Path:
    """
    Devuelve la ruta de metricas.json.
    """

    return (
        obtener_ruta_carpeta_modelo(
            enfermedad
        )
        / "metricas.json"
    )


@lru_cache(maxsize=32)
def _leer_json_cacheado(
    ruta_texto: str,
) -> dict:
    ruta_archivo = Path(ruta_texto)
    if not ruta_archivo.exists():
        return {}

    with open(
        ruta_archivo,
        "r",
        encoding="utf-8",
    ) as archivo:
        return json.load(archivo)


def cargar_archivo_json(
    ruta_archivo: Path,
) -> dict:
    """
    Carga un archivo JSON usando caché en memoria por proceso.

    Si el archivo no existe, devuelve
    un diccionario vacío.
    """

    return _leer_json_cacheado(
        str(ruta_archivo.resolve())
    )


@lru_cache(maxsize=8)
def cargar_modelo(
    enfermedad: str,
):
    """
    Carga, valida y cachea en memoria por proceso
    el modelo bayesiano de una enfermedad.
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


@lru_cache(maxsize=8)
def _obtener_motor_inferencia_cacheado(
    enfermedad: str,
) -> VariableElimination:
    """
    Construye y cachea en memoria por proceso el motor VariableElimination
    asociado al modelo bayesiano de una enfermedad.
    """
    return VariableElimination(cargar_modelo(enfermedad))


def obtener_umbral_experimental(
    enfermedad: str,
) -> float:
    """
    Obtiene el mejor umbral por F1-score
    calculado durante la evaluación.

    Si no existe la comparación, utiliza
    el umbral predeterminado 0.50.
    """

    ruta_comparacion = (
        obtener_ruta_comparacion_umbrales(
            enfermedad
        )
    )

    comparacion = cargar_archivo_json(
        ruta_comparacion
    )

    mejor_resultado = comparacion.get(
        "mejor_umbral_por_f1",
        {},
    )

    umbral = mejor_resultado.get(
        "umbral",
        UMBRAL_PREDETERMINADO,
    )

    return float(umbral)


def obtener_estados_validos(
    modelo,
    variable: str,
) -> list:
    """
    Devuelve los estados conocidos por
    el modelo para una variable.
    """

    cpt = modelo.get_cpds(
        variable
    )

    if cpt is None:
        return []

    estados = cpt.state_names.get(
        variable,
        [],
    )

    return list(estados)


def _parsear_temperatura_alta(
    evidencias: dict,
    valor: object,
) -> float | None:
    """
    Detecta si una temperatura febril (> 38.0 °C) fue
    convertida a DESCONOCIDO o enviada directamente fuera
    del rango aprendido por los modelos v1.0.0.
    """
    for clave in ("temperatura_original_c", "temperatura_valor_original"):
        bruto = evidencias.get(clave)
        if isinstance(bruto, (int, float)) and not isinstance(bruto, bool) and float(bruto) > 38.0:
            return float(bruto)
    if isinstance(valor, (int, float)) and not isinstance(valor, bool) and float(valor) > 38.0:
        return float(valor)
    if isinstance(valor, str) and valor.strip().startswith(">38"):
        return 38.1
    return None


def normalizar_evidencias(
    modelo,
    evidencias: dict,
    objetivo: str,
) -> tuple[dict, list[dict]]:
    """
    Valida las evidencias recibidas contra
    los nodos y estados del modelo.

    Los valores vacíos, None o DESCONOCIDO
    se omiten para permitir inferencia
    bayesiana con evidencia parcial.
    Si temperatura > 38.0 °C se convierte a DESCONOCIDO,
    se registra en evidencias_descartadas con su motivo
    técnico (requiere reentrenamiento posterior del PKL).

    Devuelve:
    - evidencias válidas;
    - evidencias descartadas.
    """

    evidencias_validas = {}
    evidencias_descartadas = []

    nodos_modelo = set(
        modelo.nodes()
    )

    for variable, valor in evidencias.items():
        if variable == objetivo:
            evidencias_descartadas.append(
                {
                    "variable": variable,
                    "valor": valor,
                    "motivo": (
                        "El objetivo no puede "
                        "utilizarse como evidencia."
                    ),
                }
            )

            continue

        if variable not in nodos_modelo:
            # Esta variable puede pertenecer a
            # otro modelo. No se considera un
            # error para el modelo actual.
            continue

        if variable == "temperatura_cat":
            temp_alta = _parsear_temperatura_alta(
                evidencias=evidencias,
                valor=valor,
            )
            if temp_alta is not None and (
                isinstance(valor, (int, float))
                or (
                    isinstance(valor, str)
                    and valor.strip().upper() in {"DESCONOCIDO", ">38.0", ">38"}
                )
            ):
                estados_temp = obtener_estados_validos(
                    modelo=modelo,
                    variable=variable,
                )
                evidencias_descartadas.append(
                    {
                        "variable": variable,
                        "valor": f"{temp_alta:.1f} °C -> DESCONOCIDO",
                        "motivo": (
                            "Temperatura > 38.0 °C convertida a DESCONOCIDO: "
                            "el modelo v1.0.0 solo contempla '35.1-36.0' y '36.1-38.0'. "
                            "Requiere reentrenamiento posterior."
                        ),
                        "estados_validos": estados_temp,
                    }
                )
                continue

        if valor is None:
            continue

        if isinstance(valor, str):
            valor = valor.strip()

            if not valor:
                continue

            if valor.upper() == "DESCONOCIDO":
                continue

        estados_validos = (
            obtener_estados_validos(
                modelo=modelo,
                variable=variable,
            )
        )

        if valor not in estados_validos:
            evidencias_descartadas.append(
                {
                    "variable": variable,
                    "valor": valor,
                    "motivo": (
                        "Estado no reconocido "
                        "por el modelo."
                    ),
                    "estados_validos": (
                        estados_validos
                    ),
                }
            )

            continue

        evidencias_validas[
            variable
        ] = valor

    return (
        evidencias_validas,
        evidencias_descartadas,
    )


def obtener_probabilidades_objetivo(
    resultado_inferencia,
    objetivo: str,
) -> dict:
    """
    Convierte el resultado de pgmpy
    en un diccionario de probabilidades.
    """

    estados = (
        resultado_inferencia
        .state_names[objetivo]
    )

    probabilidades = {}

    for indice, estado in enumerate(estados):
        probabilidades[
            str(estado)
        ] = float(
            resultado_inferencia.values[
                indice
            ]
        )

    if "1" not in probabilidades:
        raise ValueError(
            f"No se encontró el estado "
            f"positivo 1 para {objetivo}."
        )

    return probabilidades


def inferir_enfermedad(
    enfermedad: str,
    evidencias: dict,
) -> dict:
    """
    Ejecuta la inferencia bayesiana
    de una enfermedad específica.
    """

    if enfermedad not in CONFIGURACIONES_MODELOS:
        raise ValueError(
            f"Enfermedad no reconocida: "
            f"{enfermedad}"
        )

    modelo = cargar_modelo(
        enfermedad
    )

    configuracion = cargar_archivo_json(
        obtener_ruta_configuracion(
            enfermedad
        )
    )

    metricas = cargar_archivo_json(
        obtener_ruta_metricas(
            enfermedad
        )
    )

    objetivo = configuracion.get(
        "objetivo",
        CONFIGURACIONES_MODELOS[
            enfermedad
        ]["objetivo"],
    )

    (
        evidencias_validas,
        evidencias_descartadas,
    ) = normalizar_evidencias(
        modelo=modelo,
        evidencias=evidencias,
        objetivo=objetivo,
    )

    motor_inferencia = (
        _obtener_motor_inferencia_cacheado(enfermedad)
    )

    resultado = motor_inferencia.query(
        variables=[objetivo],
        evidence=evidencias_validas,
        show_progress=False,
    )

    probabilidades = (
        obtener_probabilidades_objetivo(
            resultado_inferencia=resultado,
            objetivo=objetivo,
        )
    )

    probabilidad_positiva = float(
        probabilidades["1"]
    )

    probabilidad_negativa = float(
        probabilidades.get(
            "0",
            1 - probabilidad_positiva,
        )
    )

    umbral_experimental = (
        obtener_umbral_experimental(
            enfermedad
        )
    )

    comparacion_umbrales = cargar_archivo_json(
        obtener_ruta_comparacion_umbrales(
            enfermedad
        )
    )
    f1_mejor_umbral = comparacion_umbrales.get(
        "mejor_umbral_por_f1",
        {},
    ).get("f1_score")

    senal_positiva = bool(
        probabilidad_positiva
        >= umbral_experimental
    )

    advertencias_modelo: list[str] = []
    if any(
        item.get("variable") == "temperatura_cat"
        and "38.0" in str(item.get("motivo", ""))
        for item in evidencias_descartadas
    ):
        advertencias_modelo.append(
            "La temperatura > 38.0 °C se convirtió a DESCONOCIDO porque el modelo "
            "de neumonía v1.0.0 no fue entrenado con esa categoría (requiere reentrenamiento posterior)."
        )

    advertencia_calibracion: str | None = None
    if (
        enfermedad == "asma"
        and round(umbral_experimental, 4) == 0.05
        and (
            f1_mejor_umbral == 0
            or metricas.get("f1_score") == 0
        )
    ):
        advertencia_calibracion = (
            "Umbral experimental (5 %) con calibración limitada "
            "(F1 de referencia = 0.000 en la cohorte de prueba). "
            "Interpretar cualquier señal positiva con cautela clínica."
        )
        advertencias_modelo.append(advertencia_calibracion)

    resultado_modelo = {
        "enfermedad": enfermedad,
        "nombre_modelo": configuracion.get(
            "nombre",
            CONFIGURACIONES_MODELOS[
                enfermedad
            ]["nombre"],
        ),
        "version": configuracion.get(
            "version",
            "1.0.0",
        ),
        "estado_modelo": configuracion.get(
            "estado",
            "CANDIDATO",
        ),
        "objetivo": objetivo,
        "probabilidades": {
            "ausencia": round(
                probabilidad_negativa,
                6,
            ),
            "presencia": round(
                probabilidad_positiva,
                6,
            ),
        },
        "probabilidad_porcentaje": round(
            probabilidad_positiva * 100,
            2,
        ),
        "umbral_experimental": round(
            umbral_experimental,
            4,
        ),
        "senal_probabilistica_positiva": (
            senal_positiva
        ),
        "cantidad_evidencias_utilizadas": (
            len(evidencias_validas)
        ),
        "evidencias_utilizadas": (
            evidencias_validas
        ),
        "evidencias_descartadas": (
            evidencias_descartadas
        ),
        "metricas_referencia": {
            "roc_auc": metricas.get(
                "roc_auc"
            ),
            "brier_score": metricas.get(
                "brier_score"
            ),
            "f1_score": f1_mejor_umbral if f1_mejor_umbral is not None else metricas.get("f1_score"),
            "casos_prueba": metricas.get(
                "casos_prueba"
            ),
            "positivos_reales": metricas.get(
                "positivos_reales"
            ),
        },
    }

    if advertencia_calibracion:
        resultado_modelo["advertencia_calibracion"] = advertencia_calibracion
    if advertencias_modelo:
        resultado_modelo["advertencias_tecnicas"] = advertencias_modelo

    return resultado_modelo


def inferir_todas_las_enfermedades(
    evidencias: dict,
) -> dict:
    """
    Ejecuta el mismo caso contra los cuatro
    modelos bayesianos respiratorios.

    Devuelve cuatro probabilidades
    independientes.
    """

    resultados = {}
    advertencias_tecnicas: list[str] = []

    for enfermedad in (
        CONFIGURACIONES_MODELOS.keys()
    ):
        resultado_enfermedad = inferir_enfermedad(
            enfermedad=enfermedad,
            evidencias=evidencias,
        )
        resultados[enfermedad] = resultado_enfermedad
        for adv in resultado_enfermedad.get("advertencias_tecnicas", []):
            if adv not in advertencias_tecnicas:
                advertencias_tecnicas.append(adv)

    ranking = sorted(
        [
            {
                "enfermedad": enfermedad,
                "probabilidad_porcentaje": (
                    resultado[
                        "probabilidad_porcentaje"
                    ]
                ),
                "senal_probabilistica_positiva": (
                    resultado[
                        "senal_probabilistica_positiva"
                    ]
                ),
            }
            for enfermedad, resultado
            in resultados.items()
        ],
        key=lambda elemento: elemento[
            "probabilidad_porcentaje"
        ],
        reverse=True,
    )

    respuesta = {
        "sistema": (
            "ProSys Respiratorio"
        ),
        "version": "1.0.0",
        "tipo_resultado": (
            "Probabilidades independientes "
            "multi-etiqueta"
        ),
        "resultados": resultados,
        "ranking_probabilistico": ranking,
        "cantidad_modelos_evaluados": len(
            resultados
        ),
        "advertencia": (
            "Resultados probabilísticos de "
            "modelos experimentales en estado "
            "CANDIDATO. No constituyen un "
            "diagnóstico médico ni reemplazan "
            "la evaluación de un profesional."
        ),
    }

    if advertencias_tecnicas:
        respuesta["advertencias_tecnicas"] = advertencias_tecnicas

    return respuesta


def inferir_neumonia(
    evidencias: dict,
) -> dict:
    """
    Mantiene compatibilidad con el código
    anterior específico de neumonía.
    """

    return inferir_enfermedad(
        enfermedad="neumonia",
        evidencias=evidencias,
    )


if __name__ == "__main__":
    print(
        "Prueba de inferencia respiratoria "
        "multi-etiqueta"
    )

    print(
        "================================"
    )

    caso_prueba = {
        "grupo_edad": "65+",
        "sexo_cat": "M",
        "tos_cat": "SI",
        "disnea_cat": "SI",
        "fiebre_cat": "SI",
        "dolor_toracico_cat": "NO",
        "hipoxia_motivo_cat": "SI",
        "temperatura_cat": "36.1-38.0",
        "rr_cat": ">=25",
        "spo2_cat": "<=91",
        "fc_cat": "91-110",
        "ant_neumonia": "NO",
        "ant_insuficiencia_respiratoria": (
            "NO"
        ),
        "ant_epoc": "SI",
        "ant_asma": "NO",
    }

    respuesta = (
        inferir_todas_las_enfermedades(
            evidencias=caso_prueba
        )
    )

    print(
        json.dumps(
            respuesta,
            indent=4,
            ensure_ascii=False,
        )
    )