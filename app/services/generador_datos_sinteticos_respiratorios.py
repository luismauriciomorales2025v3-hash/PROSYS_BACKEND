import gzip
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from app.services.arquitectura_modelos_bayesianos import RUTA_RAIZ_BACKEND
from app.services.integracion_datos_clinicos import (
    COLUMNAS_PII_PROHIBIDAS,
    _escritura_atomica_json,
)

VERSION_GENERADOR_SINTETICO = "1.0.0"
SEMILLA_DEFECTO = 42
REGISTROS_POR_MODELO_DEFECTO = 20_000

RUTA_DATASETS_SINTETICOS_DEFECTO = (
    RUTA_RAIZ_BACKEND / "app" / "datasets" / "sinteticos" / "respiratorios"
)
RUTA_MODELOS_SINTETICOS_DEFECTO = (
    RUTA_RAIZ_BACKEND / "app" / "modelos_bayesianos_sinteticos"
)
RUTA_DICCIONARIO_SINTETICO_V1 = (
    RUTA_MODELOS_SINTETICOS_DEFECTO / "diccionario_sintetico_respiratorio_v1.json"
)

MIN_PROB_GENERACION = 0.01
MAX_PROB_GENERACION = 0.99

METADATOS_SINTETICOS_OBLIGATORIOS: dict[str, Any] = {
    "estado": "EXPERIMENTAL_EN_MEJORA",
    "origen_datos": "SINTETICO",
    "uso_clinico": False,
    "solo_administrador": True,
    "permite_simulacion": True,
    "ranking_clinico": False,
    "validacion_clinica": False,
}

ETIQUETAS_ADMINISTRATIVAS_SINTETICAS: tuple[str, ...] = (
    "EXPERIMENTAL EN MEJORA",
    "Entrenamiento sintético",
    "Sin validación clínica",
    "Solo administrador",
    "Simulación habilitada",
    "No incluido en diagnóstico clínico",
)

MODELOS_SINTETICOS_DOCE: tuple[str, ...] = (
    "bronquitis_aguda",
    "laringitis_aguda",
    "covid_19",
    "cancer_pulmon",
    "fibrosis_pulmonar",
    "influenza",
    "bronquiectasias",
    "tuberculosis_pulmonar",
    "derrame_pleural",
    "embolia_pulmonar",
    "sdra",
    "paro_respiratorio",
)

ESPECIFICACIONES_MODELOS_SINTETICOS: dict[str, dict[str, Any]] = {
    "bronquitis_aguda": {
        "nombre": "Bronquitis aguda (Sintético)",
        "objetivo": "dx_bronquitis_aguda",
        "regla_cie10": "J20",
        "prevalencia_objetivo": 0.24,
        "prefijo_id": "BRQ",
        "predictores": (
            "grupo_edad",
            "tos_cat",
            "tipo_tos_cat",
            "duracion_sintomas_cat",
            "esputo_cat",
            "fiebre_cat",
            "temperatura_cat",
            "rr_cat",
            "spo2_cat",
            "sibilancias_cat",
            "dolor_toracico_cat",
            "tabaquismo_cat",
        ),
        "reglas_generacion": [
            "Tabaquismo eleva riesgo de tos persistente, esputo y sibilancias tanto en positivos como en imitadores.",
            "Fiebre controla desplazamiento térmico hacia 37.6-38.4 °C o >=38.5 °C con ruido estocástico.",
            "SpO2 reducida aumenta la probabilidad de taquipnea (rr_cat) y molestia torácica.",
            "Presencia de imitadores virales/asma (~28 %) evita separación determinista.",
        ],
    },
    "laringitis_aguda": {
        "nombre": "Laringitis aguda (Sintético)",
        "objetivo": "dx_laringitis_aguda",
        "regla_cie10": "J04.0",
        "prevalencia_objetivo": 0.20,
        "prefijo_id": "LAR",
        "predictores": (
            "grupo_edad",
            "disfonia_cat",
            "odinofagia_cat",
            "tos_seca_cat",
            "estridor_cat",
            "fiebre_cat",
            "temperatura_cat",
            "duracion_sintomas_cat",
            "infeccion_respiratoria_previa_cat",
        ),
        "reglas_generacion": [
            "Edad pediátrica y adulto joven modulan estridor (mayor en 0-17) y disfonía.",
            "Infección respiratoria previa reciente aumenta disfonía, odinofagia y tos seca en positivos y faringitis imitadoras.",
            "Fiebre gobierna temperatura_cat sin determinismo perfecto.",
        ],
    },
    "covid_19": {
        "nombre": "COVID-19 (Sintético)",
        "objetivo": "dx_covid_19",
        "regla_cie10": "U07.1",
        "prevalencia_objetivo": 0.22,
        "prefijo_id": "COV",
        "predictores": (
            "grupo_edad",
            "fiebre_cat",
            "tos_cat",
            "disnea_cat",
            "fatiga_cat",
            "mialgias_cat",
            "perdida_olfato_gusto_cat",
            "spo2_cat",
            "rr_cat",
            "contacto_covid_cat",
            "prueba_covid_cat",
            "vacunacion_covid_cat",
        ),
        "reglas_generacion": [
            "Comparte síntomas virales sistémicos con influenza (fiebre, tos, mialgias, fatiga) diferenciándose en anosmia/disgeusia y compromiso de SpO2.",
            "Vacunación completa atenúa gravedad, hipoxemia y disnea; contacto estrecho eleva probabilidad de realizar prueba.",
            "prueba_covid_cat incluye NO_REALIZADA (~52 %) y sensibilidad/especificidad imperfectas.",
        ],
    },
    "cancer_pulmon": {
        "nombre": "Cáncer de pulmón (Sintético)",
        "objetivo": "dx_cancer_pulmon",
        "regla_cie10": "C34",
        "prevalencia_objetivo": 0.15,
        "prefijo_id": "CAP",
        "predictores": (
            "grupo_edad",
            "sexo_cat",
            "tabaquismo_cat",
            "paquetes_anio_cat",
            "tos_persistente_cat",
            "hemoptisis_cat",
            "perdida_peso_cat",
            "dolor_toracico_cat",
            "disnea_cat",
            "imagen_pulmon_cat",
            "antecedente_cancer_cat",
            "exposicion_ocupacional_cat",
        ),
        "reglas_generacion": [
            "Edad >=60, tabaquismo activo/exfumador y paquetes-año elevados incrementan progresivamente el riesgo basal.",
            "Exposición ocupacional y antecedente de cáncer suman riesgo y síntomas crónicos (tos persistente, disnea, dolor torácico).",
            "Hemoptisis y pérdida de peso aumentan solicitud de imagen pulmonar, incluyendo hallazgos indeterminados y NO_REALIZADA.",
        ],
    },
    "fibrosis_pulmonar": {
        "nombre": "Fibrosis pulmonar (Sintético)",
        "objetivo": "dx_fibrosis_pulmonar",
        "regla_cie10": "J84.1",
        "prevalencia_objetivo": 0.16,
        "prefijo_id": "FIB",
        "predictores": (
            "grupo_edad",
            "disnea_cronica_cat",
            "tos_seca_cat",
            "crepitantes_cat",
            "hipocratismo_digital_cat",
            "spo2_cat",
            "exposicion_ocupacional_cat",
            "patron_espirometrico_cat",
            "capacidad_vital_cat",
            "tcar_cat",
            "antecedente_autoinmune_cat",
        ),
        "reglas_generacion": [
            "Edad avanzada, antecedente autoinmune y exposición ocupacional modulan el riesgo basal.",
            "Patrón espirométrico restrictivo se correlaciona con reducción de capacidad vital forzada (CVF) y SpO2 baja.",
            "TCAR incluye NO_REALIZADA (~50 %) y patrón indeterminado/fibrosis compartible con otras EPI.",
        ],
    },
    "influenza": {
        "nombre": "Influenza (Sintético)",
        "objetivo": "dx_influenza",
        "regla_cie10": "J09-J11",
        "prevalencia_objetivo": 0.22,
        "prefijo_id": "INF",
        "predictores": (
            "grupo_edad",
            "inicio_subito_cat",
            "fiebre_cat",
            "tos_cat",
            "odinofagia_cat",
            "mialgias_cat",
            "cefalea_cat",
            "fatiga_cat",
            "temperatura_cat",
            "contacto_influenza_cat",
            "prueba_influenza_cat",
            "vacunacion_influenza_cat",
        ),
        "reglas_generacion": [
            "Comparte cuadro febril/respiratorio con COVID-19 e infecciones estacionales, destacando inicio súbito, mialgias y cefalea.",
            "Vacunación estacional reduce riesgo de infección e intensidad térmica; fiebre modula temperatura_cat.",
            "prueba_influenza_cat incluye proporción significativa de NO_REALIZADA y falsos negativos.",
        ],
    },
    "bronquiectasias": {
        "nombre": "Bronquiectasias (Sintético)",
        "objetivo": "dx_bronquiectasias",
        "regla_cie10": "J47",
        "prevalencia_objetivo": 0.16,
        "prefijo_id": "BRX",
        "predictores": (
            "grupo_edad",
            "tos_cronica_cat",
            "esputo_purulento_cat",
            "hemoptisis_cat",
            "infecciones_recurrentes_cat",
            "disnea_cat",
            "crepitantes_cat",
            "spo2_cat",
            "tac_bronquiectasias_cat",
            "antecedente_tuberculosis_cat",
        ),
        "reglas_generacion": [
            "Antecedente de tuberculosis e infecciones respiratorias recurrentes aumentan tanto la enfermedad como secuelas pulmonares imitadoras.",
            "Tos crónica, esputo purulento y crepitantes basales se correlacionan con deterioro de SpO2 y disnea.",
            "TAC de tórax incluye NO_REALIZADA (~55 %) y casos falsos negativos/positivos.",
        ],
    },
    "tuberculosis_pulmonar": {
        "nombre": "Tuberculosis pulmonar (Sintético)",
        "objetivo": "dx_tuberculosis_pulmonar",
        "regla_cie10": "A15-A16",
        "prevalencia_objetivo": 0.16,
        "prefijo_id": "TBC",
        "predictores": (
            "grupo_edad",
            "tos_mayor_2_semanas_cat",
            "hemoptisis_cat",
            "fiebre_cat",
            "sudoracion_nocturna_cat",
            "perdida_peso_cat",
            "contacto_tuberculosis_cat",
            "inmunosupresion_cat",
            "baciloscopia_cat",
            "genexpert_cat",
            "radiografia_tuberculosis_cat",
        ),
        "reglas_generacion": [
            "Contacto estrecho e inmunosupresión modulan la susceptibilidad y presentación cavitaria/atípica.",
            "Tos >2 semanas, pérdida de peso y sudoración nocturna aumentan probabilidad conjunta e impulsan estudio microbiológico.",
            "Baciloscopia y GeneXpert incluyen NO_REALIZADA y sensibilidad menor en inmunosuprimidos/paucibacilares.",
        ],
    },
    "derrame_pleural": {
        "nombre": "Derrame pleural (Sintético)",
        "objetivo": "dx_derrame_pleural",
        "regla_cie10": "J90",
        "prevalencia_objetivo": 0.18,
        "prefijo_id": "DER",
        "predictores": (
            "grupo_edad",
            "disnea_cat",
            "dolor_pleuritico_cat",
            "tos_cat",
            "matidez_cat",
            "disminucion_murmullo_cat",
            "spo2_cat",
            "radiografia_derrame_cat",
            "ecografia_pleural_cat",
            "liquido_pleural_cat",
            "antecedente_cardiaco_cat",
        ),
        "reglas_generacion": [
            "Matidez a la percusión y disminución del murmullo vesicular covarián según cuantía del derrame.",
            "Antecedente cardíaco incrementa derrames trasudativos; infecciones/pleuritis incrementan exudativos.",
            "Ecografía pleural y estudio de líquido pleural presentan NO_REALIZADO frecuente y solapamiento con congestión o atelectasia.",
        ],
    },
    "embolia_pulmonar": {
        "nombre": "Embolia pulmonar (Sintético)",
        "objetivo": "dx_embolia_pulmonar",
        "regla_cie10": "I26",
        "prevalencia_objetivo": 0.16,
        "prefijo_id": "TEP",
        "predictores": (
            "grupo_edad",
            "disnea_subita_cat",
            "dolor_pleuritico_cat",
            "fc_cat",
            "spo2_cat",
            "hemoptisis_cat",
            "signos_tvp_cat",
            "inmovilizacion_cat",
            "cirugia_reciente_cat",
            "cancer_activo_cat",
            "antecedente_tromboembolico_cat",
            "wells_cat",
            "dimero_d_cat",
            "angiotomografia_cat",
        ),
        "reglas_generacion": [
            "Cirugía reciente e edad avanzada aumentan inmovilización; signos TVP, inmovilización, cirugía, cáncer y taquicardia determinan probabilísticamente wells_cat.",
            "Dímero D se eleva tanto por embolia como por cirugía reciente, cáncer activo o sepsis imitadora.",
            "Angiotomografía pulmonar presenta NO_REALIZADA (~60 %) en bajas sospechas y tasa acotada de falsos resultados.",
        ],
    },
    "sdra": {
        "nombre": "SDRA (Sintético)",
        "objetivo": "dx_sdra",
        "regla_cie10": "J80",
        "prevalencia_objetivo": 0.18,
        "prefijo_id": "SDR",
        "predictores": (
            "grupo_edad",
            "inicio_menor_7_dias_cat",
            "sepsis_neumonia_aspiracion_cat",
            "rr_cat",
            "spo2_cat",
            "pao2_cat",
            "fio2_cat",
            "relacion_pao2_fio2_cat",
            "peep_cat",
            "opacidades_bilaterales_cat",
            "edema_no_cardiogenico_cat",
            "ventilacion_cat",
        ),
        "reglas_generacion": [
            "Coherencia fisiológica explícita entre pao2_cat, fio2_cat y relacion_pao2_fio2_cat con variabilidad de medición.",
            "SpO2 baja se asocia a PaO2 reducida, FiO2 elevada, PEEP >=5, taquipnea y ventilación mecánica.",
            "Imitadores de edema cardiogénico / neumonía bilateral producen consolidaciones sin cumplir todos los criterios de Berlín.",
        ],
    },
    "paro_respiratorio": {
        "nombre": "Paro respiratorio (Sintético)",
        "objetivo": "dx_paro_respiratorio",
        "regla_cie10": "R09.2",
        "prevalencia_objetivo": 0.15,
        "prefijo_id": "PAR",
        "predictores": (
            "grupo_edad",
            "apnea_cat",
            "rr_cat",
            "spo2_cat",
            "fc_cat",
            "nivel_conciencia_cat",
            "cianosis_cat",
            "pulso_cat",
            "ventilacion_asistida_cat",
            "causa_precipitante_cat",
        ),
        "reglas_generacion": [
            "Coherencia clínica entre apnea_cat, rr_cat (<12 / bradipnea severa o gasping), SpO2 <88 % y cianosis.",
            "Compromiso del nivel de conciencia (estupor/coma) aumenta necesidad de ventilación asistida.",
            "Se incluyen cuadros graves imitadores (depresión respiratoria reversible, hipoxemia severa sin apnea completa) y registro parcial.",
        ],
    },
}


def _meta(
    variable: str,
    nombre_legible: str,
    categoria: str,
    etiqueta_categoria: str,
    descripcion: str,
    estados: list[str],
    unidad: str,
    dependencias: list[str],
    prevalencia_sintetica: dict[str, float],
    fuente_conceptual: str,
    advertencias: str = "Variable sintética categórica; no corresponde a registros reales de pacientes.",
) -> dict[str, Any]:
    return {
        "variable": variable,
        "nombre_legible": nombre_legible,
        "categoria": categoria,
        "etiqueta_categoria": etiqueta_categoria,
        "descripcion": descripcion,
        "estados": list(estados),
        "unidad": unidad,
        "valores_permitidos": list(estados),
        "dependencias": list(dependencias),
        "prevalencia_sintetica": dict(prevalencia_sintetica),
        "fuente_conceptual": fuente_conceptual,
        "advertencias": advertencias,
    }


DICCIONARIO_VARIABLES_SINTETICAS: dict[str, dict[str, Any]] = {
    # Objetivos (12)
    "dx_bronquitis_aguda": _meta(
        "dx_bronquitis_aguda", "Bronquitis aguda (objetivo)", "objetivo", "Objetivo",
        "Etiqueta sintética binaria para bronquitis aguda.", ["0", "1"], "binario (0/1)",
        ["grupo_edad", "tabaquismo_cat"], {"0": 0.76, "1": 0.24}, "CIE-10 J20 sintético",
    ),
    "dx_laringitis_aguda": _meta(
        "dx_laringitis_aguda", "Laringitis aguda (objetivo)", "objetivo", "Objetivo",
        "Etiqueta sintética binaria para laringitis aguda.", ["0", "1"], "binario (0/1)",
        ["grupo_edad", "infeccion_respiratoria_previa_cat"], {"0": 0.80, "1": 0.20}, "CIE-10 J04.0 sintético",
    ),
    "dx_covid_19": _meta(
        "dx_covid_19", "COVID-19 (objetivo)", "objetivo", "Objetivo",
        "Etiqueta sintética binaria para COVID-19.", ["0", "1"], "binario (0/1)",
        ["grupo_edad", "contacto_covid_cat", "vacunacion_covid_cat"], {"0": 0.78, "1": 0.22}, "CIE-10 U07.1 sintético",
    ),
    "dx_cancer_pulmon": _meta(
        "dx_cancer_pulmon", "Cáncer de pulmón (objetivo)", "objetivo", "Objetivo",
        "Etiqueta sintética binaria para cáncer de pulmón.", ["0", "1"], "binario (0/1)",
        ["grupo_edad", "tabaquismo_cat", "paquetes_anio_cat", "antecedente_cancer_cat", "exposicion_ocupacional_cat"],
        {"0": 0.85, "1": 0.15}, "CIE-10 C34 sintético",
    ),
    "dx_fibrosis_pulmonar": _meta(
        "dx_fibrosis_pulmonar", "Fibrosis pulmonar (objetivo)", "objetivo", "Objetivo",
        "Etiqueta sintética binaria para fibrosis pulmonar.", ["0", "1"], "binario (0/1)",
        ["grupo_edad", "exposicion_ocupacional_cat", "antecedente_autoinmune_cat"],
        {"0": 0.84, "1": 0.16}, "CIE-10 J84.1 sintético",
    ),
    "dx_influenza": _meta(
        "dx_influenza", "Influenza (objetivo)", "objetivo", "Objetivo",
        "Etiqueta sintética binaria para influenza estacional.", ["0", "1"], "binario (0/1)",
        ["grupo_edad", "contacto_influenza_cat", "vacunacion_influenza_cat"],
        {"0": 0.78, "1": 0.22}, "CIE-10 J09-J11 sintético",
    ),
    "dx_bronquiectasias": _meta(
        "dx_bronquiectasias", "Bronquiectasias (objetivo)", "objetivo", "Objetivo",
        "Etiqueta sintética binaria para bronquiectasias.", ["0", "1"], "binario (0/1)",
        ["grupo_edad", "antecedente_tuberculosis_cat", "infecciones_recurrentes_cat"],
        {"0": 0.84, "1": 0.16}, "CIE-10 J47 sintético",
    ),
    "dx_tuberculosis_pulmonar": _meta(
        "dx_tuberculosis_pulmonar", "Tuberculosis pulmonar (objetivo)", "objetivo", "Objetivo",
        "Etiqueta sintética binaria para tuberculosis pulmonar.", ["0", "1"], "binario (0/1)",
        ["grupo_edad", "contacto_tuberculosis_cat", "inmunosupresion_cat"],
        {"0": 0.84, "1": 0.16}, "CIE-10 A15-A16 sintético",
    ),
    "dx_derrame_pleural": _meta(
        "dx_derrame_pleural", "Derrame pleural (objetivo)", "objetivo", "Objetivo",
        "Etiqueta sintética binaria para derrame pleural.", ["0", "1"], "binario (0/1)",
        ["grupo_edad", "antecedente_cardiaco_cat"], {"0": 0.82, "1": 0.18}, "CIE-10 J90 sintético",
    ),
    "dx_embolia_pulmonar": _meta(
        "dx_embolia_pulmonar", "Embolia pulmonar (objetivo)", "objetivo", "Objetivo",
        "Etiqueta sintética binaria para embolia pulmonar.", ["0", "1"], "binario (0/1)",
        ["grupo_edad", "inmovilizacion_cat", "cirugia_reciente_cat", "cancer_activo_cat", "antecedente_tromboembolico_cat"],
        {"0": 0.84, "1": 0.16}, "CIE-10 I26 sintético",
    ),
    "dx_sdra": _meta(
        "dx_sdra", "SDRA (objetivo)", "objetivo", "Objetivo",
        "Etiqueta sintética binaria para síndrome de dificultad respiratoria aguda.", ["0", "1"], "binario (0/1)",
        ["grupo_edad", "sepsis_neumonia_aspiracion_cat", "inicio_menor_7_dias_cat"],
        {"0": 0.82, "1": 0.18}, "CIE-10 J80 / Criterios de Berlín sintético",
    ),
    "dx_paro_respiratorio": _meta(
        "dx_paro_respiratorio", "Paro respiratorio (objetivo)", "objetivo", "Objetivo",
        "Etiqueta sintética binaria para paro respiratorio.", ["0", "1"], "binario (0/1)",
        ["grupo_edad", "causa_precipitante_cat"], {"0": 0.85, "1": 0.15}, "CIE-10 R09.2 sintético",
    ),

    # Demográficas y exposiciones
    "grupo_edad": _meta(
        "grupo_edad", "Grupo de edad", "demografica", "Demográfica",
        "Tramo etario discretizado sin almacenar edad exacta.",
        ["0-17", "18-39", "40-59", "60-74", "75+"], "años (categoría)", [],
        {"0-17": 0.10, "18-39": 0.25, "40-59": 0.28, "60-74": 0.22, "75+": 0.15},
        "Estratificación demográfica clínica estándar",
    ),
    "sexo_cat": _meta(
        "sexo_cat", "Sexo registrado", "demografica", "Demográfica",
        "Sexo biológico categórico.", ["F", "M"], "categoría", [],
        {"F": 0.48, "M": 0.52}, "Codificación demográfica clínica",
    ),
    "tabaquismo_cat": _meta(
        "tabaquismo_cat", "Tabaquismo", "antecedente", "Antecedente",
        "Condición de consumo de tabaco.", ["NUNCA", "EXFUMADOR", "ACTIVO"], "categoría", ["grupo_edad", "sexo_cat"],
        {"NUNCA": 0.52, "EXFUMADOR": 0.26, "ACTIVO": 0.22}, "Historia clínica neumológica",
    ),
    "paquetes_anio_cat": _meta(
        "paquetes_anio_cat", "Carga tabáquica (paquetes-año)", "antecedente", "Antecedente",
        "Exposición acumulada estimada a tabaco.", ["0", "1-19", "20-39", ">=40"], "paquetes-año (categoría)", ["tabaquismo_cat", "grupo_edad"],
        {"0": 0.52, "1-19": 0.22, "20-39": 0.16, ">=40": 0.10}, "Cribado oncológico torácico",
    ),
    "exposicion_ocupacional_cat": _meta(
        "exposicion_ocupacional_cat", "Exposición ocupacional inhalatoria", "antecedente", "Antecedente",
        "Exposición crónica a sílice, asbesto, humos o polvos minerales/orgánicos.", ["NO", "SI"], "binario (SI/NO)", ["grupo_edad"],
        {"NO": 0.78, "SI": 0.22}, "Anamnesis ocupacional neumológica",
    ),

    # Síntomas
    "tos_cat": _meta(
        "tos_cat", "Tos", "sintoma", "Síntoma",
        "Presencia de tos al momento de la evaluación.", ["NO", "SI"], "binario (SI/NO)", ["dx_*", "tabaquismo_cat"],
        {"NO": 0.42, "SI": 0.58}, "Semiología respiratoria",
    ),
    "tipo_tos_cat": _meta(
        "tipo_tos_cat", "Tipo de tos", "sintoma", "Síntoma",
        "Características de la tos según secreción asociada.", ["AUSENTE", "SECA", "PRODUCTIVA"], "categoría", ["tos_cat", "esputo_cat"],
        {"AUSENTE": 0.38, "SECA": 0.34, "PRODUCTIVA": 0.28}, "Semiología respiratoria",
    ),
    "tos_seca_cat": _meta(
        "tos_seca_cat", "Tos seca no productiva", "sintoma", "Síntoma",
        "Tos irritativa sin expectoración significativa.", ["NO", "SI"], "binario (SI/NO)", ["dx_*"],
        {"NO": 0.48, "SI": 0.52}, "Semiología respiratoria",
    ),
    "tos_persistente_cat": _meta(
        "tos_persistente_cat", "Tos persistente", "sintoma", "Síntoma",
        "Tos mantenida >=3 semanas.", ["NO", "SI"], "binario (SI/NO)", ["dx_cancer_pulmon", "tabaquismo_cat"],
        {"NO": 0.65, "SI": 0.35}, "Guías clínicas respiratorias",
    ),
    "tos_cronica_cat": _meta(
        "tos_cronica_cat", "Tos crónica (>=8 semanas)", "sintoma", "Síntoma",
        "Tos habitual de curso crónico.", ["NO", "SI"], "binario (SI/NO)", ["dx_bronquiectasias"],
        {"NO": 0.62, "SI": 0.38}, "Consenso de tos crónica",
    ),
    "tos_mayor_2_semanas_cat": _meta(
        "tos_mayor_2_semanas_cat", "Tos >=2 semanas", "sintoma", "Síntoma",
        "Síntoma respiratorio sintomático para cribado de tuberculosis.", ["NO", "SI"], "binario (SI/NO)", ["dx_tuberculosis_pulmonar"],
        {"NO": 0.62, "SI": 0.38}, "Cribado de sintomático respiratorio",
    ),
    "duracion_sintomas_cat": _meta(
        "duracion_sintomas_cat", "Duración de síntomas", "sintoma", "Síntoma",
        "Tiempo de evolución desde el inicio de síntomas agudos.", ["<3_DIAS", "3-7_DIAS", "8-21_DIAS", ">21_DIAS"], "días (categoría)", ["dx_*"],
        {"<3_DIAS": 0.28, "3-7_DIAS": 0.38, "8-21_DIAS": 0.24, ">21_DIAS": 0.10}, "Historia clínica de urgencias",
    ),
    "esputo_cat": _meta(
        "esputo_cat", "Expectoración / esputo", "sintoma", "Síntoma",
        "Característica macroscópica de secreción bronquial.", ["AUSENTE", "MUCOSO", "PURULENTO"], "categoría", ["tos_cat", "dx_bronquitis_aguda"],
        {"AUSENTE": 0.45, "MUCOSO": 0.35, "PURULENTO": 0.20}, "Semiología bronquial",
    ),
    "esputo_purulento_cat": _meta(
        "esputo_purulento_cat", "Esputo mucopurulento diario", "sintoma", "Síntoma",
        "Expectoración purulenta abundante o recurrente.", ["NO", "SI"], "binario (SI/NO)", ["dx_bronquiectasias", "tos_cronica_cat"],
        {"NO": 0.66, "SI": 0.34}, "Valoración clínica bronquiectasias",
    ),
    "disnea_cat": _meta(
        "disnea_cat", "Disnea", "sintoma", "Síntoma",
        "Dificultad respiratoria referida.", ["NO", "LEVE", "MODERADA_SEVERA"], "categoría", ["spo2_cat", "dx_*"],
        {"NO": 0.48, "LEVE": 0.28, "MODERADA_SEVERA": 0.24}, "Escala clínica funcional respiratoria",
    ),
    "disnea_cronica_cat": _meta(
        "disnea_cronica_cat", "Disnea progresiva crónica", "sintoma", "Síntoma",
        "Disnea de esfuerzo de evolución crónica.", ["NO", "SI"], "binario (SI/NO)", ["dx_fibrosis_pulmonar", "spo2_cat"],
        {"NO": 0.56, "SI": 0.44}, "Neumología intersticial",
    ),
    "disnea_subita_cat": _meta(
        "disnea_subita_cat", "Disnea de inicio súbito", "sintoma", "Síntoma",
        "Dificultad respiratoria de instauración aguda/brusca.", ["NO", "SI"], "binario (SI/NO)", ["dx_embolia_pulmonar", "spo2_cat"],
        {"NO": 0.64, "SI": 0.36}, "Evaluación de TEP agudo",
    ),
    "fiebre_cat": _meta(
        "fiebre_cat", "Fiebre", "sintoma", "Síntoma",
        "Fiebre referida u objetivada.", ["NO", "SI"], "binario (SI/NO)", ["dx_*"],
        {"NO": 0.50, "SI": 0.50}, "Signo/síntoma febril respiratorio",
    ),
    "sibilancias_cat": _meta(
        "sibilancias_cat", "Sibilancias", "sintoma", "Síntoma",
        "Sibilancias audibles a la auscultación o percibidas.", ["NO", "SI"], "binario (SI/NO)", ["dx_bronquitis_aguda", "tabaquismo_cat"],
        {"NO": 0.68, "SI": 0.32}, "Exploración física respiratoria",
    ),
    "dolor_toracico_cat": _meta(
        "dolor_toracico_cat", "Dolor torácico", "sintoma", "Síntoma",
        "Dolor o malestar torácico asociado.", ["NO", "SI"], "binario (SI/NO)", ["dx_*", "tos_cat"],
        {"NO": 0.68, "SI": 0.32}, "Anamnesis torácica",
    ),
    "dolor_pleuritico_cat": _meta(
        "dolor_pleuritico_cat", "Dolor pleurítico", "sintoma", "Síntoma",
        "Dolor torácico punzante que empeora con la inspiración o tos.", ["NO", "SI"], "binario (SI/NO)", ["dx_*"],
        {"NO": 0.68, "SI": 0.32}, "Semiología pleural",
    ),
    "disfonia_cat": _meta(
        "disfonia_cat", "Disfonía / ronquera", "sintoma", "Síntoma",
        "Alteración aguda del tono o calidad vocal.", ["NO", "SI"], "binario (SI/NO)", ["dx_laringitis_aguda"],
        {"NO": 0.56, "SI": 0.44}, "Semiología laríngea",
    ),
    "odinofagia_cat": _meta(
        "odinofagia_cat", "Odinofagia (dolor de garganta)", "sintoma", "Síntoma",
        "Dolor faríngeo al deglutir.", ["NO", "SI"], "binario (SI/NO)", ["dx_*"],
        {"NO": 0.56, "SI": 0.44}, "Semiología vía aérea superior",
    ),
    "estridor_cat": _meta(
        "estridor_cat", "Estridor laríngeo", "sintoma", "Síntoma",
        "Ruido inspiratorio agudo por obstrucción laríngea.", ["NO", "SI"], "binario (SI/NO)", ["dx_laringitis_aguda", "grupo_edad"],
        {"NO": 0.88, "SI": 0.12}, "Evaluación vía aérea superior",
    ),
    "fatiga_cat": _meta(
        "fatiga_cat", "Fatiga / malestar general", "sintoma", "Síntoma",
        "Astenia o decaimiento físico.", ["NO", "SI"], "binario (SI/NO)", ["dx_*", "fiebre_cat"],
        {"NO": 0.44, "SI": 0.56}, "Síntoma sistémico viral",
    ),
    "mialgias_cat": _meta(
        "mialgias_cat", "Mialgias", "sintoma", "Síntoma",
        "Dolor muscular generalizado.", ["NO", "SI"], "binario (SI/NO)", ["dx_*", "fiebre_cat"],
        {"NO": 0.54, "SI": 0.46}, "Cuadro viral sistémico",
    ),
    "cefalea_cat": _meta(
        "cefalea_cat", "Cefalea", "sintoma", "Síntoma",
        "Dolor de cabeza asociado al episodio.", ["NO", "SI"], "binario (SI/NO)", ["dx_influenza", "fiebre_cat"],
        {"NO": 0.58, "SI": 0.42}, "Semiología general",
    ),
    "inicio_subito_cat": _meta(
        "inicio_subito_cat", "Inicio súbito (<24 horas)", "sintoma", "Síntoma",
        "Instalación brusca del síndrome febril respiratorio.", ["NO", "SI"], "binario (SI/NO)", ["dx_influenza"],
        {"NO": 0.52, "SI": 0.48}, "Diferenciación viral aguda",
    ),
    "perdida_olfato_gusto_cat": _meta(
        "perdida_olfato_gusto_cat", "Anosmia o disgeusia", "sintoma", "Síntoma",
        "Pérdida o alteración reciente del olfato o gusto.", ["NO", "SI"], "binario (SI/NO)", ["dx_covid_19"],
        {"NO": 0.84, "SI": 0.16}, "Cribado clínico COVID-19",
    ),
    "hemoptisis_cat": _meta(
        "hemoptisis_cat", "Hemoptisis", "sintoma", "Síntoma",
        "Expectoración con sangre o estrías hemáticas.", ["NO", "SI"], "binario (SI/NO)", ["dx_*"],
        {"NO": 0.84, "SI": 0.16}, "Signo de alarma respiratoria",
    ),
    "perdida_peso_cat": _meta(
        "perdida_peso_cat", "Pérdida de peso no intencionada", "sintoma", "Síntoma",
        "Descenso ponderal significativo (>=5 %).", ["NO", "SI"], "binario (SI/NO)", ["dx_*"],
        {"NO": 0.78, "SI": 0.22}, "Evaluación constitucional",
    ),
    "sudoracion_nocturna_cat": _meta(
        "sudoracion_nocturna_cat", "Sudoración nocturna", "sintoma", "Síntoma",
        "Diaforesis nocturna recurrente.", ["NO", "SI"], "binario (SI/NO)", ["dx_tuberculosis_pulmonar", "fiebre_cat"],
        {"NO": 0.74, "SI": 0.26}, "Evaluación constitucional infecciosa",
    ),

    # Signos vitales y examen físico
    "temperatura_cat": _meta(
        "temperatura_cat", "Temperatura corporal", "signo_vital", "Signo vital",
        "Temperatura medida discretizada por rangos.", ["<=37.5", "37.6-38.4", ">=38.5"], "°C (categoría)", ["fiebre_cat"],
        {"<=37.5": 0.48, "37.6-38.4": 0.30, ">=38.5": 0.22}, "Signos vitales en triaje",
    ),
    "rr_cat": _meta(
        "rr_cat", "Frecuencia respiratoria", "signo_vital", "Signo vital",
        "Respiraciones por minuto agrupadas.", ["<12", "12-20", "21-24", "25-29", ">=30"], "rpm (categoría)", ["spo2_cat", "dx_*"],
        {"<12": 0.06, "12-20": 0.48, "21-24": 0.24, "25-29": 0.14, ">=30": 0.08}, "Signos vitales en triaje",
    ),
    "spo2_cat": _meta(
        "spo2_cat", "Saturación de oxígeno (SpO2)", "signo_vital", "Signo vital",
        "Oximetría de pulso discretizada.", [">=95", "92-94", "88-91", "<88"], "% (categoría)", ["dx_*", "grupo_edad"],
        {">=95": 0.56, "92-94": 0.22, "88-91": 0.14, "<88": 0.08}, "Oximetría clínica",
    ),
    "fc_cat": _meta(
        "fc_cat", "Frecuencia cardíaca", "signo_vital", "Signo vital",
        "Latidos por minuto categorizados.", ["<50", "50-100", "101-120", ">120"], "lpm (categoría)", ["spo2_cat", "dx_*"],
        {"<50": 0.07, "50-100": 0.58, "101-120": 0.23, ">120": 0.12}, "Signos vitales cardiovasculares",
    ),
    "crepitantes_cat": _meta(
        "crepitantes_cat", "Crepitantes pulmonares", "signo_vital", "Signo vital",
        "Hallazgo auscultatorio pulmonar.", ["NO", "BASALES", "DIFUSOS"], "categoría", ["dx_*"],
        {"NO": 0.60, "BASALES": 0.24, "DIFUSOS": 0.16}, "Auscultación pulmonar",
    ),
    "hipocratismo_digital_cat": _meta(
        "hipocratismo_digital_cat", "Acropaquias / hipocratismo digital", "signo_vital", "Signo vital",
        "Engrosamiento de falanges distales por hipoxemia crónica.", ["NO", "SI"], "binario (SI/NO)", ["dx_fibrosis_pulmonar", "spo2_cat"],
        {"NO": 0.85, "SI": 0.15}, "Examen físico neumológico",
    ),
    "matidez_cat": _meta(
        "matidez_cat", "Matidez a la percusión", "signo_vital", "Signo vital",
        "Disminución de sonoridad torácica en base pulmonar.", ["NO", "SI"], "binario (SI/NO)", ["dx_derrame_pleural"],
        {"NO": 0.72, "SI": 0.28}, "Semiología física pleural",
    ),
    "disminucion_murmullo_cat": _meta(
        "disminucion_murmullo_cat", "Disminución del murmullo vesicular", "signo_vital", "Signo vital",
        "Abolición o reducción localizada de ruidos respiratorios.", ["NO", "SI"], "binario (SI/NO)", ["dx_derrame_pleural", "matidez_cat"],
        {"NO": 0.70, "SI": 0.30}, "Auscultación torácica",
    ),
    "signos_tvp_cat": _meta(
        "signos_tvp_cat", "Signos de trombosis venosa profunda", "signo_vital", "Signo vital",
        "Edema asimétrico o dolor en pantorrilla/muslo.", ["NO", "SI"], "binario (SI/NO)", ["dx_embolia_pulmonar", "inmovilizacion_cat"],
        {"NO": 0.80, "SI": 0.20}, "Exploración vascular periférica",
    ),
    "apnea_cat": _meta(
        "apnea_cat", "Apnea o esfuerzo agónico", "signo_vital", "Signo vital",
        "Ausencia crítica de ventilación espontánea efectiva.", ["NO", "SI"], "binario (SI/NO)", ["dx_paro_respiratorio"],
        {"NO": 0.84, "SI": 0.16}, "Soporte vital avanzado",
    ),
    "nivel_conciencia_cat": _meta(
        "nivel_conciencia_cat", "Nivel de conciencia", "signo_vital", "Signo vital",
        "Estado neurológico clínico simplificado (AVPU).", ["ALERTA", "SOMNOLIENTO", "ESTUPOR_COMA"], "categoría", ["spo2_cat", "apnea_cat"],
        {"ALERTA": 0.64, "SOMNOLIENTO": 0.21, "ESTUPOR_COMA": 0.15}, "Escala AVPU de urgencias",
    ),
    "cianosis_cat": _meta(
        "cianosis_cat", "Cianosis central o periférica", "signo_vital", "Signo vital",
        "Coloración azulada de mucosas/extremidades por desaturación.", ["NO", "SI"], "binario (SI/NO)", ["spo2_cat", "apnea_cat"],
        {"NO": 0.76, "SI": 0.24}, "Inspección clínica de hipoxemia",
    ),
    "pulso_cat": _meta(
        "pulso_cat", "Calidad de pulso central", "signo_vital", "Signo vital",
        "Palpación de pulso arterial central.", ["PRESENTE_REGULAR", "DEBIL_FILIFORME", "AUSENTE_MUY_DEBIL"], "categoría", ["dx_paro_respiratorio", "fc_cat"],
        {"PRESENTE_REGULAR": 0.68, "DEBIL_FILIFORME": 0.22, "AUSENTE_MUY_DEBIL": 0.10}, "Valoración hemodinámica urgente",
    ),

    # Antecedentes y exposiciones clínicas
    "infeccion_respiratoria_previa_cat": _meta(
        "infeccion_respiratoria_previa_cat", "Infección respiratoria alta reciente", "antecedente", "Antecedente",
        "Cuadro viral de vía aérea superior en días previos.", ["NO", "SI"], "binario (SI/NO)", [],
        {"NO": 0.64, "SI": 0.36}, "Historia clínica de episodio",
    ),
    "contacto_covid_cat": _meta(
        "contacto_covid_cat", "Contacto estrecho COVID-19", "antecedente", "Antecedente",
        "Exposición reciente a caso confirmado o sospechoso de SARS-CoV-2.", ["NO", "SI"], "binario (SI/NO)", [],
        {"NO": 0.72, "SI": 0.28}, "Vigilancia epidemiológica",
    ),
    "vacunacion_covid_cat": _meta(
        "vacunacion_covid_cat", "Estado de vacunación COVID-19", "antecedente", "Antecedente",
        "Esquema de inmunización reportado.", ["NO_VACUNADO", "INCOMPLETO", "COMPLETO"], "categoría", ["grupo_edad"],
        {"NO_VACUNADO": 0.24, "INCOMPLETO": 0.26, "COMPLETO": 0.50}, "Registro de inmunización",
    ),
    "antecedente_cancer_cat": _meta(
        "antecedente_cancer_cat", "Antecedente personal o familiar de cáncer", "antecedente", "Antecedente",
        "Historia oncológica previa o en familiar de primer grado.", ["NO", "SI"], "binario (SI/NO)", ["grupo_edad"],
        {"NO": 0.84, "SI": 0.16}, "Antecedentes oncológicos",
    ),
    "antecedente_autoinmune_cat": _meta(
        "antecedente_autoinmune_cat", "Enfermedad autoinmune / tejido conectivo", "antecedente", "Antecedente",
        "Artritis reumatoide, esclerodermia u otras conectivopatías.", ["NO", "SI"], "binario (SI/NO)", [],
        {"NO": 0.84, "SI": 0.16}, "Antecedentes reumatológicos",
    ),
    "contacto_influenza_cat": _meta(
        "contacto_influenza_cat", "Contacto cercano con síndrome gripal", "antecedente", "Antecedente",
        "Exposición reciente en domicilio, escuela o centro laboral.", ["NO", "SI"], "binario (SI/NO)", [],
        {"NO": 0.72, "SI": 0.28}, "Vigilancia estacional",
    ),
    "vacunacion_influenza_cat": _meta(
        "vacunacion_influenza_cat", "Vacunación estacional contra influenza", "antecedente", "Antecedente",
        "Inmunización antigripal en la temporada actual.", ["NO", "SI"], "binario (SI/NO)", ["grupo_edad"],
        {"NO": 0.64, "SI": 0.36}, "Registro de vacunación",
    ),
    "infecciones_recurrentes_cat": _meta(
        "infecciones_recurrentes_cat", "Infecciones broncopulmonares recurrentes", "antecedente", "Antecedente",
        "Dos o más episodios infecciosos respiratorios al año.", ["NO", "SI"], "binario (SI/NO)", ["dx_bronquiectasias"],
        {"NO": 0.70, "SI": 0.30}, "Historia clínica neumológica",
    ),
    "antecedente_tuberculosis_cat": _meta(
        "antecedente_tuberculosis_cat", "Antecedente de tuberculosis pulmonar", "antecedente", "Antecedente",
        "Historia previa de infección tuberculosa tratada.", ["NO", "SI"], "binario (SI/NO)", ["grupo_edad"],
        {"NO": 0.86, "SI": 0.14}, "Antecedentes infecciosos",
    ),
    "contacto_tuberculosis_cat": _meta(
        "contacto_tuberculosis_cat", "Contacto domiciliario/cercano con TB", "antecedente", "Antecedente",
        "Contacto epidemiológico con caso bacilífero.", ["NO", "SI"], "binario (SI/NO)", [],
        {"NO": 0.80, "SI": 0.20}, "Control de tuberculosis",
    ),
    "inmunosupresion_cat": _meta(
        "inmunosupresion_cat", "Inmunosupresión", "antecedente", "Antecedente",
        "VIH, corticoterapia prolongada, quimioterapia o trasplante.", ["NO", "SI"], "binario (SI/NO)", ["grupo_edad"],
        {"NO": 0.84, "SI": 0.16}, "Antecedentes inmunológicos",
    ),
    "antecedente_cardiaco_cat": _meta(
        "antecedente_cardiaco_cat", "Cardiopatía / insuficiencia cardíaca", "antecedente", "Antecedente",
        "Antecedente de falla cardíaca o cardiopatía estructural.", ["NO", "SI"], "binario (SI/NO)", ["grupo_edad"],
        {"NO": 0.72, "SI": 0.28}, "Antecedentes cardiovasculares",
    ),
    "inmovilizacion_cat": _meta(
        "inmovilizacion_cat", "Inmovilización >=3 días", "antecedente", "Antecedente",
        "Reposo en cama prolongado o viaje de larga duración reciente.", ["NO", "SI"], "binario (SI/NO)", ["cirugia_reciente_cat", "grupo_edad"],
        {"NO": 0.76, "SI": 0.24}, "Factores de riesgo tromboembólico",
    ),
    "cirugia_reciente_cat": _meta(
        "cirugia_reciente_cat", "Cirugía mayor en las últimas 4 semanas", "antecedente", "Antecedente",
        "Intervención quirúrgica reciente.", ["NO", "SI"], "binario (SI/NO)", ["grupo_edad"],
        {"NO": 0.84, "SI": 0.16}, "Criterios de Wells",
    ),
    "cancer_activo_cat": _meta(
        "cancer_activo_cat", "Neoplasia maligna activa", "antecedente", "Antecedente",
        "Cáncer activo o en tratamiento en los últimos 6 meses.", ["NO", "SI"], "binario (SI/NO)", ["grupo_edad"],
        {"NO": 0.86, "SI": 0.14}, "Criterios de Wells",
    ),
    "antecedente_tromboembolico_cat": _meta(
        "antecedente_tromboembolico_cat", "TVP o TEP previo", "antecedente", "Antecedente",
        "Antecedente personal de enfermedad tromboembólica venosa.", ["NO", "SI"], "binario (SI/NO)", [],
        {"NO": 0.88, "SI": 0.12}, "Criterios de Wells",
    ),

    # Pruebas diagnósticas, escalas, fisiología avanzada e intervenciones ("otra")
    "prueba_covid_cat": _meta(
        "prueba_covid_cat", "Prueba diagnóstica COVID-19", "otra", "Examen / Prueba",
        "Antígeno o RT-PCR para SARS-CoV-2.", ["NO_REALIZADA", "NEGATIVA", "POSITIVA"], "resultado categórico", ["dx_covid_19", "contacto_covid_cat"],
        {"NO_REALIZADA": 0.50, "NEGATIVA": 0.34, "POSITIVA": 0.16}, "Laboratorio microbiológico",
    ),
    "imagen_pulmon_cat": _meta(
        "imagen_pulmon_cat", "Imagen pulmonar (Rx / TAC tórax)", "otra", "Examen / Imagen",
        "Hallazgo radiológico o tomográfico de sospecha tumoral.", ["NO_REALIZADA", "NORMAL", "NODULO_MASA"], "resultado categórico", ["dx_cancer_pulmon", "hemoptisis_cat"],
        {"NO_REALIZADA": 0.44, "NORMAL": 0.34, "NODULO_MASA": 0.22}, "Radiología torácica",
    ),
    "patron_espirometrico_cat": _meta(
        "patron_espirometrico_cat", "Patrón espirométrico", "otra", "Examen funcional",
        "Clasificación ventilatoria funcional en espirometría.", ["NO_REALIZADA", "NORMAL", "OBSTRUCTIVO", "RESTRICTIVO"], "categoría", ["dx_fibrosis_pulmonar", "capacidad_vital_cat"],
        {"NO_REALIZADA": 0.44, "NORMAL": 0.24, "OBSTRUCTIVO": 0.12, "RESTRICTIVO": 0.20}, "Pruebas de función pulmonar",
    ),
    "capacidad_vital_cat": _meta(
        "capacidad_vital_cat", "Capacidad vital forzada (CVF)", "otra", "Examen funcional",
        "Porcentaje del predicho de CVF.", ["NO_REALIZADA", ">=80", "50-79", "<50"], "% predicho (categoría)", ["dx_fibrosis_pulmonar", "spo2_cat"],
        {"NO_REALIZADA": 0.45, ">=80": 0.25, "50-79": 0.20, "<50": 0.10}, "Espirometría clínica",
    ),
    "tcar_cat": _meta(
        "tcar_cat", "TCAR de tórax (alta resolución)", "otra", "Examen / Imagen",
        "Hallazgo tomográfico intersticial (panalización/reticulación).", ["NO_REALIZADA", "SIN_FIBROSIS", "INDETERMINADO", "FIBROSIS_TIPICA"], "resultado categórico", ["dx_fibrosis_pulmonar", "disnea_cronica_cat"],
        {"NO_REALIZADA": 0.50, "SIN_FIBROSIS": 0.26, "INDETERMINADO": 0.11, "FIBROSIS_TIPICA": 0.13}, "Consenso ATS/ERS EPI",
    ),
    "prueba_influenza_cat": _meta(
        "prueba_influenza_cat", "Prueba rápida / molecular influenza", "otra", "Examen / Prueba",
        "Detección viral de influenza A/B.", ["NO_REALIZADA", "NEGATIVA", "POSITIVA"], "resultado categórico", ["dx_influenza", "contacto_influenza_cat"],
        {"NO_REALIZADA": 0.52, "NEGATIVA": 0.34, "POSITIVA": 0.14}, "Diagnóstico virológico",
    ),
    "tac_bronquiectasias_cat": _meta(
        "tac_bronquiectasias_cat", "TAC de tórax (dilatación bronquial)", "otra", "Examen / Imagen",
        "Evaluación tomográfica de dilataciones bronquiales irreversibles.", ["NO_REALIZADA", "NEGATIVO", "COMPATIBLE"], "resultado categórico", ["dx_bronquiectasias", "esputo_purulento_cat"],
        {"NO_REALIZADA": 0.52, "NEGATIVO": 0.32, "COMPATIBLE": 0.16}, "Radiología torácica",
    ),
    "baciloscopia_cat": _meta(
        "baciloscopia_cat", "Baciloscopia de esputo (BK)", "otra", "Examen / Prueba",
        "Microscopía para bacilos ácido-alcohol resistentes.", ["NO_REALIZADA", "NEGATIVA", "POSITIVA"], "resultado categórico", ["dx_tuberculosis_pulmonar", "tos_mayor_2_semanas_cat"],
        {"NO_REALIZADA": 0.45, "NEGATIVA": 0.41, "POSITIVA": 0.14}, "Laboratorio de tuberculosis",
    ),
    "genexpert_cat": _meta(
        "genexpert_cat", "Prueba molecular GeneXpert MTB/RIF", "otra", "Examen / Prueba",
        "Amplificación rápida de ADN de Mycobacterium tuberculosis.", ["NO_REALIZADA", "NO_DETECTADO", "DETECTADO"], "resultado categórico", ["dx_tuberculosis_pulmonar", "baciloscopia_cat"],
        {"NO_REALIZADA": 0.55, "NO_DETECTADO": 0.32, "DETECTADO": 0.13}, "Diagnóstico molecular TB",
    ),
    "radiografia_tuberculosis_cat": _meta(
        "radiografia_tuberculosis_cat", "Radiografía de tórax (patrón TB)", "otra", "Examen / Imagen",
        "Infiltrados apicales, cavitaciones o patrón miliar.", ["NO_REALIZADA", "NORMAL_NO_SUGESTIVA", "SUGESTIVA_TB"], "resultado categórico", ["dx_tuberculosis_pulmonar", "tos_mayor_2_semanas_cat"],
        {"NO_REALIZADA": 0.42, "NORMAL_NO_SUGESTIVA": 0.38, "SUGESTIVA_TB": 0.20}, "Radiología torácica",
    ),
    "radiografia_derrame_cat": _meta(
        "radiografia_derrame_cat", "Radiografía de tórax (derrame)", "otra", "Examen / Imagen",
        "Borramiento de seno costofrénico u opacidad pleural.", ["NO_REALIZADA", "SIN_DERRAME", "DERRAME_PROBABLE"], "resultado categórico", ["dx_derrame_pleural", "matidez_cat"],
        {"NO_REALIZADA": 0.38, "SIN_DERRAME": 0.40, "DERRAME_PROBABLE": 0.22}, "Radiología pleural",
    ),
    "ecografia_pleural_cat": _meta(
        "ecografia_pleural_cat", "Ecografía pleural", "otra", "Examen / Imagen",
        "Confirmación ecográfica de líquido libre en espacio pleural.", ["NO_REALIZADA", "NEGATIVA", "POSITIVA"], "resultado categórico", ["dx_derrame_pleural", "radiografia_derrame_cat"],
        {"NO_REALIZADA": 0.54, "NEGATIVA": 0.28, "POSITIVA": 0.18}, "Ultrasonido pulmonar a pie de cama",
    ),
    "liquido_pleural_cat": _meta(
        "liquido_pleural_cat", "Análisis bioquímico de líquido pleural", "otra", "Examen / Laboratorio",
        "Clasificación según criterios bioquímicos tras toracocentesis.", ["NO_REALIZADO", "TRASUDADO", "EXUDADO"], "categoría", ["dx_derrame_pleural", "antecedente_cardiaco_cat"],
        {"NO_REALIZADO": 0.62, "TRASUDADO": 0.17, "EXUDADO": 0.21}, "Criterios de Light",
    ),
    "wells_cat": _meta(
        "wells_cat", "Puntuación clínica de Wells (TEP)", "otra", "Escala clínica",
        "Probabilidad clínica pretest para tromboembolia pulmonar.", ["BAJA", "MODERADA", "ALTA"], "nivel de riesgo",
        ["signos_tvp_cat", "inmovilizacion_cat", "cirugia_reciente_cat", "cancer_activo_cat", "antecedente_tromboembolico_cat", "fc_cat", "hemoptisis_cat"],
        {"BAJA": 0.52, "MODERADA": 0.32, "ALTA": 0.16}, "Escala de Wells",
    ),
    "dimero_d_cat": _meta(
        "dimero_d_cat", "Dímero D", "otra", "Examen / Laboratorio",
        "Nivel cualitativo de dímero D ajustado por sospecha clínica.", ["NO_REALIZADO", "NORMAL", "ELEVADO"], "categoría",
        ["dx_embolia_pulmonar", "wells_cat", "cancer_activo_cat", "cirugia_reciente_cat"],
        {"NO_REALIZADO": 0.35, "NORMAL": 0.34, "ELEVADO": 0.31}, "Laboratorio hemostático",
    ),
    "angiotomografia_cat": _meta(
        "angiotomografia_cat", "Angiotomografía pulmonar (AngioTC)", "otra", "Examen / Imagen",
        "Estudio vascular pulmonar para defectos de repleción.", ["NO_REALIZADA", "NEGATIVA", "POSITIVA"], "resultado categórico",
        ["dx_embolia_pulmonar", "dimero_d_cat", "wells_cat"],
        {"NO_REALIZADA": 0.58, "NEGATIVA": 0.29, "POSITIVA": 0.13}, "Imagenología vascular pulmonar",
    ),
    "inicio_menor_7_dias_cat": _meta(
        "inicio_menor_7_dias_cat", "Inicio agudo <7 días", "sintoma", "Síntoma",
        "Empeoramiento clínico dentro de los 7 días de la injuria conocida.", ["NO", "SI"], "binario (SI/NO)", ["dx_sdra"],
        {"NO": 0.44, "SI": 0.56}, "Definición de Berlín para SDRA",
    ),
    "sepsis_neumonia_aspiracion_cat": _meta(
        "sepsis_neumonia_aspiracion_cat", "Factor desencadenante (sepsis/neumonía/aspiración)", "antecedente", "Antecedente",
        "Injuria pulmonar directa o indirecta desencadenante.", ["NINGUNO", "NEUMONIA", "SEPSIS", "ASPIRACION_TRAUMA"], "categoría", ["dx_sdra"],
        {"NINGUNO": 0.38, "NEUMONIA": 0.30, "SEPSIS": 0.22, "ASPIRACION_TRAUMA": 0.10}, "Definición de Berlín para SDRA",
    ),
    "pao2_cat": _meta(
        "pao2_cat", "Presión arterial de oxígeno (PaO2)", "otra", "Gasometría arterial",
        "Oxigenación arterial discretizada por gravedad.", ["<=60", "61-80", ">80"], "mmHg (categoría)", ["spo2_cat", "dx_sdra"],
        {"<=60": 0.28, "61-80": 0.36, ">80": 0.36}, "Gasometría arterial",
    ),
    "fio2_cat": _meta(
        "fio2_cat", "Fracción inspirada de oxígeno (FiO2)", "otra", "Soporte respiratorio",
        "Concentración de O2 administrada.", ["<=0.40", "0.41-0.60", ">0.60"], "fracción (categoría)", ["spo2_cat", "dx_sdra"],
        {"<=0.40": 0.50, "0.41-0.60": 0.28, ">0.60": 0.22}, "Soporte oxigenatorio",
    ),
    "relacion_pao2_fio2_cat": _meta(
        "relacion_pao2_fio2_cat", "Relación PaO2/FiO2 (PaFi)", "otra", "Índice de oxigenación",
        "Índice de severidad de hipoxemia derivado de PaO2 y FiO2.", ["<=100", "101-200", "201-300", ">300"], "mmHg (categoría)",
        ["pao2_cat", "fio2_cat"],
        {"<=100": 0.16, "101-200": 0.26, "201-300": 0.28, ">300": 0.30}, "Criterios de oxigenación SDRA",
    ),
    "peep_cat": _meta(
        "peep_cat", "PEEP / CPAP aplicada", "otra", "Soporte ventilatorio",
        "Presión positiva al final de la espiración.", ["SIN_PEEP", "<5", "5-10", ">10"], "cmH2O (categoría)", ["dx_sdra", "ventilacion_cat"],
        {"SIN_PEEP": 0.42, "<5": 0.14, "5-10": 0.28, ">10": 0.16}, "Parámetros de ventilación mecánica",
    ),
    "opacidades_bilaterales_cat": _meta(
        "opacidades_bilaterales_cat", "Opacidades pulmonares bilaterales", "otra", "Examen / Imagen",
        "Infiltrados bilaterales no explicados solo por derrames o nódulos.", ["NO", "SI"], "binario (SI/NO)", ["dx_sdra", "relacion_pao2_fio2_cat"],
        {"NO": 0.62, "SI": 0.38}, "Radiología de SDRA",
    ),
    "edema_no_cardiogenico_cat": _meta(
        "edema_no_cardiogenico_cat", "Falla respiratoria no explicada por edema cardíaco", "otra", "Valoración hemodinámica",
        "Evaluación clínica/ecocardiográfica que descarta sobrecarga cardiogénica exclusiva.", ["NO_EVALUADO", "CARDIOGENICO_PROBABLE", "NO_CARDIOGENICO"], "categoría",
        ["dx_sdra", "opacidades_bilaterales_cat"],
        {"NO_EVALUADO": 0.35, "CARDIOGENICO_PROBABLE": 0.28, "NO_CARDIOGENICO": 0.37}, "Criterios de Berlín",
    ),
    "ventilacion_cat": _meta(
        "ventilacion_cat", "Soporte ventilatorio", "otra", "Intervención",
        "Modalidad ventilatoria empleada.", ["ESPONTANEA", "NO_INVASIVA", "INVASIVA"], "categoría", ["relacion_pao2_fio2_cat", "rr_cat"],
        {"ESPONTANEA": 0.54, "NO_INVASIVA": 0.22, "INVASIVA": 0.24}, "Soporte crítico respiratorio",
    ),
    "ventilacion_asistida_cat": _meta(
        "ventilacion_asistida_cat", "Ventilación asistida / bolsa-mascarilla / intubación", "otra", "Intervención urgente",
        "Necesidad inmediata de asistencia ventilatoria artificial.", ["NO", "SI"], "binario (SI/NO)", ["apnea_cat", "nivel_conciencia_cat", "spo2_cat"],
        {"NO": 0.78, "SI": 0.22}, "Reanimación respiratoria",
    ),
    "causa_precipitante_cat": _meta(
        "causa_precipitante_cat", "Causa precipitante aguda", "antecedente", "Antecedente",
        "Factor agudo desencadenante del deterioro ventilatorio.", ["NINGUNA_IDENTIFICADA", "OBSTRUCCION_VIA_AEREA", "DEPRESION_SNC_FARMACOS", "FALLA_RESPIRATORIA_AGUDA", "TRAUMA_NEUROLOGICO"], "categoría", [],
        {"NINGUNA_IDENTIFICADA": 0.42, "OBSTRUCCION_VIA_AEREA": 0.14, "DEPRESION_SNC_FARMACOS": 0.16, "FALLA_RESPIRATORIA_AGUDA": 0.18, "TRAUMA_NEUROLOGICO": 0.10},
        "Etiología de urgencias críticas",
    ),
}


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x_clip = np.clip(x, -25.0, 25.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _clamp_probs(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), MIN_PROB_GENERACION, MAX_PROB_GENERACION)


def _muestrear_binaria(
    rng: np.random.Generator,
    probs_si: np.ndarray,
    etiquetas: tuple[str, str] = ("NO", "SI"),
) -> np.ndarray:
    p = _clamp_probs(probs_si)
    elegido = rng.random(len(p)) < p
    return np.where(elegido, etiquetas[1], etiquetas[0])


def _muestrear_categorica_desde_logits(
    rng: np.random.Generator,
    logits: np.ndarray,
    estados: list[str],
) -> np.ndarray:
    """Convierte logits (N, K) a probabilidades suaves acotadas [0.01, 0.99] y muestrea."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(estados):
        raise ValueError(
            f"Logits de forma {arr.shape} no coinciden con {len(estados)} estados ({estados})."
        )
    arr = arr - np.max(arr, axis=1, keepdims=True)
    exp_arr = np.exp(np.clip(arr, -20.0, 20.0))
    probs = exp_arr / np.sum(exp_arr, axis=1, keepdims=True)
    # Suavizado estricto para garantizar ninguna probabilidad 0 o 1
    k = len(estados)
    probs = (1.0 - k * MIN_PROB_GENERACION) * probs + MIN_PROB_GENERACION
    probs = probs / np.sum(probs, axis=1, keepdims=True)
    cdf = np.cumsum(probs, axis=1)
    u = rng.random((len(probs), 1))
    idx = np.sum(cdf < u, axis=1)
    idx = np.clip(idx, 0, k - 1)
    estados_arr = np.asarray(estados, dtype=object)
    return estados_arr[idx]


def _muestrear_etiqueta_calibrada(
    rng: np.random.Generator,
    logit_base: np.ndarray,
    prevalencia_objetivo: float,
    ruido_std: float = 0.75,
) -> np.ndarray:
    """Ajusta intercepto por bisección para alcanzar prevalencia_objetivo con ruido y cotas (0.01, 0.99)."""
    p_obj = float(np.clip(prevalencia_objetivo, 0.02, 0.95))
    lo, hi = -10.0, 10.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        media = float(np.mean(_clamp_probs(_sigmoid(logit_base + mid))))
        if media < p_obj:
            lo = mid
        else:
            hi = mid
    intercepto = 0.5 * (lo + hi)
    logit_final = logit_base + intercepto + rng.normal(0.0, ruido_std, size=len(logit_base))
    probs = _clamp_probs(_sigmoid(logit_final))
    return (rng.random(len(probs)) < probs).astype(np.int8)


def _muestrear_edad(
    rng: np.random.Generator,
    n: int,
    pesos: list[float],
) -> np.ndarray:
    p = np.asarray(pesos, dtype=np.float64)
    p = _clamp_probs(p)
    p = p / p.sum()
    return rng.choice(DICCIONARIO_VARIABLES_SINTETICAS["grupo_edad"]["estados"], size=n, p=p)


def _muestrear_spo2_desde_riesgo(rng: np.random.Generator, riesgo_hipoxemia: np.ndarray) -> np.ndarray:
    logits = np.column_stack(
        [
            1.6 - 2.1 * riesgo_hipoxemia,
            0.3 + 0.5 * riesgo_hipoxemia,
            -0.8 + 1.4 * riesgo_hipoxemia,
            -1.8 + 1.9 * riesgo_hipoxemia,
        ]
    )
    return _muestrear_categorica_desde_logits(
        rng, logits, DICCIONARIO_VARIABLES_SINTETICAS["spo2_cat"]["estados"]
    )


def _muestrear_rr_desde_spo2(
    rng: np.random.Generator,
    spo2_cat: np.ndarray,
    impulso_extra: np.ndarray,
    con_depresion: np.ndarray | None = None,
) -> np.ndarray:
    baja = np.isin(spo2_cat, ["88-91", "<88"]).astype(np.float64)
    lim = (spo2_cat == "92-94").astype(np.float64)
    dep = np.zeros(len(spo2_cat), dtype=np.float64) if con_depresion is None else con_depresion
    logits = np.column_stack(
        [
            -2.1 + 3.2 * dep - 1.0 * baja,
            1.2 - 1.3 * baja - 0.5 * lim - 0.7 * impulso_extra - 1.4 * dep,
            0.1 + 0.6 * lim + 0.5 * baja + 0.6 * impulso_extra - 1.0 * dep,
            -0.9 + 1.2 * baja + 0.4 * lim + 0.9 * impulso_extra - 1.2 * dep,
            -1.9 + 1.7 * baja + 0.9 * impulso_extra - 1.3 * dep,
        ]
    )
    return _muestrear_categorica_desde_logits(
        rng, logits, DICCIONARIO_VARIABLES_SINTETICAS["rr_cat"]["estados"]
    )


def _muestrear_temperatura_desde_fiebre(
    rng: np.random.Generator,
    fiebre_cat: np.ndarray,
    gravedad: np.ndarray,
) -> np.ndarray:
    f = (fiebre_cat == "SI").astype(np.float64)
    logits = np.column_stack(
        [
            1.7 - 2.9 * f - 0.3 * gravedad,
            -0.5 + 1.8 * f + 0.2 * gravedad,
            -1.5 + 2.2 * f + 0.5 * gravedad,
        ]
    )
    return _muestrear_categorica_desde_logits(
        rng, logits, DICCIONARIO_VARIABLES_SINTETICAS["temperatura_cat"]["estados"]
    )


def _muestrear_disnea_desde_spo2(
    rng: np.random.Generator,
    spo2_cat: np.ndarray,
    impulso: np.ndarray,
) -> np.ndarray:
    sev = (spo2_cat == "<88").astype(np.float64)
    mod = (spo2_cat == "88-91").astype(np.float64)
    lim = (spo2_cat == "92-94").astype(np.float64)
    logits = np.column_stack(
        [
            1.3 - 1.5 * impulso - 1.1 * lim - 1.7 * mod - 2.3 * sev,
            -0.1 + 0.7 * impulso + 0.7 * lim + 0.4 * mod,
            -1.2 + 1.2 * impulso + 0.5 * lim + 1.6 * mod + 2.4 * sev,
        ]
    )
    return _muestrear_categorica_desde_logits(
        rng, logits, DICCIONARIO_VARIABLES_SINTETICAS["disnea_cat"]["estados"]
    )


def _ensamblar_cohorte_final(
    modelo_id: str,
    datos: dict[str, np.ndarray],
    y: np.ndarray,
    n_registros: int,
) -> pd.DataFrame:
    spec = ESPECIFICACIONES_MODELOS_SINTETICOS[modelo_id]
    objetivo = spec["objetivo"]
    prefijo = spec["prefijo_id"]
    predictores = spec["predictores"]

    columnas: dict[str, Any] = {
        "id_sujeto_sintetico": [f"SYN-{prefijo}-{i:06d}" for i in range(1, n_registros + 1)],
        "es_sintetico": np.ones(n_registros, dtype=bool),
        "modelo_objetivo": np.full(n_registros, modelo_id, dtype=object),
        "version_generador": np.full(n_registros, VERSION_GENERADOR_SINTETICO, dtype=object),
    }
    for col in predictores:
        if col not in datos:
            raise KeyError(f"Falta columna '{col}' al ensamblar '{modelo_id}'.")
        columnas[col] = datos[col]
    columnas[objetivo] = y.astype(str)

    df = pd.DataFrame(columnas)
    # Validación anti-PII
    cols_low = {c.strip().lower() for c in df.columns}
    if cols_low & COLUMNAS_PII_PROHIBIDAS:
        raise ValueError(f"Columnas PII prohibidas detectadas: {cols_low & COLUMNAS_PII_PROHIBIDAS}")
    return df


# ---------------------------------------------------------------------------
# 12 generadores probabilísticos coherentes independientes
# ---------------------------------------------------------------------------


def generar_bronquitis_aguda(
    n_registros: int = REGISTROS_POR_MODELO_DEFECTO,
    prevalencia_positiva: float = 0.24,
    semilla: int = SEMILLA_DEFECTO,
) -> pd.DataFrame:
    rng = np.random.default_rng(semilla + 101)
    edad = _muestrear_edad(rng, n_registros, [0.14, 0.28, 0.28, 0.19, 0.11])
    tabaco = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                1.4 - 1.2 * np.isin(edad, ["40-59", "60-74"]).astype(float) + 2.2 * (edad == "0-17"),
                -0.3 + 0.9 * np.isin(edad, ["40-59", "60-74", "75+"]).astype(float),
                -0.1 + 0.7 * np.isin(edad, ["18-39", "40-59"]).astype(float),
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["tabaquismo_cat"]["estados"],
    )
    imitador = rng.random(n_registros) < 0.28
    logit_dx = (
        0.55 * (tabaco == "ACTIVO")
        + 0.25 * (tabaco == "EXFUMADOR")
        + 0.30 * np.isin(edad, ["18-39", "40-59", "60-74"])
    )
    y = _muestrear_etiqueta_calibrada(rng, logit_dx, prevalencia_positiva, ruido_std=0.80)
    gravedad = y * rng.uniform(0.35, 1.0, n_registros) + imitador * rng.uniform(0.25, 0.85, n_registros)

    tos = _muestrear_binaria(
        rng, _sigmoid(-0.8 + 1.9 * y + 1.3 * imitador + 0.55 * (tabaco == "ACTIVO"))
    )
    esputo_logits = np.column_stack(
        [
            1.5 - 2.3 * (tos == "SI") - 0.6 * y,
            -0.5 + 1.8 * (tos == "SI") + 0.8 * y + 0.7 * imitador,
            -1.7 + 1.5 * (tos == "SI") + 1.2 * y + 0.6 * (tabaco == "ACTIVO"),
        ]
    )
    esputo = _muestrear_categorica_desde_logits(
        rng, esputo_logits, DICCIONARIO_VARIABLES_SINTETICAS["esputo_cat"]["estados"]
    )
    tipo_tos = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                2.2 - 3.8 * (tos == "SI"),
                -0.4 + 2.1 * (tos == "SI") + 1.1 * (esputo == "AUSENTE") - 1.4 * (esputo != "AUSENTE"),
                -1.4 + 2.2 * (tos == "SI") + 1.9 * (esputo != "AUSENTE") + 0.5 * y,
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["tipo_tos_cat"]["estados"],
    )
    duracion = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                0.7 - 0.7 * y,
                0.5 + 0.9 * y + 0.3 * imitador,
                -0.4 + 1.1 * y + 0.5 * imitador,
                -1.4 + 0.5 * (tabaco == "ACTIVO") + 0.8 * imitador,
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["duracion_sintomas_cat"]["estados"],
    )
    fiebre = _muestrear_binaria(rng, _sigmoid(-0.9 + 1.1 * y + 0.9 * imitador))
    temp = _muestrear_temperatura_desde_fiebre(rng, fiebre, gravedad)
    spo2 = _muestrear_spo2_desde_riesgo(rng, 0.20 + 0.40 * y + 0.35 * imitador)
    rr = _muestrear_rr_desde_spo2(rng, spo2, 0.45 * y + 0.40 * imitador)
    sibilancias = _muestrear_binaria(
        rng, _sigmoid(-1.5 + 1.2 * y + 1.0 * imitador + 0.6 * (tabaco == "ACTIVO"))
    )
    dolor_tor = _muestrear_binaria(rng, _sigmoid(-1.4 + 0.9 * (tos == "SI") + 0.6 * y))

    return _ensamblar_cohorte_final(
        "bronquitis_aguda",
        {
            "grupo_edad": edad,
            "tos_cat": tos,
            "tipo_tos_cat": tipo_tos,
            "duracion_sintomas_cat": duracion,
            "esputo_cat": esputo,
            "fiebre_cat": fiebre,
            "temperatura_cat": temp,
            "rr_cat": rr,
            "spo2_cat": spo2,
            "sibilancias_cat": sibilancias,
            "dolor_toracico_cat": dolor_tor,
            "tabaquismo_cat": tabaco,
        },
        y,
        n_registros,
    )


def generar_laringitis_aguda(
    n_registros: int = REGISTROS_POR_MODELO_DEFECTO,
    prevalencia_positiva: float = 0.20,
    semilla: int = SEMILLA_DEFECTO,
) -> pd.DataFrame:
    rng = np.random.default_rng(semilla + 102)
    edad = _muestrear_edad(rng, n_registros, [0.22, 0.30, 0.24, 0.15, 0.09])
    ira_previa = _muestrear_binaria(rng, np.full(n_registros, 0.36))
    imitador = rng.random(n_registros) < 0.27
    logit_dx = (
        0.95 * (ira_previa == "SI")
        + 0.45 * np.isin(edad, ["0-17", "18-39"])
    )
    y = _muestrear_etiqueta_calibrada(rng, logit_dx, prevalencia_positiva, ruido_std=0.82)
    gravedad = y * rng.uniform(0.3, 1.0, n_registros) + imitador * rng.uniform(0.2, 0.8, n_registros)

    disfonia = _muestrear_binaria(rng, _sigmoid(-1.2 + 2.1 * y + 1.1 * imitador + 0.4 * (ira_previa == "SI")))
    odinofagia = _muestrear_binaria(rng, _sigmoid(-0.9 + 1.3 * y + 1.2 * imitador + 0.5 * (ira_previa == "SI")))
    tos_seca = _muestrear_binaria(rng, _sigmoid(-0.8 + 1.3 * y + 0.9 * imitador))
    estridor = _muestrear_binaria(
        rng, _sigmoid(-3.1 + 1.4 * y + 1.2 * (edad == "0-17") + 0.6 * imitador)
    )
    fiebre = _muestrear_binaria(rng, _sigmoid(-1.0 + 0.95 * y + 0.95 * imitador))
    temp = _muestrear_temperatura_desde_fiebre(rng, fiebre, gravedad)
    duracion = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                0.8 + 0.6 * y,
                0.6 + 0.5 * y + 0.4 * imitador,
                -0.6 + 0.5 * imitador,
                -1.7 + 0.4 * imitador,
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["duracion_sintomas_cat"]["estados"],
    )
    return _ensamblar_cohorte_final(
        "laringitis_aguda",
        {
            "grupo_edad": edad,
            "disfonia_cat": disfonia,
            "odinofagia_cat": odinofagia,
            "tos_seca_cat": tos_seca,
            "estridor_cat": estridor,
            "fiebre_cat": fiebre,
            "temperatura_cat": temp,
            "duracion_sintomas_cat": duracion,
            "infeccion_respiratoria_previa_cat": ira_previa,
        },
        y,
        n_registros,
    )


def generar_covid_19(
    n_registros: int = REGISTROS_POR_MODELO_DEFECTO,
    prevalencia_positiva: float = 0.22,
    semilla: int = SEMILLA_DEFECTO,
) -> pd.DataFrame:
    rng = np.random.default_rng(semilla + 103)
    edad = _muestrear_edad(rng, n_registros, [0.08, 0.28, 0.29, 0.21, 0.14])
    contacto = _muestrear_binaria(rng, np.full(n_registros, 0.28))
    vacunacion = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                np.full(n_registros, 0.1),
                np.full(n_registros, 0.2),
                0.6 + 0.6 * np.isin(edad, ["60-74", "75+"]).astype(float),
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["vacunacion_covid_cat"]["estados"],
    )
    imitador = rng.random(n_registros) < 0.28
    logit_dx = (
        1.15 * (contacto == "SI")
        - 0.70 * (vacunacion == "COMPLETO")
        - 0.30 * (vacunacion == "INCOMPLETO")
        + 0.30 * np.isin(edad, ["40-59", "60-74", "75+"])
    )
    y = _muestrear_etiqueta_calibrada(rng, logit_dx, prevalencia_positiva, ruido_std=0.80)
    proteccion = 0.45 * (vacunacion == "COMPLETO") + 0.20 * (vacunacion == "INCOMPLETO")

    fiebre = _muestrear_binaria(rng, _sigmoid(-0.8 + 1.3 * y + 1.0 * imitador - 0.25 * proteccion))
    tos = _muestrear_binaria(rng, _sigmoid(-0.6 + 1.4 * y + 1.1 * imitador))
    fatiga = _muestrear_binaria(rng, _sigmoid(-0.5 + 1.3 * y + 1.0 * imitador))
    mialgias = _muestrear_binaria(rng, _sigmoid(-0.9 + 1.0 * y + 0.9 * imitador))
    olfato = _muestrear_binaria(rng, _sigmoid(-2.4 + 2.0 * y + 0.5 * imitador))

    riesgo_hipox = np.clip(
        0.18 + 0.55 * y * (1.0 - 0.4 * proteccion) + 0.32 * imitador + 0.25 * np.isin(edad, ["60-74", "75+"]),
        0.02,
        0.95,
    )
    spo2 = _muestrear_spo2_desde_riesgo(rng, riesgo_hipox)
    rr = _muestrear_rr_desde_spo2(rng, spo2, 0.45 * y + 0.30 * imitador)
    disnea = _muestrear_disnea_desde_spo2(rng, spo2, 0.45 * y + 0.30 * imitador)

    no_realizada = _sigmoid(0.35 - 0.55 * y - 0.45 * (contacto == "SI"))
    realizada = rng.random(n_registros) >= _clamp_probs(no_realizada)
    p_pos_test = _clamp_probs(0.08 + 0.68 * y + 0.05 * imitador)
    es_pos_test = rng.random(n_registros) < p_pos_test
    prueba = np.where(~realizada, "NO_REALIZADA", np.where(es_pos_test, "POSITIVA", "NEGATIVA"))

    return _ensamblar_cohorte_final(
        "covid_19",
        {
            "grupo_edad": edad,
            "fiebre_cat": fiebre,
            "tos_cat": tos,
            "disnea_cat": disnea,
            "fatiga_cat": fatiga,
            "mialgias_cat": mialgias,
            "perdida_olfato_gusto_cat": olfato,
            "spo2_cat": spo2,
            "rr_cat": rr,
            "contacto_covid_cat": contacto,
            "prueba_covid_cat": prueba,
            "vacunacion_covid_cat": vacunacion,
        },
        y,
        n_registros,
    )


def generar_cancer_pulmon(
    n_registros: int = REGISTROS_POR_MODELO_DEFECTO,
    prevalencia_positiva: float = 0.15,
    semilla: int = SEMILLA_DEFECTO,
) -> pd.DataFrame:
    rng = np.random.default_rng(semilla + 104)
    edad = _muestrear_edad(rng, n_registros, [0.02, 0.12, 0.28, 0.34, 0.24])
    sexo = _muestrear_binaria(rng, np.full(n_registros, 0.54), ("F", "M"))
    tabaco = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                1.0 - 0.6 * np.isin(edad, ["40-59", "60-74"]).astype(float) - 0.3 * (sexo == "M"),
                -0.1 + 0.8 * np.isin(edad, ["60-74", "75+"]).astype(float),
                -0.2 + 0.5 * (sexo == "M") + 0.5 * np.isin(edad, ["40-59", "60-74"]).astype(float),
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["tabaquismo_cat"]["estados"],
    )
    paq_logits = np.column_stack(
        [
            3.0 - 5.2 * (tabaco != "NUNCA"),
            -1.0 + 2.8 * (tabaco != "NUNCA") + 0.5 * (edad == "40-59"),
            -1.6 + 2.7 * (tabaco != "NUNCA") + 0.8 * np.isin(edad, ["60-74", "75+"]),
            -2.2 + 2.6 * (tabaco == "ACTIVO") + 1.8 * (tabaco == "EXFUMADOR") + 0.9 * np.isin(edad, ["60-74", "75+"]),
        ]
    )
    paquetes = _muestrear_categorica_desde_logits(
        rng, paq_logits, DICCIONARIO_VARIABLES_SINTETICAS["paquetes_anio_cat"]["estados"]
    )
    ant_cancer = _muestrear_binaria(rng, _sigmoid(-1.9 + 0.6 * np.isin(edad, ["60-74", "75+"])))
    exp_ocup = _muestrear_binaria(rng, _sigmoid(-1.5 + 0.6 * (sexo == "M") + 0.4 * np.isin(edad, ["40-59", "60-74", "75+"])))
    imitador = rng.random(n_registros) < 0.25

    logit_dx = (
        1.10 * np.isin(edad, ["60-74", "75+"])
        + 0.45 * (edad == "40-59")
        + 0.70 * (paquetes == "20-39")
        + 1.35 * (paquetes == ">=40")
        + 0.30 * (paquetes == "1-19")
        + 0.75 * (ant_cancer == "SI")
        + 0.65 * (exp_ocup == "SI")
    )
    y = _muestrear_etiqueta_calibrada(rng, logit_dx, prevalencia_positiva, ruido_std=0.78)

    tos_pers = _muestrear_binaria(rng, _sigmoid(-1.2 + 1.45 * y + 0.9 * imitador + 0.5 * (tabaco == "ACTIVO")))
    hemoptisis = _muestrear_binaria(rng, _sigmoid(-2.4 + 1.7 * y + 0.85 * imitador))
    perdida_peso = _muestrear_binaria(rng, _sigmoid(-1.9 + 1.55 * y + 0.75 * imitador))
    dolor_tor = _muestrear_binaria(rng, _sigmoid(-1.3 + 1.05 * y + 0.75 * imitador))
    disnea = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                1.0 - 1.2 * y - 0.8 * imitador - 0.4 * (tabaco != "NUNCA"),
                0.0 + 0.6 * y + 0.5 * imitador,
                -1.0 + 1.1 * y + 0.6 * imitador + 0.4 * np.isin(edad, ["60-74", "75+"]),
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["disnea_cat"]["estados"],
    )
    no_img = _sigmoid(0.25 - 0.9 * y - 0.6 * (hemoptisis == "SI") - 0.35 * (paquetes == ">=40"))
    img_realizada = rng.random(n_registros) >= _clamp_probs(no_img)
    p_nodulo = _clamp_probs(0.10 + 0.60 * y + 0.08 * imitador)
    es_nodulo = rng.random(n_registros) < p_nodulo
    imagen = np.where(~img_realizada, "NO_REALIZADA", np.where(es_nodulo, "NODULO_MASA", "NORMAL"))

    return _ensamblar_cohorte_final(
        "cancer_pulmon",
        {
            "grupo_edad": edad,
            "sexo_cat": sexo,
            "tabaquismo_cat": tabaco,
            "paquetes_anio_cat": paquetes,
            "tos_persistente_cat": tos_pers,
            "hemoptisis_cat": hemoptisis,
            "perdida_peso_cat": perdida_peso,
            "dolor_toracico_cat": dolor_tor,
            "disnea_cat": disnea,
            "imagen_pulmon_cat": imagen,
            "antecedente_cancer_cat": ant_cancer,
            "exposicion_ocupacional_cat": exp_ocup,
        },
        y,
        n_registros,
    )


def generar_fibrosis_pulmonar(
    n_registros: int = REGISTROS_POR_MODELO_DEFECTO,
    prevalencia_positiva: float = 0.16,
    semilla: int = SEMILLA_DEFECTO,
) -> pd.DataFrame:
    rng = np.random.default_rng(semilla + 105)
    edad = _muestrear_edad(rng, n_registros, [0.02, 0.12, 0.28, 0.34, 0.24])
    exp_ocup = _muestrear_binaria(rng, np.full(n_registros, 0.24))
    ant_auto = _muestrear_binaria(rng, np.full(n_registros, 0.18))
    imitador = rng.random(n_registros) < 0.25

    logit_dx = (
        1.05 * np.isin(edad, ["60-74", "75+"])
        + 0.80 * (exp_ocup == "SI")
        + 0.90 * (ant_auto == "SI")
    )
    y = _muestrear_etiqueta_calibrada(rng, logit_dx, prevalencia_positiva, ruido_std=0.78)

    spo2 = _muestrear_spo2_desde_riesgo(rng, 0.20 + 0.55 * y + 0.30 * imitador)
    disnea_cronica = _muestrear_binaria(rng, _sigmoid(-1.0 + 1.65 * y + 0.85 * np.isin(spo2, ["88-91", "<88"]) + 0.7 * imitador))
    tos_seca = _muestrear_binaria(rng, _sigmoid(-0.7 + 1.35 * y + 0.8 * imitador))
    crepitantes = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                1.3 - 1.6 * y - 0.8 * imitador,
                -0.1 + 1.3 * y + 0.6 * imitador,
                -0.8 + 0.7 * y + 0.9 * imitador,
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["crepitantes_cat"]["estados"],
    )
    hipocratismo = _muestrear_binaria(rng, _sigmoid(-2.4 + 1.45 * y + 0.7 * (spo2 == "<88") + 0.4 * imitador))

    no_espiro = rng.random(n_registros) < _clamp_probs(_sigmoid(0.1 - 0.8 * y))
    patron_eval = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                0.8 - 1.5 * y - 0.7 * imitador,
                -0.5 + 0.8 * imitador,
                -0.4 + 1.9 * y + 0.4 * imitador,
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["patron_espirometrico_cat"]["estados"][1:],
    )
    patron = np.where(no_espiro, "NO_REALIZADA", patron_eval)
    cvf_eval = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                0.9 - 1.5 * y - 1.2 * (patron == "RESTRICTIVO"),
                -0.2 + 1.2 * y + 1.0 * (patron == "RESTRICTIVO"),
                -1.0 + 1.3 * y + 0.9 * (patron == "RESTRICTIVO") + 0.8 * (spo2 == "<88"),
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["capacidad_vital_cat"]["estados"][1:],
    )
    cvf = np.where(no_espiro, "NO_REALIZADA", cvf_eval)

    no_tcar = rng.random(n_registros) < _clamp_probs(_sigmoid(0.35 - 0.85 * y - 0.4 * (disnea_cronica == "SI")))
    tcar_eval = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                1.0 - 1.8 * y - 0.7 * imitador,
                -0.2 + 0.8 * y + 0.9 * imitador,
                -0.7 + 2.1 * y + 0.2 * imitador,
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["tcar_cat"]["estados"][1:],
    )
    tcar = np.where(no_tcar, "NO_REALIZADA", tcar_eval)

    return _ensamblar_cohorte_final(
        "fibrosis_pulmonar",
        {
            "grupo_edad": edad,
            "disnea_cronica_cat": disnea_cronica,
            "tos_seca_cat": tos_seca,
            "crepitantes_cat": crepitantes,
            "hipocratismo_digital_cat": hipocratismo,
            "spo2_cat": spo2,
            "exposicion_ocupacional_cat": exp_ocup,
            "patron_espirometrico_cat": patron,
            "capacidad_vital_cat": cvf,
            "tcar_cat": tcar,
            "antecedente_autoinmune_cat": ant_auto,
        },
        y,
        n_registros,
    )


def generar_influenza(
    n_registros: int = REGISTROS_POR_MODELO_DEFECTO,
    prevalencia_positiva: float = 0.22,
    semilla: int = SEMILLA_DEFECTO,
) -> pd.DataFrame:
    rng = np.random.default_rng(semilla + 106)
    edad = _muestrear_edad(rng, n_registros, [0.18, 0.30, 0.25, 0.16, 0.11])
    contacto = _muestrear_binaria(rng, np.full(n_registros, 0.28))
    vacunacion = _muestrear_binaria(rng, _sigmoid(-0.8 + 0.7 * np.isin(edad, ["60-74", "75+"])))
    imitador = rng.random(n_registros) < 0.28

    logit_dx = 1.05 * (contacto == "SI") - 0.65 * (vacunacion == "SI") + 0.20 * np.isin(edad, ["0-17", "18-39"])
    y = _muestrear_etiqueta_calibrada(rng, logit_dx, prevalencia_positiva, ruido_std=0.80)
    gravedad = y * (1.0 - 0.25 * (vacunacion == "SI")) * rng.uniform(0.35, 1.0, n_registros) + imitador * rng.uniform(0.25, 0.85, n_registros)

    inicio_subito = _muestrear_binaria(rng, _sigmoid(-0.8 + 1.55 * y + 0.75 * imitador))
    fiebre = _muestrear_binaria(rng, _sigmoid(-0.7 + 1.50 * y + 1.05 * imitador))
    tos = _muestrear_binaria(rng, _sigmoid(-0.6 + 1.25 * y + 1.00 * imitador))
    odinofagia = _muestrear_binaria(rng, _sigmoid(-0.6 + 0.90 * y + 0.90 * imitador))
    mialgias = _muestrear_binaria(rng, _sigmoid(-0.7 + 1.45 * y + 0.85 * imitador))
    cefalea = _muestrear_binaria(rng, _sigmoid(-0.8 + 1.20 * y + 0.80 * imitador))
    fatiga = _muestrear_binaria(rng, _sigmoid(-0.4 + 1.25 * y + 0.90 * imitador))
    temp = _muestrear_temperatura_desde_fiebre(rng, fiebre, gravedad)

    no_realizada = _sigmoid(0.38 - 0.50 * y - 0.45 * (contacto == "SI"))
    realizada = rng.random(n_registros) >= _clamp_probs(no_realizada)
    p_pos = _clamp_probs(0.07 + 0.65 * y + 0.05 * imitador)
    prueba = np.where(~realizada, "NO_REALIZADA", np.where(rng.random(n_registros) < p_pos, "POSITIVA", "NEGATIVA"))

    return _ensamblar_cohorte_final(
        "influenza",
        {
            "grupo_edad": edad,
            "inicio_subito_cat": inicio_subito,
            "fiebre_cat": fiebre,
            "tos_cat": tos,
            "odinofagia_cat": odinofagia,
            "mialgias_cat": mialgias,
            "cefalea_cat": cefalea,
            "fatiga_cat": fatiga,
            "temperatura_cat": temp,
            "contacto_influenza_cat": contacto,
            "prueba_influenza_cat": prueba,
            "vacunacion_influenza_cat": vacunacion,
        },
        y,
        n_registros,
    )


def generar_bronquiectasias(
    n_registros: int = REGISTROS_POR_MODELO_DEFECTO,
    prevalencia_positiva: float = 0.16,
    semilla: int = SEMILLA_DEFECTO,
) -> pd.DataFrame:
    rng = np.random.default_rng(semilla + 107)
    edad = _muestrear_edad(rng, n_registros, [0.04, 0.18, 0.28, 0.30, 0.20])
    ant_tb = _muestrear_binaria(rng, _sigmoid(-2.0 + 0.5 * np.isin(edad, ["40-59", "60-74", "75+"])))
    inf_rec = _muestrear_binaria(rng, _sigmoid(-1.2 + 0.8 * (ant_tb == "SI")))
    imitador = rng.random(n_registros) < 0.25

    logit_dx = 1.05 * (ant_tb == "SI") + 1.15 * (inf_rec == "SI") + 0.45 * np.isin(edad, ["60-74", "75+"])
    y = _muestrear_etiqueta_calibrada(rng, logit_dx, prevalencia_positiva, ruido_std=0.78)

    tos_cronica = _muestrear_binaria(rng, _sigmoid(-1.0 + 1.65 * y + 0.85 * imitador))
    esputo_pur = _muestrear_binaria(rng, _sigmoid(-1.4 + 1.65 * y + 0.7 * (tos_cronica == "SI") + 0.7 * imitador))
    hemoptisis = _muestrear_binaria(rng, _sigmoid(-2.2 + 1.45 * y + 0.75 * imitador))
    spo2 = _muestrear_spo2_desde_riesgo(rng, 0.18 + 0.45 * y + 0.28 * imitador)
    disnea = _muestrear_disnea_desde_spo2(rng, spo2, 0.50 * y + 0.35 * imitador)
    crepitantes = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                1.2 - 1.5 * y - 0.8 * imitador,
                0.0 + 1.3 * y + 0.6 * imitador,
                -0.9 + 0.7 * y + 0.8 * imitador,
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["crepitantes_cat"]["estados"],
    )
    no_tac = _sigmoid(0.35 - 0.80 * y - 0.40 * (esputo_pur == "SI"))
    realizada = rng.random(n_registros) >= _clamp_probs(no_tac)
    p_comp = _clamp_probs(0.08 + 0.66 * y + 0.06 * imitador)
    tac = np.where(~realizada, "NO_REALIZADA", np.where(rng.random(n_registros) < p_comp, "COMPATIBLE", "NEGATIVO"))

    return _ensamblar_cohorte_final(
        "bronquiectasias",
        {
            "grupo_edad": edad,
            "tos_cronica_cat": tos_cronica,
            "esputo_purulento_cat": esputo_pur,
            "hemoptisis_cat": hemoptisis,
            "infecciones_recurrentes_cat": inf_rec,
            "disnea_cat": disnea,
            "crepitantes_cat": crepitantes,
            "spo2_cat": spo2,
            "tac_bronquiectasias_cat": tac,
            "antecedente_tuberculosis_cat": ant_tb,
        },
        y,
        n_registros,
    )


def generar_tuberculosis_pulmonar(
    n_registros: int = REGISTROS_POR_MODELO_DEFECTO,
    prevalencia_positiva: float = 0.16,
    semilla: int = SEMILLA_DEFECTO,
) -> pd.DataFrame:
    rng = np.random.default_rng(semilla + 108)
    edad = _muestrear_edad(rng, n_registros, [0.07, 0.35, 0.28, 0.18, 0.12])
    contacto_tb = _muestrear_binaria(rng, np.full(n_registros, 0.20))
    inmunosup = _muestrear_binaria(rng, _sigmoid(-1.8 + 0.4 * np.isin(edad, ["40-59", "60-74", "75+"])))
    imitador = rng.random(n_registros) < 0.25

    logit_dx = 1.15 * (contacto_tb == "SI") + 0.95 * (inmunosup == "SI") + 0.25 * (edad == "18-39")
    y = _muestrear_etiqueta_calibrada(rng, logit_dx, prevalencia_positiva, ruido_std=0.80)

    tos_2s = _muestrear_binaria(rng, _sigmoid(-1.0 + 1.70 * y + 0.90 * imitador))
    hemoptisis = _muestrear_binaria(rng, _sigmoid(-2.3 + 1.45 * y + 0.70 * imitador - 0.35 * (inmunosup == "SI")))
    fiebre = _muestrear_binaria(rng, _sigmoid(-0.8 + 1.15 * y + 0.85 * imitador))
    sudor = _muestrear_binaria(rng, _sigmoid(-1.6 + 1.35 * y + 0.7 * (fiebre == "SI") + 0.6 * imitador))
    perdida_peso = _muestrear_binaria(rng, _sigmoid(-1.7 + 1.40 * y + 0.55 * (tos_2s == "SI") + 0.6 * imitador))

    no_rx = rng.random(n_registros) >= _clamp_probs(_sigmoid(0.1 - 0.8 * y - 0.4 * (tos_2s == "SI")))
    rx = np.where(
        ~no_rx,
        "NO_REALIZADA",
        np.where(
            rng.random(n_registros) < _clamp_probs(0.10 + 0.62 * y - 0.12 * (inmunosup == "SI") + 0.08 * imitador),
            "SUGESTIVA_TB",
            "NORMAL_NO_SUGESTIVA",
        ),
    )

    realizada_bk = rng.random(n_registros) >= _clamp_probs(_sigmoid(0.25 - 0.85 * y - 0.45 * (tos_2s == "SI")))
    p_bk_pos = _clamp_probs(0.04 + 0.56 * y - 0.15 * y * (inmunosup == "SI") + 0.03 * imitador)
    bk = np.where(~realizada_bk, "NO_REALIZADA", np.where(rng.random(n_registros) < p_bk_pos, "POSITIVA", "NEGATIVA"))

    realizada_gx = rng.random(n_registros) >= _clamp_probs(_sigmoid(0.55 - 0.80 * y - 0.35 * (bk == "POSITIVA")))
    p_gx_pos = _clamp_probs(0.03 + 0.66 * y + 0.12 * (bk == "POSITIVA") + 0.02 * imitador)
    gx = np.where(~realizada_gx, "NO_REALIZADA", np.where(rng.random(n_registros) < p_gx_pos, "DETECTADO", "NO_DETECTADO"))

    return _ensamblar_cohorte_final(
        "tuberculosis_pulmonar",
        {
            "grupo_edad": edad,
            "tos_mayor_2_semanas_cat": tos_2s,
            "hemoptisis_cat": hemoptisis,
            "fiebre_cat": fiebre,
            "sudoracion_nocturna_cat": sudor,
            "perdida_peso_cat": perdida_peso,
            "contacto_tuberculosis_cat": contacto_tb,
            "inmunosupresion_cat": inmunosup,
            "baciloscopia_cat": bk,
            "genexpert_cat": gx,
            "radiografia_tuberculosis_cat": rx,
        },
        y,
        n_registros,
    )


def generar_derrame_pleural(
    n_registros: int = REGISTROS_POR_MODELO_DEFECTO,
    prevalencia_positiva: float = 0.18,
    semilla: int = SEMILLA_DEFECTO,
) -> pd.DataFrame:
    rng = np.random.default_rng(semilla + 109)
    edad = _muestrear_edad(rng, n_registros, [0.04, 0.16, 0.26, 0.30, 0.24])
    ant_cardiaco = _muestrear_binaria(rng, _sigmoid(-1.5 + 0.9 * np.isin(edad, ["60-74", "75+"])))
    imitador = rng.random(n_registros) < 0.26

    logit_dx = 0.95 * (ant_cardiaco == "SI") + 0.55 * np.isin(edad, ["60-74", "75+"])
    y = _muestrear_etiqueta_calibrada(rng, logit_dx, prevalencia_positiva, ruido_std=0.78)

    spo2 = _muestrear_spo2_desde_riesgo(rng, 0.18 + 0.48 * y + 0.32 * imitador)
    disnea = _muestrear_disnea_desde_spo2(rng, spo2, 0.55 * y + 0.35 * imitador)
    dolor_pleur = _muestrear_binaria(rng, _sigmoid(-1.3 + 1.25 * y - 0.35 * (ant_cardiaco == "SI") + 0.85 * imitador))
    tos = _muestrear_binaria(rng, _sigmoid(-0.7 + 0.95 * y + 0.85 * imitador))
    matidez = _muestrear_binaria(rng, _sigmoid(-1.7 + 1.65 * y + 0.70 * imitador))
    dism_mv = _muestrear_binaria(rng, _sigmoid(-1.6 + 1.55 * y + 1.0 * (matidez == "SI") + 0.6 * imitador))

    rx_real = rng.random(n_registros) >= _clamp_probs(_sigmoid(-0.15 - 0.85 * y - 0.4 * (matidez == "SI")))
    rx = np.where(
        ~rx_real,
        "NO_REALIZADA",
        np.where(rng.random(n_registros) < _clamp_probs(0.12 + 0.62 * y + 0.08 * imitador), "DERRAME_PROBABLE", "SIN_DERRAME"),
    )
    eco_real = rng.random(n_registros) >= _clamp_probs(_sigmoid(0.45 - 0.80 * y - 0.45 * (rx == "DERRAME_PROBABLE")))
    eco = np.where(
        ~eco_real,
        "NO_REALIZADA",
        np.where(rng.random(n_registros) < _clamp_probs(0.08 + 0.70 * y + 0.05 * imitador), "POSITIVA", "NEGATIVA"),
    )
    liq_real = rng.random(n_registros) >= _clamp_probs(_sigmoid(0.85 - 1.15 * y - 0.35 * (eco == "POSITIVA")))
    p_tras = _clamp_probs(0.28 + 0.55 * (ant_cardiaco == "SI") - 0.20 * (dolor_pleur == "SI"))
    liq = np.where(~liq_real, "NO_REALIZADO", np.where(rng.random(n_registros) < p_tras, "TRASUDADO", "EXUDADO"))

    return _ensamblar_cohorte_final(
        "derrame_pleural",
        {
            "grupo_edad": edad,
            "disnea_cat": disnea,
            "dolor_pleuritico_cat": dolor_pleur,
            "tos_cat": tos,
            "matidez_cat": matidez,
            "disminucion_murmullo_cat": dism_mv,
            "spo2_cat": spo2,
            "radiografia_derrame_cat": rx,
            "ecografia_pleural_cat": eco,
            "liquido_pleural_cat": liq,
            "antecedente_cardiaco_cat": ant_cardiaco,
        },
        y,
        n_registros,
    )


def generar_embolia_pulmonar(
    n_registros: int = REGISTROS_POR_MODELO_DEFECTO,
    prevalencia_positiva: float = 0.16,
    semilla: int = SEMILLA_DEFECTO,
) -> pd.DataFrame:
    rng = np.random.default_rng(semilla + 110)
    edad = _muestrear_edad(rng, n_registros, [0.03, 0.19, 0.29, 0.28, 0.21])
    cirugia = _muestrear_binaria(rng, _sigmoid(-1.8 + 0.4 * np.isin(edad, ["60-74", "75+"])))
    inmov = _muestrear_binaria(rng, _sigmoid(-1.7 + 1.6 * (cirugia == "SI") + 0.6 * np.isin(edad, ["60-74", "75+"])))
    cancer = _muestrear_binaria(rng, _sigmoid(-2.1 + 0.8 * np.isin(edad, ["60-74", "75+"])))
    ant_tev = _muestrear_binaria(rng, np.full(n_registros, 0.12))
    imitador = rng.random(n_registros) < 0.25

    logit_dx = (
        0.90 * (inmov == "SI")
        + 0.85 * (cirugia == "SI")
        + 0.80 * (cancer == "SI")
        + 1.05 * (ant_tev == "SI")
        + 0.35 * np.isin(edad, ["60-74", "75+"])
    )
    y = _muestrear_etiqueta_calibrada(rng, logit_dx, prevalencia_positiva, ruido_std=0.78)

    spo2 = _muestrear_spo2_desde_riesgo(rng, 0.18 + 0.52 * y + 0.30 * imitador)
    disnea_sub = _muestrear_binaria(rng, _sigmoid(-1.2 + 1.65 * y + 0.7 * np.isin(spo2, ["88-91", "<88"]) + 0.7 * imitador))
    dolor_pleur = _muestrear_binaria(rng, _sigmoid(-1.4 + 1.25 * y + 0.7 * imitador))
    hemoptisis = _muestrear_binaria(rng, _sigmoid(-2.7 + 1.25 * y + 0.5 * imitador))
    tvp = _muestrear_binaria(rng, _sigmoid(-2.1 + 1.50 * y + 0.9 * (inmov == "SI") + 0.5 * imitador))

    fc = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                np.full(n_registros, -2.6),
                1.0 - 1.3 * y - 0.7 * imitador - 0.7 * np.isin(spo2, ["88-91", "<88"]),
                -0.1 + 1.0 * y + 0.6 * imitador + 0.5 * np.isin(spo2, ["88-91", "<88"]),
                -1.1 + 1.2 * y + 0.7 * (spo2 == "<88"),
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["fc_cat"]["estados"],
    )

    puntaje_wells = (
        1.4 * (tvp == "SI")
        + 0.9 * (inmov == "SI")
        + 0.9 * (cirugia == "SI")
        + 0.8 * (cancer == "SI")
        + 0.9 * (ant_tev == "SI")
        + 0.8 * np.isin(fc, ["101-120", ">120"])
        + 0.7 * (hemoptisis == "SI")
        + 0.7 * y
    )
    wells = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                1.9 - 1.35 * puntaje_wells,
                0.2 + 0.55 * puntaje_wells - 0.15 * (puntaje_wells > 2.2),
                -2.0 + 1.15 * puntaje_wells,
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["wells_cat"]["estados"],
    )

    dd_real = rng.random(n_registros) >= _clamp_probs(_sigmoid(-0.45 - 0.55 * y - 0.3 * (wells != "BAJA")))
    p_dd_elev = _clamp_probs(_sigmoid(-1.3 + 1.65 * y + 0.55 * (cancer == "SI") + 0.60 * (cirugia == "SI") + 0.75 * imitador))
    dimero_d = np.where(~dd_real, "NO_REALIZADO", np.where(rng.random(n_registros) < p_dd_elev, "ELEVADO", "NORMAL"))

    angio_real = rng.random(n_registros) >= _clamp_probs(_sigmoid(0.70 - 0.85 * y - 0.50 * (dimero_d == "ELEVADO") - 0.45 * (wells == "ALTA")))
    p_angio_pos = _clamp_probs(0.05 + 0.68 * y + 0.04 * imitador)
    angio = np.where(~angio_real, "NO_REALIZADA", np.where(rng.random(n_registros) < p_angio_pos, "POSITIVA", "NEGATIVA"))

    return _ensamblar_cohorte_final(
        "embolia_pulmonar",
        {
            "grupo_edad": edad,
            "disnea_subita_cat": disnea_sub,
            "dolor_pleuritico_cat": dolor_pleur,
            "fc_cat": fc,
            "spo2_cat": spo2,
            "hemoptisis_cat": hemoptisis,
            "signos_tvp_cat": tvp,
            "inmovilizacion_cat": inmov,
            "cirugia_reciente_cat": cirugia,
            "cancer_activo_cat": cancer,
            "antecedente_tromboembolico_cat": ant_tev,
            "wells_cat": wells,
            "dimero_d_cat": dimero_d,
            "angiotomografia_cat": angio,
        },
        y,
        n_registros,
    )


def generar_sdra(
    n_registros: int = REGISTROS_POR_MODELO_DEFECTO,
    prevalencia_positiva: float = 0.18,
    semilla: int = SEMILLA_DEFECTO,
) -> pd.DataFrame:
    rng = np.random.default_rng(semilla + 111)
    edad = _muestrear_edad(rng, n_registros, [0.05, 0.18, 0.28, 0.28, 0.21])
    factor_des = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                np.full(n_registros, 0.4),
                0.2 + 0.3 * np.isin(edad, ["60-74", "75+"]).astype(float),
                -0.1 + 0.3 * np.isin(edad, ["60-74", "75+"]).astype(float),
                np.full(n_registros, -0.8),
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["sepsis_neumonia_aspiracion_cat"]["estados"],
    )
    imitador = rng.random(n_registros) < 0.28

    logit_dx = 1.05 * (factor_des != "NINGUNO") + 0.35 * (factor_des == "SEPSIS") + 0.30 * np.isin(edad, ["60-74", "75+"])
    y = _muestrear_etiqueta_calibrada(rng, logit_dx, prevalencia_positiva, ruido_std=0.80)

    inicio_7d = _muestrear_binaria(rng, _sigmoid(-0.4 + 1.35 * y + 0.85 * imitador))
    spo2 = _muestrear_spo2_desde_riesgo(rng, 0.24 + 0.56 * y + 0.34 * imitador)
    rr = _muestrear_rr_desde_spo2(rng, spo2, 0.50 * y + 0.35 * imitador)

    # PaO2 y FiO2 coherentes con SpO2 y estado clínico
    baja_sat = np.isin(spo2, ["88-91", "<88"]).astype(float)
    pao2 = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                -1.0 + 1.45 * y + 1.35 * baja_sat + 0.7 * imitador,
                0.3 + 0.4 * y + 0.5 * (spo2 == "92-94") + 0.3 * imitador,
                1.0 - 1.35 * y - 1.5 * baja_sat - 0.8 * imitador,
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["pao2_cat"]["estados"],
    )
    fio2 = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                1.2 - 1.4 * y - 1.1 * baja_sat - 0.7 * imitador,
                0.0 + 0.8 * y + 0.6 * (spo2 == "92-94") + 0.5 * imitador,
                -1.2 + 1.5 * y + 1.3 * baja_sat + 0.7 * imitador,
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["fio2_cat"]["estados"],
    )
    # PaO2/FiO2 consistente numéricamente con pequeñas perturbaciones clínicas
    pao2_num = np.where(pao2 == "<=60", rng.uniform(44, 60, n_registros), np.where(pao2 == "61-80", rng.uniform(61, 80, n_registros), rng.uniform(81, 115, n_registros)))
    fio2_num = np.where(fio2 == "<=0.40", rng.uniform(0.21, 0.40, n_registros), np.where(fio2 == "0.41-0.60", rng.uniform(0.41, 0.60, n_registros), rng.uniform(0.61, 1.00, n_registros)))
    pafi_num = pao2_num / fio2_num + rng.normal(0.0, 22.0, n_registros)
    pafi = np.where(
        pafi_num <= 100.0,
        "<=100",
        np.where(pafi_num <= 200.0, "101-200", np.where(pafi_num <= 300.0, "201-300", ">300")),
    )
    vent = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                1.3 - 1.4 * y - 1.4 * np.isin(pafi, ["<=100", "101-200"]) - 0.8 * imitador,
                -0.2 + 0.7 * y + 0.9 * (pafi == "101-200") + 0.6 * imitador,
                -1.2 + 1.4 * y + 1.5 * (pafi == "<=100") + 0.7 * (pafi == "101-200") + 0.4 * imitador,
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["ventilacion_cat"]["estados"],
    )
    peep = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                2.0 - 3.6 * (vent != "ESPONTANEA") - 0.9 * y,
                -0.8 + 0.5 * (vent == "NO_INVASIVA"),
                -0.8 + 2.2 * (vent != "ESPONTANEA") + 1.1 * y + 0.6 * imitador,
                -1.9 + 2.1 * (vent == "INVASIVA") + 1.3 * y + 0.8 * (pafi == "<=100"),
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["peep_cat"]["estados"],
    )
    opacidades = _muestrear_binaria(rng, _sigmoid(-1.2 + 1.65 * y + 0.6 * np.isin(pafi, ["<=100", "101-200"]) + 0.95 * imitador))
    edema_no_card = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                0.7 - 1.2 * y - 0.6 * imitador,
                -0.4 + 1.6 * imitador - 0.5 * y,
                -0.7 + 1.8 * y + 0.2 * imitador,
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["edema_no_cardiogenico_cat"]["estados"],
    )

    return _ensamblar_cohorte_final(
        "sdra",
        {
            "grupo_edad": edad,
            "inicio_menor_7_dias_cat": inicio_7d,
            "sepsis_neumonia_aspiracion_cat": factor_des,
            "rr_cat": rr,
            "spo2_cat": spo2,
            "pao2_cat": pao2,
            "fio2_cat": fio2,
            "relacion_pao2_fio2_cat": pafi,
            "peep_cat": peep,
            "opacidades_bilaterales_cat": opacidades,
            "edema_no_cardiogenico_cat": edema_no_card,
            "ventilacion_cat": vent,
        },
        y,
        n_registros,
    )


def generar_paro_respiratorio(
    n_registros: int = REGISTROS_POR_MODELO_DEFECTO,
    prevalencia_positiva: float = 0.15,
    semilla: int = SEMILLA_DEFECTO,
) -> pd.DataFrame:
    rng = np.random.default_rng(semilla + 112)
    edad = _muestrear_edad(rng, n_registros, [0.06, 0.18, 0.25, 0.27, 0.24])
    causa = _muestrear_categorica_desde_logits(
        rng,
        np.tile([0.7, -0.5, -0.4, -0.2, -0.7], (n_registros, 1)),
        DICCIONARIO_VARIABLES_SINTETICAS["causa_precipitante_cat"]["estados"],
    )
    imitador = rng.random(n_registros) < 0.24

    logit_dx = 1.05 * (causa != "NINGUNA_IDENTIFICADA") + 0.35 * np.isin(edad, ["60-74", "75+"])
    y = _muestrear_etiqueta_calibrada(rng, logit_dx, prevalencia_positiva, ruido_std=0.80)

    apnea = _muestrear_binaria(rng, _sigmoid(-2.2 + 2.25 * y + 0.85 * imitador))
    spo2 = _muestrear_spo2_desde_riesgo(rng, 0.20 + 0.55 * y + 0.32 * (apnea == "SI") + 0.30 * imitador)
    rr = _muestrear_rr_desde_spo2(
        rng,
        spo2,
        0.35 * imitador,
        con_depresion=0.85 * y + 0.65 * (apnea == "SI"),
    )
    fc = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                -2.2 + 1.5 * y + 0.9 * (apnea == "SI"),
                1.0 - 1.3 * y - 0.8 * imitador,
                -0.2 + 0.9 * y + 0.8 * imitador,
                -1.2 + 1.0 * y + 0.6 * imitador,
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["fc_cat"]["estados"],
    )
    conciencia = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                1.4 - 1.6 * y - 1.4 * (apnea == "SI") - 0.8 * imitador,
                -0.2 + 0.7 * y + 0.6 * imitador,
                -1.4 + 1.7 * y + 1.5 * (apnea == "SI") + 0.6 * imitador,
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["nivel_conciencia_cat"]["estados"],
    )
    cianosis = _muestrear_binaria(rng, _sigmoid(-1.6 + 1.45 * y + 1.0 * (spo2 == "<88") + 0.7 * imitador))
    pulso = _muestrear_categorica_desde_logits(
        rng,
        np.column_stack(
            [
                1.4 - 1.4 * y - 0.7 * imitador,
                -0.3 + 1.1 * y + 0.8 * imitador,
                -1.8 + 1.4 * y + 0.8 * (conciencia == "ESTUPOR_COMA"),
            ]
        ),
        DICCIONARIO_VARIABLES_SINTETICAS["pulso_cat"]["estados"],
    )
    vent_asistida = _muestrear_binaria(
        rng, _sigmoid(-1.8 + 1.70 * y + 1.25 * (apnea == "SI") + 0.8 * (conciencia == "ESTUPOR_COMA") + 0.6 * imitador)
    )

    return _ensamblar_cohorte_final(
        "paro_respiratorio",
        {
            "grupo_edad": edad,
            "apnea_cat": apnea,
            "rr_cat": rr,
            "spo2_cat": spo2,
            "fc_cat": fc,
            "nivel_conciencia_cat": conciencia,
            "cianosis_cat": cianosis,
            "pulso_cat": pulso,
            "ventilacion_asistida_cat": vent_asistida,
            "causa_precipitante_cat": causa,
        },
        y,
        n_registros,
    )


GENERADORES_SINTETICOS: dict[str, Callable[..., pd.DataFrame]] = {
    "bronquitis_aguda": generar_bronquitis_aguda,
    "laringitis_aguda": generar_laringitis_aguda,
    "covid_19": generar_covid_19,
    "cancer_pulmon": generar_cancer_pulmon,
    "fibrosis_pulmonar": generar_fibrosis_pulmonar,
    "influenza": generar_influenza,
    "bronquiectasias": generar_bronquiectasias,
    "tuberculosis_pulmonar": generar_tuberculosis_pulmonar,
    "derrame_pleural": generar_derrame_pleural,
    "embolia_pulmonar": generar_embolia_pulmonar,
    "sdra": generar_sdra,
    "paro_respiratorio": generar_paro_respiratorio,
}


def exportar_diccionario_sintetico_v1(
    ruta_salida: Path = RUTA_DICCIONARIO_SINTETICO_V1,
) -> Path:
    """Exporta el diccionario versionado v1 de variables sintéticas respiratorias."""
    payload = {
        "version": VERSION_GENERADOR_SINTETICO,
        "fecha_generacion_utc": datetime.now(timezone.utc).isoformat(),
        "origen_datos": "SINTETICO",
        "advertencia": (
            "Diccionario categórico exclusivo para generación y entrenamiento de modelos "
            "sintéticos experimentales (EXPERIMENTAL_EN_MEJORA). Prohibido mezclar con SUSALUD o MIMIC."
        ),
        "modelos_soportados": list(MODELOS_SINTETICOS_DOCE),
        "especificaciones_modelos": {
            m: {
                "nombre": ESPECIFICACIONES_MODELOS_SINTETICOS[m]["nombre"],
                "objetivo": ESPECIFICACIONES_MODELOS_SINTETICOS[m]["objetivo"],
                "regla_cie10": ESPECIFICACIONES_MODELOS_SINTETICOS[m]["regla_cie10"],
                "prevalencia_objetivo": ESPECIFICACIONES_MODELOS_SINTETICOS[m]["prevalencia_objetivo"],
                "predictores": list(ESPECIFICACIONES_MODELOS_SINTETICOS[m]["predictores"]),
                "reglas_generacion": list(ESPECIFICACIONES_MODELOS_SINTETICOS[m]["reglas_generacion"]),
            }
            for m in MODELOS_SINTETICOS_DOCE
        },
        "total_variables_diccionario": len(DICCIONARIO_VARIABLES_SINTETICAS),
        "variables": DICCIONARIO_VARIABLES_SINTETICAS,
    }
    _escritura_atomica_json(ruta_salida, payload)
    return ruta_salida


def _escribir_csv_gz_determinista(df: pd.DataFrame, ruta_destino: Path) -> None:
    ruta_destino.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ruta_destino.with_suffix(".tmp_gz")
    if tmp_path.exists():
        tmp_path.unlink()
    try:
        with open(tmp_path, "wb") as f_raw:
            with gzip.GzipFile(
                filename=ruta_destino.name.removesuffix(".gz"),
                mode="wb",
                fileobj=f_raw,
                mtime=0,
            ) as gz:
                gz.write(df.to_csv(index=False, lineterminator="\n").encode("utf-8"))
        tmp_path.replace(ruta_destino)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def generar_cohorte_modelo_sintetico(
    modelo_id: str,
    n_registros: int = REGISTROS_POR_MODELO_DEFECTO,
    prevalencia_positiva: float | None = None,
    semilla: int = SEMILLA_DEFECTO,
) -> pd.DataFrame:
    clave = str(modelo_id).strip().lower()
    if clave not in GENERADORES_SINTETICOS:
        raise KeyError(f"Modelo sintético desconocido: '{modelo_id}'.")
    prev = (
        float(ESPECIFICACIONES_MODELOS_SINTETICOS[clave]["prevalencia_objetivo"])
        if prevalencia_positiva is None
        else float(prevalencia_positiva)
    )
    return GENERADORES_SINTETICOS[clave](
        n_registros=n_registros,
        prevalencia_positiva=prev,
        semilla=semilla,
    )


def generar_todas_las_cohortes_sinteticas(
    n_registros: int = REGISTROS_POR_MODELO_DEFECTO,
    semilla: int = SEMILLA_DEFECTO,
    ruta_salida: Path = RUTA_DATASETS_SINTETICOS_DEFECTO,
    ruta_diccionario: Path = RUTA_DICCIONARIO_SINTETICO_V1,
    escribir_archivos: bool = True,
) -> dict[str, Any]:
    """Genera las 12 cohortes sintéticas independientes y opcionalmente las persiste en csv.gz."""
    if escribir_archivos:
        exportar_diccionario_sintetico_v1(ruta_diccionario)

    resumen: dict[str, Any] = {}
    for modelo_id in MODELOS_SINTETICOS_DOCE:
        df = generar_cohorte_modelo_sintetico(
            modelo_id=modelo_id,
            n_registros=n_registros,
            semilla=semilla,
        )
        objetivo = ESPECIFICACIONES_MODELOS_SINTETICOS[modelo_id]["objetivo"]
        positivos = int((df[objetivo].astype(str) == "1").sum())
        ruta_csv_gz = ruta_salida / f"cohorte_sintetica_{modelo_id}_v1.csv.gz"
        if escribir_archivos:
            _escribir_csv_gz_determinista(df, ruta_csv_gz)

        resumen[modelo_id] = {
            "registros": int(len(df)),
            "positivos": positivos,
            "prevalencia_observada": round(positivos / max(1, len(df)), 4),
            "predictores": int(len(ESPECIFICACIONES_MODELOS_SINTETICOS[modelo_id]["predictores"])),
            "objetivo": objetivo,
            "archivo": ruta_csv_gz.name if escribir_archivos else None,
        }

    return {
        "version_generador": VERSION_GENERADOR_SINTETICO,
        "semilla": semilla,
        "n_registros_por_modelo": n_registros,
        "total_modelos": len(MODELOS_SINTETICOS_DOCE),
        "modelos": resumen,
    }
