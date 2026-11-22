import gzip
import json
import math
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pgmpy
import sklearn

from app.services.arquitectura_modelos_bayesianos import (
    RUTA_CATALOGO_PREDETERMINADO,
    RUTA_DATASET_PREDETERMINADA,
    RUTA_MODELOS_PREDETERMINADA,
    RUTA_RAIZ_BACKEND,
    DetectorFugaInformacion,
    SelectorEvidencias,
    _convertir_a_nativo,
    _ruta_relativa_segura,
    auditar_calidad_variables,
    calcular_puntuacion_viabilidad,
    calcular_sha256_archivo,
    detectar_columna_paciente,
)
from app.services.integracion_datos_clinicos import (
    COLUMNAS_METADATOS_EPISODIO_V2,
    COLUMNAS_PII_PROHIBIDAS,
    AuditorCohorteRespiratoria,
    CargadorDiagnosticosCIE10,
    CargadorDiccionarioCIE10,
    GeneradorEtiquetasRespiratorias,
    GeneradorManifiestoDataset,
    IntegradorDiagnosticosAdmision,
    NormalizadorCodigoCIE10,
    ValidadorEsquemaFuente,
    ValidadorPrivacidadClinica,
    _detectar_delimitador_y_encoding,
    _escritura_atomica_json,
    _escritura_atomica_texto,
    _iterar_chunks_archivo,
    validar_division_preliminar_por_paciente,
)


RUTA_COHORTE_V2_PREDETERMINADA = (
    RUTA_RAIZ_BACKEND
    / "app"
    / "datasets"
    / "procesados"
    / "prosys_cohorte_respiratoria_v2.csv"
)
RUTA_REPORTES_FASE2B_PREDETERMINADA = RUTA_RAIZ_BACKEND / "reports" / "fase2b"

VERSION_COHORTE_V2 = "2.0.0-fase2b"
VERSION_TRANSFORMADOR_CATEGORIAS = "2.0.0"
VERSION_REGLAS_SINTOMAS = "2.0.0"

MOTIVO_BLOQUEO_FUENTES = (
    "Las tablas reales autorizadas de MIMIC-IV y MIMIC-IV-ED no están disponibles."
)

ESTADOS_TEMPERATURA_V1 = ("35.1-36.0", "36.1-38.0", "DESCONOCIDO")
ESTADOS_TEMPERATURA_V2 = (
    "HIPOTERMIA",
    "NORMAL",
    "FEBRICULA",
    "FIEBRE",
    "FIEBRE_ALTA",
    "DESCONOCIDO",
)

VARIABLES_DISPONIBLES_FUENTES_ACTUALES: dict[str, str] = {
    "grupo_edad": "patients+edstays",
    "sexo_cat": "patients/edstays",
    "temperatura_cat": "triage/vitalsign (v2)",
    "temperatura_cat_v1": "triage/vitalsign (compatibilidad v1)",
    "rr_cat": "triage/vitalsign",
    "spo2_cat": "triage/vitalsign",
    "fc_cat": "triage/vitalsign",
    "pas_cat": "triage/vitalsign",
    "pad_cat": "triage/vitalsign",
    "tos_cat": "triage.chiefcomplaint",
    "disnea_cat": "triage.chiefcomplaint",
    "fiebre_cat": "triage.chiefcomplaint",
    "dolor_toracico_cat": "triage.chiefcomplaint",
    "hipoxia_motivo_cat": "triage.chiefcomplaint",
    "esputo_motivo_cat": "triage.chiefcomplaint",
    "ant_asma": "admissions+diagnoses_icd(<intime)",
    "ant_epoc": "admissions+diagnoses_icd(<intime)",
    "ant_neumonia": "admissions+diagnoses_icd(<intime)",
    "ant_bronquitis_bronquiolitis": "admissions+diagnoses_icd(<intime)",
    "ant_insuficiencia_respiratoria": "admissions+diagnoses_icd(<intime)",
}

VARIABLES_PROBABLEMENTE_AUSENTES: list[dict[str, str]] = [
    {
        "clave_catalogo": "imagen_diagnostica",
        "variable": "imagen diagnóstica",
        "fuente_requerida_no_integrada": "mimic-cxr / radiology notes",
        "manejo_fase2b": "No imputar ni sustituir por reglas; documentar ausencia explícita.",
    },
    {
        "clave_catalogo": "gasometria",
        "variable": "gasometría",
        "fuente_requerida_no_integrada": "hosp/labevents (arterial blood gas)",
        "manejo_fase2b": "No imputar ni sustituir por reglas.",
    },
    {
        "clave_catalogo": "PaO2",
        "variable": "PaO2",
        "fuente_requerida_no_integrada": "hosp/labevents",
        "manejo_fase2b": "No imputar ni sustituir por reglas.",
    },
    {
        "clave_catalogo": "FiO2",
        "variable": "FiO2",
        "fuente_requerida_no_integrada": "icu/chartevents o ed/pyxis/o2",
        "manejo_fase2b": "No imputar ni sustituir por reglas.",
    },
    {
        "clave_catalogo": "PaO2/FiO2",
        "variable": "PaO2/FiO2",
        "fuente_requerida_no_integrada": "hosp/labevents + icu/chartevents",
        "manejo_fase2b": "No imputar ni sustituir por reglas.",
    },
    {
        "clave_catalogo": "ventilacion",
        "variable": "ventilación",
        "fuente_requerida_no_integrada": "icu/procedureevents / chartevents",
        "manejo_fase2b": "No imputar ni sustituir por reglas.",
    },
    {
        "clave_catalogo": "chartevents",
        "variable": "chartevents",
        "fuente_requerida_no_integrada": "mimic-iv/icu/chartevents.csv.gz",
        "manejo_fase2b": "No imputar ni sustituir por reglas.",
    },
    {
        "clave_catalogo": "tabaquismo",
        "variable": "tabaquismo",
        "fuente_requerida_no_integrada": "hosp/omr / discharge notes / chartevents",
        "manejo_fase2b": "Permanece como DESCONOCIDO explícito sin imputación.",
    },
    {
        "clave_catalogo": "tipo_tos",
        "variable": "tipo de tos",
        "fuente_requerida_no_integrada": "icu/chartevents / notas clínicas",
        "manejo_fase2b": "Permanece como DESCONOCIDO explícito sin imputación.",
    },
    {
        "clave_catalogo": "patron_respiratorio",
        "variable": "patrón respiratorio",
        "fuente_requerida_no_integrada": "icu/chartevents",
        "manejo_fase2b": "Permanece como DESCONOCIDO explícito sin imputación.",
    },
    {
        "clave_catalogo": "esfuerzo_respiratorio",
        "variable": "esfuerzo respiratorio",
        "fuente_requerida_no_integrada": "icu/chartevents",
        "manejo_fase2b": "Permanece como DESCONOCIDO explícito sin imputación.",
    },
    {
        "clave_catalogo": "resultados_microbiologicos",
        "variable": "resultados microbiológicos",
        "fuente_requerida_no_integrada": "hosp/microbiologyevents.csv.gz",
        "manejo_fase2b": "No imputar ni sustituir por reglas.",
    },
    {
        "clave_catalogo": "anatomia_patologica",
        "variable": "anatomía patológica",
        "fuente_requerida_no_integrada": "pathology notes / discharge",
        "manejo_fase2b": "No imputar ni sustituir por reglas.",
    },
    {
        "clave_catalogo": "pruebas_moleculares",
        "variable": "pruebas moleculares",
        "fuente_requerida_no_integrada": "hosp/labevents / microbiologyevents (PCR/NAAT)",
        "manejo_fase2b": "No imputar ni sustituir por reglas.",
    },
    {
        "clave_catalogo": "pruebas_funcionales_pulmonares",
        "variable": "pruebas funcionales pulmonares",
        "fuente_requerida_no_integrada": "PFT / notas ambulatorias",
        "manejo_fase2b": "No imputar ni sustituir por reglas.",
    },
]

_ETIQUETAS_VARIABLES_AUSENTES = {
    item["clave_catalogo"]: item for item in VARIABLES_PROBABLEMENTE_AUSENTES
}


def _sanitizar_comando_sin_rutas_absolutas(comando: str) -> str:
    """Elimina rutas absolutas del sistema operativo en cadenas de comando auditadas."""
    if not comando:
        return "python -m app.models.build_respiratory_cohort"

    def _reemplazar_match(match: re.Match[str]) -> str:
        bruto = match.group(0)
        try:
            return _ruta_relativa_segura(Path(bruto))
        except Exception:
            return Path(bruto).name

    sanitizado = re.sub(r"[A-Za-z]:\\[^\s\"']+", _reemplazar_match, comando)
    sanitizado = re.sub(
        r"/(?:Users|home|var|tmp|opt|etc|mnt|app)/[^\s\"']+",
        _reemplazar_match,
        sanitizado,
    )
    return sanitizado


def generar_matriz_disponibilidad_variables(
    catalogo: dict[str, Any],
    calidad_por_col: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Construye la matriz de disponibilidad de variables por candidato:
    | Modelo | Variable | Requerida | Disponible en fuentes actuales | Fuente | Cobertura real | Estado |
    Cuando no existen fuentes reales, cobertura_real es None (null en JSON).
    """
    filas: list[dict[str, Any]] = []
    for enf_id, spec in catalogo.get("enfermedades", {}).items():
        if spec.get("tipo") == "preservado" or spec.get("es_modelo_existente"):
            continue
        vars_req = spec.get("variables_esenciales") or spec.get("variables_evidencia_sugeridas") or []
        for var in vars_req:
            en_actuales = var in VARIABLES_DISPONIBLES_FUENTES_ACTUALES
            if en_actuales:
                fuente = VARIABLES_DISPONIBLES_FUENTES_ACTUALES[var]
                nombre_vis = var
            elif var in _ETIQUETAS_VARIABLES_AUSENTES:
                info_aus = _ETIQUETAS_VARIABLES_AUSENTES[var]
                fuente = info_aus["fuente_requerida_no_integrada"]
                nombre_vis = info_aus["variable"]
            else:
                fuente = "no_disponible_en_fuentes_base"
                nombre_vis = var

            if calidad_por_col is None:
                cobertura_real = None
                estado_var = (
                    "PENDIENTE_FUENTE"
                    if en_actuales
                    else "AUSENTE_EN_TRIAGE_VITALES_BASE"
                )
            else:
                if var in calidad_por_col and en_actuales:
                    falt = float(calidad_por_col[var]["pct_faltantes_total"])
                    cobertura_real = round(max(0.0, 100.0 - falt), 2)
                    estado_var = "DISPONIBLE" if cobertura_real > 0.0 else "SIN_COBERTURA_REAL"
                else:
                    cobertura_real = 0.0 if var in calidad_por_col else None
                    estado_var = "AUSENTE_EN_TRIAGE_VITALES_BASE"

            filas.append(
                {
                    "modelo": enf_id,
                    "variable": nombre_vis,
                    "variable_clave": var,
                    "requerida": True,
                    "disponible_en_fuentes_actuales": en_actuales,
                    "fuente": fuente,
                    "cobertura_real": cobertura_real,
                    "estado": estado_var,
                }
            )
    return filas

FUENTES_MIMIC_FASE2B = {
    "patients": {
        "obligatorio": True,
        "ruta_esperada": "data/mimic/hosp/patients.csv.gz",
        "columnas_requeridas": ["subject_id", "gender", "anchor_age"],
        "descripcion": "Tabla de pacientes MIMIC-IV (sexo, edad ancla, año ancla).",
    },
    "admissions": {
        "obligatorio": True,
        "ruta_esperada": "data/mimic/hosp/admissions.csv.gz",
        "columnas_requeridas": ["subject_id", "hadm_id", "admittime"],
        "descripcion": "Tabla de admisiones hospitalarias MIMIC-IV.",
    },
    "diagnoses": {
        "obligatorio": True,
        "ruta_esperada": "data/mimic/hosp/diagnoses_icd.csv.gz",
        "columnas_requeridas": ["subject_id", "hadm_id", "icd_code", "icd_version"],
        "descripcion": "Diagnósticos hospitalarios codificados ICD-9 / ICD-10.",
    },
    "dictionary": {
        "obligatorio": False,
        "ruta_esperada": "data/mimic/hosp/d_icd_diagnoses.csv.gz",
        "columnas_requeridas": ["icd_code", "icd_version", "long_title"],
        "descripcion": "Diccionario oficial de códigos diagnósticos MIMIC-IV.",
    },
    "edstays": {
        "obligatorio": True,
        "ruta_esperada": "data/mimic/ed/edstays.csv.gz",
        "columnas_requeridas": ["subject_id", "stay_id", "intime"],
        "descripcion": "Estancias en urgencias MIMIC-IV-ED (unidad principal stay_id).",
    },
    "triage": {
        "obligatorio": True,
        "ruta_esperada": "data/mimic/ed/triage.csv.gz",
        "columnas_requeridas": ["subject_id", "stay_id"],
        "descripcion": "Signos vitales y motivo de consulta al triaje de urgencias.",
    },
    "vitalsign": {
        "obligatorio": False,
        "ruta_esperada": "data/mimic/ed/vitalsign.csv.gz",
        "columnas_requeridas": ["subject_id", "stay_id", "charttime"],
        "descripcion": "Serie temporal de signos vitales en urgencias (respaldo temprano).",
    },
}

COLUMNAS_CALIDAD_VITALES_2B = {
    "fuente_signos_vitales",
    "cobertura_signos_vitales",
    "cantidad_signos_disponibles",
    "tiempo_desde_ingreso_min",
    "criterio_inclusion_cohorte",
    "regla_sintomas_version",
    "version_categorias_clinicas",
}


class TransformadorCategoriasClinicas:
    """
    Transformador versionado de variables clínicas continuas a categorías discretas.
    Mantiene compatibilidad con v1 ('v1') e incorpora rangos completos en 'v2'
    (corrigiendo especialmente temperatura_cat: hipotermia, normal, febrícula, fiebre, fiebre alta).
    """

    VERSION = VERSION_TRANSFORMADOR_CATEGORIAS

    @staticmethod
    def _a_float_valido(valor: Any) -> float | None:
        if valor is None or valor is pd.NA:
            return None
        try:
            num = float(valor)
        except (TypeError, ValueError):
            return None
        if math.isnan(num) or math.isinf(num):
            return None
        return num

    @classmethod
    def normalizar_temperatura_celsius(cls, valor: Any) -> float | None:
        """
        Normaliza temperatura a grados Celsius aceptando °F (típico MIMIC-IV-ED: 50-115 °F)
        y °C (25-45 °C). Valores fuera de rango fisiológico se descartan como None.
        """
        num = cls._a_float_valido(valor)
        if num is None:
            return None
        if 50.0 <= num <= 115.0:
            celsius = (num - 32.0) * 5.0 / 9.0
        elif 25.0 <= num <= 45.0:
            celsius = num
        else:
            return None
        if 25.0 <= celsius <= 45.0:
            return round(celsius, 2)
        return None

    @classmethod
    def categorizar_temperatura(cls, valor: Any, version: str = "v2") -> str:
        c = cls.normalizar_temperatura_celsius(valor)
        if c is None:
            return "DESCONOCIDO"
        if version == "v1":
            if 35.1 <= c <= 36.0:
                return "35.1-36.0"
            if 36.1 <= c <= 38.0:
                return "36.1-38.0"
            return "DESCONOCIDO"

        # Versión v2 corregida (Paso 5): rangos clínicos completos
        if c < 36.0:
            return "HIPOTERMIA"
        if c < 37.5:
            return "NORMAL"
        if c < 38.0:
            return "FEBRICULA"
        if c < 39.0:
            return "FIEBRE"
        return "FIEBRE_ALTA"

    @classmethod
    def categorizar_rr(cls, valor: Any, version: str = "v2") -> str:
        num = cls._a_float_valido(valor)
        if num is None or not (4.0 <= num <= 80.0):
            return "DESCONOCIDO"
        if num < 12.0:
            return "<=11" if version == "v2" else "DESCONOCIDO"
        if num <= 20.0:
            return "12-20"
        if num <= 24.0:
            return "21-24"
        return ">=25"

    @classmethod
    def categorizar_spo2(cls, valor: Any, version: str = "v2") -> str:
        num = cls._a_float_valido(valor)
        if num is None or not (50.0 <= num <= 100.0):
            return "DESCONOCIDO"
        if num <= 91.0:
            return "<=91"
        if num <= 93.0:
            return "92-93"
        if num <= 95.0:
            return "94-95"
        return ">=96"

    @classmethod
    def categorizar_fc(cls, valor: Any, version: str = "v2") -> str:
        num = cls._a_float_valido(valor)
        if num is None or not (20.0 <= num <= 250.0):
            return "DESCONOCIDO"
        if num <= 40.0:
            return "<=40" if version == "v2" else "DESCONOCIDO"
        if num <= 50.0:
            return "41-50"
        if num <= 90.0:
            return "51-90"
        if num <= 110.0:
            return "91-110"
        if num <= 130.0:
            return "111-130"
        return ">=131"

    @classmethod
    def categorizar_pas(cls, valor: Any, version: str = "v2") -> str:
        num = cls._a_float_valido(valor)
        if num is None or not (40.0 <= num <= 300.0):
            return "DESCONOCIDO"
        if num <= 90.0:
            return "<=90"
        if num <= 100.0:
            return "91-100"
        if num <= 110.0:
            return "101-110"
        if num <= 219.0:
            return "111-219"
        return ">=220" if version == "v2" else "DESCONOCIDO"

    @classmethod
    def categorizar_pad(cls, valor: Any) -> str:
        num = cls._a_float_valido(valor)
        if num is None or not (20.0 <= num <= 180.0):
            return "DESCONOCIDO"
        if num < 60.0:
            return "<60"
        if num < 90.0:
            return "60-89"
        if num < 120.0:
            return "90-119"
        return ">=120"

    @classmethod
    def categorizar_edad(cls, valor: Any) -> str:
        num = cls._a_float_valido(valor)
        if num is None or num < 0 or num > 120:
            return "DESCONOCIDO"
        if num < 18:
            return "<18"
        if num <= 39:
            return "18-39"
        if num <= 64:
            return "40-64"
        return "65+"

    @classmethod
    def categorizar_sexo(cls, valor: Any) -> str:
        if valor is None or valor is pd.NA:
            return "DESCONOCIDO"
        txt = str(valor).strip().upper()
        if txt in {"F", "FEMALE", "FEMENINO", "MUJER"}:
            return "F"
        if txt in {"M", "MALE", "MASCULINO", "HOMBRE"}:
            return "M"
        return "DESCONOCIDO"

    @classmethod
    def normalizar_temperatura_v1_segura(cls, valor: Any) -> str:
        """
        Garantiza compatibilidad estricta con los PKL v1 actuales:
        solo retorna estados presentes en sus CPD ('35.1-36.0', '36.1-38.0', 'DESCONOCIDO').
        """
        if isinstance(valor, str):
            val_up = valor.strip().upper()
            if val_up in ESTADOS_TEMPERATURA_V1:
                return val_up
            if val_up in {"HIPOTERMIA", "NORMAL", "FEBRICULA", "FIEBRE", "FIEBRE_ALTA"}:
                return "DESCONOCIDO"
        return cls.categorizar_temperatura(valor, version="v1")

    @classmethod
    def extraer_evidencias_compatibles_v1(cls, fila: dict[str, Any]) -> dict[str, Any]:
        """
        Extrae un diccionario de evidencias seguro para los 4 modelos v1 existentes,
        utilizando temperatura_cat_v1 y bloqueando estados v2 incompatibles con sus CPD.
        """
        evidencias: dict[str, Any] = {}
        claves_v1 = (
            "grupo_edad",
            "sexo_cat",
            "tos_cat",
            "disnea_cat",
            "fiebre_cat",
            "dolor_toracico_cat",
            "hipoxia_motivo_cat",
            "rr_cat",
            "spo2_cat",
            "fc_cat",
            "pas_cat",
            "ant_asma",
            "ant_epoc",
            "ant_neumonia",
            "ant_insuficiencia_respiratoria",
        )
        for clave in claves_v1:
            if clave in fila and fila[clave] is not None and not pd.isna(fila[clave]):
                evidencias[clave] = str(fila[clave])

        if "temperatura_cat_v1" in fila and fila["temperatura_cat_v1"] is not None:
            evidencias["temperatura_cat"] = cls.normalizar_temperatura_v1_segura(
                fila["temperatura_cat_v1"]
            )
        elif "temperature" in fila and fila["temperature"] is not None and not pd.isna(fila["temperature"]):
            evidencias["temperatura_cat"] = cls.categorizar_temperatura(
                fila["temperature"], version="v1"
            )
        elif "temperatura_cat" in fila and fila["temperatura_cat"] is not None:
            evidencias["temperatura_cat"] = cls.normalizar_temperatura_v1_segura(
                fila["temperatura_cat"]
            )
        return evidencias


class ExtractorSintomasTriaje:
    """
    Extrae variables sintomáticas estructuradas exclusivamente desde chiefcomplaint de triaje.
    Utiliza límites de palabra, variantes inglés/español y detección de negaciones.
    No interpreta acrónimos ambiguos como PE o ILI ni genera etiquetas diagnósticas.
    """

    VERSION = VERSION_REGLAS_SINTOMAS

    PATRON_NEGACION = re.compile(
        r"\b(?:no|denies|denied|without|w/o|negative\s+for|neg\s+for|neg|sin|niega)\s*$",
        flags=re.IGNORECASE,
    )

    REGLAS: dict[str, dict[str, Any]] = {
        "tos_cat": {
            "descripcion": "Tos referida en motivo de consulta (triaje).",
            "patron": r"\b(?:cough|coughing|productive\s+cough|dry\s+cough|tos)\b",
            "valor_ausente": "DESCONOCIDO",
        },
        "disnea_cat": {
            "descripcion": "Disnea o dificultad respiratoria en triaje.",
            "patron": r"\b(?:dyspnea|dyspneic|shortness\s+of\s+breath|sob|difficulty\s+breathing|breathlessness|short\s+of\s+breath|disnea|falta\s+de\s+aire)\b",
            "valor_ausente": "DESCONOCIDO",
        },
        "fiebre_cat": {
            "descripcion": "Fiebre o escalofríos febriles referidos en triaje.",
            "patron": r"\b(?:fever|fevers|febrile|pyrexia|fiebre)\b",
            "valor_ausente": "NO",
        },
        "dolor_toracico_cat": {
            "descripcion": "Dolor torácico o pleurítico referido en triaje.",
            "patron": r"\b(?:chest\s+pain|chest\s+tightness|chest\s+pressure|pleuritic\s+pain|dolor\s+toracico|dolor\s+de\s+pecho)\b",
            "valor_ausente": "NO",
        },
        "hipoxia_motivo_cat": {
            "descripcion": "Hipoxia o desaturación mencionada explícitamente en triaje.",
            "patron": r"\b(?:hypoxia|hypoxemia|desaturation|low\s+o2|low\s+spo2|low\s+oxygen|hipoxia|desaturacion)\b",
            "valor_ausente": "NO",
        },
        "esputo_motivo_cat": {
            "descripcion": "Producción de esputo o tos productiva documentada en triaje.",
            "patron": r"\b(?:sputum|productive\s+cough|phlegm|hemoptysis|esputo|flema)\b",
            "valor_ausente": "DESCONOCIDO",
        },
    }

    def __init__(self) -> None:
        self._compiladas = {
            col: re.compile(cfg["patron"], flags=re.IGNORECASE)
            for col, cfg in self.REGLAS.items()
        }

    def extraer_fila(self, chiefcomplaint: Any) -> dict[str, str]:
        if chiefcomplaint is None or chiefcomplaint is pd.NA or (
            isinstance(chiefcomplaint, float) and math.isnan(chiefcomplaint)
        ):
            return {col: "DESCONOCIDO" for col in self.REGLAS}

        texto = str(chiefcomplaint).strip()
        if not texto or texto.upper() in {"UNKNOWN", "UNKNOWN-CC", "NA", "N/A"}:
            return {col: "DESCONOCIDO" for col in self.REGLAS}

        # Separar por cláusulas para acotar el alcance de las negaciones
        clausulas = [c.strip() for c in re.split(r"[,;/.]+", texto) if c.strip()]
        resultado: dict[str, str] = {}

        for col, patron in self._compiladas.items():
            estado = self.REGLAS[col]["valor_ausente"]
            encontrado_pos = False
            encontrado_neg = False

            for clausula in clausulas:
                for match in patron.finditer(clausula):
                    prefijo = clausula[max(0, match.start() - 28) : match.start()]
                    if self.PATRON_NEGACION.search(prefijo):
                        encontrado_neg = True
                    else:
                        encontrado_pos = True

            if encontrado_pos:
                estado = "SI"
            elif encontrado_neg:
                estado = "NO"
            resultado[col] = estado

        return resultado

    def exportar_documentacion_reglas(self) -> dict[str, Any]:
        return {
            "version_reglas": self.VERSION,
            "acronimos_ambiguos_excluidos": ["PE", "ILI", "CP", "SOB+sin_contexto_dx"],
            "manejo_negaciones": "Ventana léxica previa de hasta 28 caracteres dentro de la misma cláusula (no/denies/without/w/o/negative for/sin/niega).",
            "reglas": self.REGLAS,
        }


class ValidadorFuentesMimic:
    """Valida existencia, formato, gzip, codificación, esquema, integridad y SHA-256 de MIMIC-IV / ED."""

    MARCADORES_HTML = (b"<!doctype html", b"<html", b"<head", b"<body", b"<title", b"<?xml")
    CODIFICACIONES_VALIDAS = ("utf-8-sig", "utf-8", "latin-1")

    @staticmethod
    def _es_ruta_dentro_workspace(ruta: Path, workspace: Path) -> bool:
        try:
            ruta.resolve().relative_to(workspace.resolve())
            return True
        except ValueError:
            return False

    @classmethod
    def _verificar_archivo_tecnico(cls, ruta: Path) -> dict[str, Any]:
        """Verifica tamaño > 0, legibilidad gzip, ausencia de HTML disfrazado y codificación."""
        tam = int(ruta.stat().st_size)
        if tam <= 0:
            return {"ok": False, "motivo": "archivo_vacio", "encoding": None}

        if ruta.name.lower().endswith(".xlsx"):
            with open(ruta, "rb") as fb:
                inicio = fb.read(512).lstrip().lower()
            if any(inicio.startswith(m) for m in cls.MARCADORES_HTML):
                return {"ok": False, "motivo": "archivo_html_renombrado_no_es_datos", "encoding": None}
            try:
                pd.read_excel(ruta, nrows=0)
            except Exception as exc:
                return {"ok": False, "motivo": f"xlsx_ilegible:{type(exc).__name__}", "encoding": None}
            return {"ok": True, "motivo": None, "encoding": "xlsx"}

        try:
            if ruta.name.lower().endswith(".gz"):
                with gzip.open(ruta, "rb") as fg:
                    muestra_bytes = fg.read(2048)
            else:
                with open(ruta, "rb") as fb:
                    muestra_bytes = fb.read(2048)
        except Exception as exc:
            return {"ok": False, "motivo": f"gzip_o_archivo_corrupto:{type(exc).__name__}", "encoding": None}

        if not muestra_bytes.strip():
            return {"ok": False, "motivo": "archivo_sin_contenido_tabular", "encoding": None}

        muestra_lower = muestra_bytes.lstrip().lower()
        if any(m in muestra_lower[:512] for m in cls.MARCADORES_HTML):
            return {"ok": False, "motivo": "archivo_html_renombrado_no_es_csv", "encoding": None}

        encoding_detectado = None
        for enc in cls.CODIFICACIONES_VALIDAS:
            try:
                muestra_bytes.decode(enc)
                encoding_detectado = enc
                break
            except UnicodeDecodeError:
                continue
        if encoding_detectado is None:
            return {"ok": False, "motivo": "codificacion_no_legible", "encoding": None}

        return {"ok": True, "motivo": None, "encoding": encoding_detectado}

    @staticmethod
    def _leer_encabezado(ruta: Path) -> list[str]:
        if ruta.name.lower().endswith(".xlsx"):
            return list(pd.read_excel(ruta, nrows=0).columns)
        enc, sep = _detectar_delimitador_y_encoding(ruta)
        return list(pd.read_csv(ruta, encoding=enc, sep=sep, compression="infer", nrows=0).columns)

    @staticmethod
    def _leer_muestra(ruta: Path, nrows: int = 5000) -> pd.DataFrame:
        if ruta.name.lower().endswith(".xlsx"):
            return pd.read_excel(ruta, nrows=nrows)
        enc, sep = _detectar_delimitador_y_encoding(ruta)
        return pd.read_csv(
            ruta, encoding=enc, sep=sep, compression="infer", nrows=nrows, low_memory=False
        )

    @classmethod
    def validar(cls, rutas: dict[str, Path | None]) -> dict[str, Any]:
        encontradas: list[dict[str, Any]] = []
        faltantes: list[dict[str, Any]] = []
        errores_esquema: list[str] = []
        columnas_por_fuente: dict[str, list[str]] = {}
        obligatorias_ok = True
        alguna_existente_invalida = False

        for rol, spec in FUENTES_MIMIC_FASE2B.items():
            ruta = rutas.get(rol)
            if ruta is not None and ruta.exists() and ruta.is_file():
                chequeo = cls._verificar_archivo_tecnico(ruta)
                if not chequeo["ok"]:
                    alguna_existente_invalida = True
                    obligatorias_ok = False
                    errores_esquema.append(
                        f"Fuente '{rol}' ({ruta.name}) inválida: {chequeo['motivo']}"
                    )
                    continue

                try:
                    cols_raw = cls._leer_encabezado(ruta)
                except Exception as exc:
                    alguna_existente_invalida = True
                    obligatorias_ok = False
                    errores_esquema.append(
                        f"Fuente '{rol}' ({ruta.name}) sin encabezado legible: {type(exc).__name__}"
                    )
                    continue

                cols_lower = {c.strip().lower() for c in cols_raw}
                falt_cols = [c for c in spec["columnas_requeridas"] if c.lower() not in cols_lower]
                if falt_cols:
                    alguna_existente_invalida = True
                    errores_esquema.append(
                        f"Fuente '{rol}' ({ruta.name}) carece de columnas requeridas: {falt_cols}"
                    )
                    if spec["obligatorio"]:
                        obligatorias_ok = False
                cols_seguras = [c for c in cols_raw if c.strip().lower() not in COLUMNAS_PII_PROHIBIDAS]
                columnas_por_fuente[rol] = cols_seguras
                encontradas.append(
                    {
                        "rol": rol,
                        "obligatorio": spec["obligatorio"],
                        "ruta_relativa": _ruta_relativa_segura(ruta),
                        "sha256": calcular_sha256_archivo(ruta),
                        "tamano_bytes": int(ruta.stat().st_size),
                        "encoding": chequeo["encoding"],
                        "columnas_detectadas": cols_seguras,
                    }
                )
            else:
                if spec["obligatorio"]:
                    obligatorias_ok = False
                faltantes.append(
                    {
                        "rol": rol,
                        "obligatorio": spec["obligatorio"],
                        "ruta_esperada": (
                            _ruta_relativa_segura(ruta) if ruta is not None else spec["ruta_esperada"]
                        ),
                        "columnas_requeridas": spec["columnas_requeridas"],
                        "descripcion": spec["descripcion"],
                    }
                )

        # Detección de versión MIMIC-IV / MIMIC-IV-ED por esquema real
        version_mimic_hosp = "NO_DETECTADA"
        if "patients" in columnas_por_fuente or "admissions" in columnas_por_fuente:
            cols_adm = {c.lower() for c in columnas_por_fuente.get("admissions", [])}
            cols_pat = {c.lower() for c in columnas_por_fuente.get("patients", [])}
            if "race" in cols_adm or "anchor_year_group" in cols_pat:
                version_mimic_hosp = "MIMIC-IV v2.x/v3.x"
            else:
                version_mimic_hosp = "MIMIC-IV compatible"

        version_mimic_ed = "NO_DETECTADA"
        if "edstays" in columnas_por_fuente:
            cols_ed = {c.lower() for c in columnas_por_fuente.get("edstays", [])}
            if "arrival_transport" in cols_ed or "disposition" in cols_ed:
                version_mimic_ed = "MIMIC-IV-ED v2.x"
            else:
                version_mimic_ed = "MIMIC-IV-ED compatible"

        hay_faltantes_obligatorias = any(f["obligatorio"] for f in faltantes)
        if alguna_existente_invalida or errores_esquema:
            estado = "FUENTES_INVALIDAS"
        elif hay_faltantes_obligatorias or not obligatorias_ok:
            estado = "BLOQUEADO_POR_FUENTE"
        else:
            estado = "FUENTES_VALIDADAS"

        return {
            "disponible": estado == "FUENTES_VALIDADAS",
            "estado_general": estado,
            "version_mimic_hosp": version_mimic_hosp,
            "version_mimic_ed": version_mimic_ed,
            "fuentes_encontradas": encontradas,
            "fuentes_faltantes": faltantes,
            "errores_esquema": errores_esquema,
            "columnas_por_fuente": columnas_por_fuente,
        }

    @classmethod
    def prevalidar_fuentes(
        cls,
        rutas: dict[str, Path | None],
        output_path: Path,
        catalogo_path: Path,
        reports_dir: Path,
        force: bool = False,
        workspace_permitido: Path = RUTA_RAIZ_BACKEND,
        max_filas_muestra: int = 5000,
    ) -> dict[str, Any]:
        """
        Ejecuta los 15 controles técnicos de prevalidación sin construir cohorte,
        sin escribir manifest definitivo, sin crear PKL y sin exponer rutas absolutas ni PII.
        """
        validacion_base = cls.validar(rutas)
        errores_seguridad: list[str] = []
        errores_integridad: list[str] = []
        advertencias: list[str] = []

        # 13 y 14. Verificar que todas las rutas estén dentro del workspace permitido y no sobrescribir
        rutas_a_verificar: list[tuple[str, Path]] = [
            ("salida", output_path),
            ("reportes", reports_dir),
        ]
        for rol, r in rutas.items():
            if r is not None:
                rutas_a_verificar.append((f"fuente:{rol}", r))

        for etiqueta, r in rutas_a_verificar:
            if not cls._es_ruta_dentro_workspace(r, workspace_permitido):
                errores_seguridad.append(
                    f"Ruta '{etiqueta}' ({r.name}) fuera del workspace permitido."
                )

        if not (
            cls._es_ruta_dentro_workspace(catalogo_path, workspace_permitido)
            or cls._es_ruta_dentro_workspace(catalogo_path, RUTA_RAIZ_BACKEND)
        ):
            errores_seguridad.append(
                f"Ruta 'catalogo' ({catalogo_path.name}) fuera del workspace permitido."
            )

        if not catalogo_path.exists():
            errores_integridad.append(f"No existe el catálogo '{catalogo_path.name}'.")

        if output_path.resolve() == RUTA_DATASET_PREDETERMINADA.resolve():
            errores_seguridad.append("Prohibido sobrescribir prosys_dataset_final_v1.csv.")
        elif output_path.exists() and not force:
            errores_integridad.append(
                f"La salida '{output_path.name}' ya existe; requiere --force para sobrescribir."
            )

        # 12. Espacio disponible en disco
        ancla_disco = output_path.parent
        while not ancla_disco.exists() and ancla_disco != ancla_disco.parent:
            ancla_disco = ancla_disco.parent
        uso_disco = shutil.disk_usage(str(ancla_disco if ancla_disco.exists() else workspace_permitido))
        libre_mb = round(uso_disco.free / (1024 * 1024), 2)
        espacio_ok = libre_mb >= 100.0
        if not espacio_ok:
            errores_integridad.append(
                f"Espacio insuficiente en disco ({libre_mb} MB < 100 MB requeridos)."
            )

        duplicados_resumen: dict[str, int] = {}
        tipos_id_resumen: dict[str, dict[str, Any]] = {}
        disponibilidad_icd10: dict[str, Any] = {
            "icd10_disponible": None,
            "filas_muestra": None,
            "filas_icd10_muestra": None,
            "filas_icd9_muestra": None,
        }
        correspondencia_tablas: dict[str, Any] = {
            "edstays_vs_patients_pct": None,
            "edstays_vs_triage_pct": None,
            "edstays_con_hadm_en_admissions_pct": None,
            "admissions_con_diagnoses_pct": None,
        }

        # Si las fuentes pasaron el chequeo técnico de encabezados, inspeccionar muestra segura
        if validacion_base["disponible"]:
            muestras: dict[str, pd.DataFrame] = {}
            for rol in ("patients", "admissions", "diagnoses", "edstays", "triage", "vitalsign"):
                ruta = rutas.get(rol)
                if ruta is not None and ruta.exists():
                    try:
                        df_m = cls._leer_muestra(ruta, nrows=max_filas_muestra)
                        df_m, _ = ValidadorPrivacidadClinica.detectar_y_eliminar_pii(df_m)
                        df_m.columns = [c.strip().lower() for c in df_m.columns]
                        muestras[rol] = df_m
                    except Exception as exc:
                        errores_integridad.append(
                            f"Error al leer muestra de '{rol}' ({ruta.name}): {type(exc).__name__}"
                        )

            # 8 y 9. Tipos de identificadores y duplicados relevantes (solo agregados)
            claves_duplicado = {
                "patients": ["subject_id"],
                "admissions": ["subject_id", "hadm_id"],
                "edstays": ["stay_id"],
                "triage": ["stay_id"],
            }
            for rol, df_m in muestras.items():
                info_tipos: dict[str, Any] = {}
                for col_id in ("subject_id", "hadm_id", "stay_id"):
                    if col_id in df_m.columns:
                        no_nulos = df_m[col_id].dropna()
                        conv = pd.to_numeric(no_nulos, errors="coerce")
                        invalidos = int(conv.isna().sum())
                        no_enteros = int(((conv.dropna() % 1) != 0).sum()) if invalidos < len(no_nulos) else 0
                        total_invalidos_id = invalidos + no_enteros
                        info_tipos[col_id] = {
                            "no_nulos_muestra": int(len(no_nulos)),
                            "invalidos": total_invalidos_id,
                            "valido": total_invalidos_id == 0,
                        }
                        if total_invalidos_id > 0:
                            errores_integridad.append(
                                f"Identificador '{col_id}' en '{rol}' contiene {total_invalidos_id} valores no enteros."
                            )
                tipos_id_resumen[rol] = info_tipos

                cols_dup = claves_duplicado.get(rol)
                if cols_dup and all(c in df_m.columns for c in cols_dup):
                    dups = int(df_m.duplicated(subset=cols_dup).sum())
                    duplicados_resumen[rol] = dups
                    if dups > 0:
                        advertencias.append(
                            f"Fuente '{rol}' presenta {dups} claves duplicadas en muestra."
                        )

            # 10. Disponibilidad ICD-10 en muestra de diagnoses
            if "diagnoses" in muestras:
                df_dx = muestras["diagnoses"]
                if df_dx.empty:
                    errores_integridad.append("Tabla 'diagnoses' está vacía sin filas de datos.")
                else:
                    ver = pd.to_numeric(df_dx.get("icd_version"), errors="coerce")
                    n10 = int((ver == 10).sum())
                    n9 = int((ver == 9).sum())
                    disponibilidad_icd10 = {
                        "icd10_disponible": n10 > 0,
                        "filas_muestra": int(len(df_dx)),
                        "filas_icd10_muestra": n10,
                        "filas_icd9_muestra": n9,
                    }
                    if n10 == 0:
                        errores_integridad.append(
                            "No se detectaron códigos ICD-10 (icd_version == 10) en la muestra de 'diagnoses'."
                        )

            # 11. Correspondencia mínima entre tablas en la muestra
            if "edstays" in muestras and not muestras["edstays"].empty:
                ed = muestras["edstays"]
                ed_subj = set(pd.to_numeric(ed["subject_id"], errors="coerce").dropna().astype(int))
                ed_stay = set(pd.to_numeric(ed["stay_id"], errors="coerce").dropna().astype(int))

                if "patients" in muestras and not muestras["patients"].empty:
                    pat_subj = set(
                        pd.to_numeric(muestras["patients"]["subject_id"], errors="coerce")
                        .dropna()
                        .astype(int)
                    )
                    pct_ep = round((len(ed_subj & pat_subj) / len(ed_subj)) * 100.0, 2) if ed_subj else 0.0
                    correspondencia_tablas["edstays_vs_patients_pct"] = pct_ep
                    if pct_ep == 0.0:
                        errores_integridad.append(
                            "Cero coincidencia entre subject_id de 'edstays' y 'patients'."
                        )

                if "triage" in muestras and not muestras["triage"].empty:
                    tri_stay = set(
                        pd.to_numeric(muestras["triage"]["stay_id"], errors="coerce")
                        .dropna()
                        .astype(int)
                    )
                    pct_et = round((len(ed_stay & tri_stay) / len(ed_stay)) * 100.0, 2) if ed_stay else 0.0
                    correspondencia_tablas["edstays_vs_triage_pct"] = pct_et
                    if pct_et == 0.0:
                        errores_integridad.append(
                            "Cero coincidencia entre stay_id de 'edstays' y 'triage'."
                        )

                if "admissions" in muestras and not muestras["admissions"].empty and "hadm_id" in ed.columns:
                    ed_adm_pairs = {
                        (int(s), int(h))
                        for s, h in zip(
                            pd.to_numeric(ed["subject_id"], errors="coerce"),
                            pd.to_numeric(ed["hadm_id"], errors="coerce"),
                        )
                        if pd.notna(s) and pd.notna(h)
                    }
                    adm_df = muestras["admissions"]
                    adm_pairs = {
                        (int(s), int(h))
                        for s, h in zip(
                            pd.to_numeric(adm_df["subject_id"], errors="coerce"),
                            pd.to_numeric(adm_df["hadm_id"], errors="coerce"),
                        )
                        if pd.notna(s) and pd.notna(h)
                    }
                    if ed_adm_pairs:
                        pct_ea = round((len(ed_adm_pairs & adm_pairs) / len(ed_adm_pairs)) * 100.0, 2)
                        correspondencia_tablas["edstays_con_hadm_en_admissions_pct"] = pct_ea
                        if pct_ea == 0.0:
                            errores_integridad.append(
                                "Cero coincidencia (subject_id, hadm_id) entre 'edstays' y 'admissions'."
                            )

                if "diagnoses" in muestras and "admissions" in muestras and not muestras["diagnoses"].empty:
                    dx_df = muestras["diagnoses"]
                    adm_df = muestras["admissions"]
                    dx_pairs = {
                        (int(s), int(h))
                        for s, h in zip(
                            pd.to_numeric(dx_df["subject_id"], errors="coerce"),
                            pd.to_numeric(dx_df["hadm_id"], errors="coerce"),
                        )
                        if pd.notna(s) and pd.notna(h)
                    }
                    adm_pairs = {
                        (int(s), int(h))
                        for s, h in zip(
                            pd.to_numeric(adm_df["subject_id"], errors="coerce"),
                            pd.to_numeric(adm_df["hadm_id"], errors="coerce"),
                        )
                        if pd.notna(s) and pd.notna(h)
                    }
                    if adm_pairs:
                        pct_ad = round((len(dx_pairs & adm_pairs) / len(adm_pairs)) * 100.0, 2)
                        correspondencia_tablas["admissions_con_diagnoses_pct"] = pct_ad
                        if pct_ad == 0.0:
                            errores_integridad.append(
                                "Cero correspondencia (subject_id, hadm_id) entre 'admissions' y 'diagnoses'."
                            )

        todos_errores = validacion_base["errores_esquema"] + errores_seguridad + errores_integridad
        hay_faltantes_obligatorias = any(f["obligatorio"] for f in validacion_base["fuentes_faltantes"])

        if validacion_base["estado_general"] == "FUENTES_INVALIDAS" or todos_errores:
            if hay_faltantes_obligatorias and not validacion_base["errores_esquema"] and not errores_integridad and not errores_seguridad:
                estado_final = "BLOQUEADO_POR_FUENTE"
                codigo_salida = 2
            elif hay_faltantes_obligatorias and validacion_base["fuentes_encontradas"] == [] and not errores_seguridad and not errores_integridad:
                estado_final = "BLOQUEADO_POR_FUENTE"
                codigo_salida = 2
            else:
                estado_final = "FUENTES_INVALIDAS"
                codigo_salida = 3
        elif hay_faltantes_obligatorias:
            estado_final = "BLOQUEADO_POR_FUENTE"
            codigo_salida = 2
        else:
            estado_final = "FUENTES_VALIDAS"
            codigo_salida = 0

        reporte = {
            "fecha_validacion_utc": datetime.now(timezone.utc).isoformat(),
            "modo": "validate-only",
            "estado_general": estado_final,
            "codigo_salida": codigo_salida,
            "cohorte_construida": False,
            "manifest_definitivo_generado": False,
            "pkl_creados": 0,
            "motivo_bloqueo": (
                MOTIVO_BLOQUEO_FUENTES if estado_final == "BLOQUEADO_POR_FUENTE" else None
            ),
            "version_mimic_hosp": validacion_base["version_mimic_hosp"],
            "version_mimic_ed": validacion_base["version_mimic_ed"],
            "fuentes_encontradas": validacion_base["fuentes_encontradas"],
            "fuentes_faltantes": validacion_base["fuentes_faltantes"],
            "espacio_disco": {
                "libre_mb": libre_mb,
                "minimo_requerido_mb": 100.0,
                "suficiente": espacio_ok,
            },
            "duplicados_clave_muestra": duplicados_resumen if validacion_base["disponible"] else None,
            "tipos_identificadores": tipos_id_resumen if validacion_base["disponible"] else None,
            "disponibilidad_icd10": disponibilidad_icd10,
            "correspondencia_tablas_muestra": correspondencia_tablas,
            "errores_esquema": validacion_base["errores_esquema"],
            "errores_integridad": errores_integridad,
            "errores_seguridad": errores_seguridad,
            "advertencias": advertencias,
            "sin_datos_personales": True,
            "sin_rutas_absolutas": True,
        }
        return reporte


class ExtractorSignosVitalesTempranos:
    """
    Combina signos vitales de triaje (prioridad 1) con el primer registro temporal válido
    de vitalsign (prioridad 2) evitando estrictamente fuga temporal posterior al egreso/24h.
    """

    VITALES_CORE = ("temperature", "heartrate", "resprate", "o2sat", "sbp")
    VITALES_TODOS = ("temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp")

    @staticmethod
    def _es_fisiologico(campo: str, val: Any) -> float | None:
        num = TransformadorCategoriasClinicas._a_float_valido(val)
        if num is None:
            return None
        if campo == "temperature":
            return TransformadorCategoriasClinicas.normalizar_temperatura_celsius(num)
        rangos = {
            "heartrate": (20.0, 250.0),
            "resprate": (4.0, 80.0),
            "o2sat": (50.0, 100.0),
            "sbp": (40.0, 300.0),
            "dbp": (20.0, 180.0),
        }
        lo, hi = rangos[campo]
        return round(num, 2) if lo <= num <= hi else None

    def extraer(
        self,
        df_stays: pd.DataFrame,
        ruta_triage: Path,
        ruta_vitalsign: Path | None,
        chunksize: int = 50000,
    ) -> dict[str, Any]:
        stays_ids = set(df_stays["stay_id"].astype(int).tolist())
        intime_por_stay = {
            int(f["stay_id"]): pd.to_datetime(f["intime"], errors="coerce")
            for _, f in df_stays.iterrows()
        }
        outtime_por_stay = {
            int(f["stay_id"]): pd.to_datetime(f["outtime"], errors="coerce")
            if ("outtime" in df_stays.columns and pd.notna(f.get("outtime")))
            else pd.NaT
            for _, f in df_stays.iterrows()
        }
        disch_por_stay = {
            int(f["stay_id"]): pd.to_datetime(f["dischtime"], errors="coerce")
            if ("dischtime" in df_stays.columns and pd.notna(f.get("dischtime")))
            else pd.NaT
            for _, f in df_stays.iterrows()
        }

        # 1. Cargar triaje (prioridad 1) por chunks
        triage_por_stay: dict[int, dict[str, Any]] = {}
        filas_triage_leidas = 0
        for chunk in _iterar_chunks_archivo(ruta_triage, chunksize=chunksize):
            filas_triage_leidas += int(len(chunk))
            chunk, _ = ValidadorPrivacidadClinica.detectar_y_eliminar_pii(chunk)
            chunk.columns = [c.strip().lower() for c in chunk.columns]
            if "stay_id" not in chunk.columns:
                continue
            chunk["stay_id"] = pd.to_numeric(chunk["stay_id"], errors="coerce")
            sub = chunk[chunk["stay_id"].isin(stays_ids)]
            for _, f in sub.iterrows():
                sid = int(f["stay_id"])
                if sid in triage_por_stay:
                    continue
                registro: dict[str, Any] = {
                    "chiefcomplaint": f.get("chiefcomplaint") if "chiefcomplaint" in f else None
                }
                for campo in self.VITALES_TODOS:
                    registro[campo] = self._es_fisiologico(campo, f.get(campo)) if campo in f else None
                triage_por_stay[sid] = registro

        # 2. Cargar vitalsign (prioridad 2: primer valor temporal válido sin fuga)
        # Guarda por stay_id -> campo -> (charttime, valor) más temprano dentro de la ventana temprana
        vital_temprano: dict[int, dict[str, tuple[pd.Timestamp, float]]] = {}
        auditoria_temporal = {
            "filas_triage_leidas": filas_triage_leidas,
            "stays_con_triage": len(triage_por_stay),
            "filas_vitalsign_leidas": 0,
            "filas_vitalsign_descartadas_fuera_ventana_futura": 0,
            "filas_vitalsign_descartadas_antes_ingreso": 0,
            "filas_vitalsign_usadas_como_respaldo": 0,
            "regla_ventana_temporal": (
                "Prioridad 1: triage al ingreso. Prioridad 2: primer valor válido de vitalsign con "
                "charttime >= intime - 30 min y charttime <= min(outtime, dischtime, intime + 24h). "
                "Se descartan mediciones posteriores para impedir fuga temporal."
            ),
        }

        if ruta_vitalsign is not None and ruta_vitalsign.exists():
            for chunk in _iterar_chunks_archivo(ruta_vitalsign, chunksize=chunksize):
                auditoria_temporal["filas_vitalsign_leidas"] += int(len(chunk))
                chunk, _ = ValidadorPrivacidadClinica.detectar_y_eliminar_pii(chunk)
                chunk.columns = [c.strip().lower() for c in chunk.columns]
                if "stay_id" not in chunk.columns or "charttime" not in chunk.columns:
                    continue
                chunk["stay_id"] = pd.to_numeric(chunk["stay_id"], errors="coerce")
                sub = chunk[chunk["stay_id"].isin(stays_ids)].copy()
                if sub.empty:
                    continue
                sub["charttime_dt"] = pd.to_datetime(sub["charttime"], errors="coerce")
                sub = sub.dropna(subset=["charttime_dt"]).sort_values("charttime_dt")

                for _, f in sub.iterrows():
                    sid = int(f["stay_id"])
                    ct: pd.Timestamp = f["charttime_dt"]
                    it = intime_por_stay.get(sid, pd.NaT)
                    ot = outtime_por_stay.get(sid, pd.NaT)
                    dt = disch_por_stay.get(sid, pd.NaT)

                    if pd.notna(it):
                        limite_inf = it - pd.Timedelta(minutes=30)
                        if ct < limite_inf:
                            auditoria_temporal["filas_vitalsign_descartadas_antes_ingreso"] += 1
                            continue
                        limites_sup = [it + pd.Timedelta(hours=24)]
                        if pd.notna(ot):
                            limites_sup.append(ot)
                        if pd.notna(dt):
                            limites_sup.append(dt)
                        limite_sup = min(limites_sup)
                        if ct > limite_sup:
                            auditoria_temporal["filas_vitalsign_descartadas_fuera_ventana_futura"] += 1
                            continue

                    prev_stay = vital_temprano.setdefault(sid, {})
                    for campo in self.VITALES_TODOS:
                        if campo not in f:
                            continue
                        val_ok = self._es_fisiologico(campo, f[campo])
                        if val_ok is None:
                            continue
                        if campo not in prev_stay or ct < prev_stay[campo][0]:
                            prev_stay[campo] = (ct, val_ok)

        # 3. Consolidar por stay_id respetando prioridad triaje > primer vitalsign válido
        filas_consolidadas: list[dict[str, Any]] = []
        for _, stay_row in df_stays.iterrows():
            sid = int(stay_row["stay_id"])
            it = intime_por_stay.get(sid, pd.NaT)
            tr = triage_por_stay.get(sid, {})
            vs = vital_temprano.get(sid, {})

            uso_triage = False
            uso_vitalsign = False
            tiempos_vs_usados: list[float] = []
            fila_out: dict[str, Any] = {
                "stay_id": sid,
                "chiefcomplaint": tr.get("chiefcomplaint"),
            }

            disponibles_core = 0
            disponibles_total = 0

            for campo in self.VITALES_TODOS:
                val_tr = tr.get(campo)
                if val_tr is not None:
                    fila_out[campo] = val_tr
                    uso_triage = True
                    disponibles_total += 1
                    if campo in self.VITALES_CORE:
                        disponibles_core += 1
                elif campo in vs:
                    ct_vs, val_vs = vs[campo]
                    fila_out[campo] = val_vs
                    uso_vitalsign = True
                    auditoria_temporal["filas_vitalsign_usadas_como_respaldo"] += 1
                    disponibles_total += 1
                    if campo in self.VITALES_CORE:
                        disponibles_core += 1
                    if pd.notna(it):
                        delta_min = max(0.0, (ct_vs - it).total_seconds() / 60.0)
                        tiempos_vs_usados.append(round(delta_min, 2))
                else:
                    fila_out[campo] = None

            if uso_triage and uso_vitalsign:
                fuente = "triage+vitalsign"
            elif uso_triage:
                fuente = "triage"
            elif uso_vitalsign:
                fuente = "vitalsign"
            else:
                fuente = "sin_signos"

            fila_out["fuente_signos_vitales"] = fuente
            fila_out["cobertura_signos_vitales"] = round(
                (disponibles_core / len(self.VITALES_CORE)) * 100.0, 2
            )
            fila_out["cantidad_signos_disponibles"] = disponibles_total
            if tiempos_vs_usados:
                fila_out["tiempo_desde_ingreso_min"] = min(tiempos_vs_usados)
            elif uso_triage:
                fila_out["tiempo_desde_ingreso_min"] = 0.0
            else:
                fila_out["tiempo_desde_ingreso_min"] = None

            filas_consolidadas.append(fila_out)

        return {
            "df_vitales": pd.DataFrame(filas_consolidadas),
            "auditoria_temporal": auditoria_temporal,
        }


def _calcular_antecedentes_temporales_previos(
    df_stays: pd.DataFrame,
    df_icd10: pd.DataFrame,
    admisiones_tiempos: dict[tuple[int, int], pd.Timestamp],
    normalizador_cie: NormalizadorCodigoCIE10,
) -> pd.DataFrame:
    """
    Calcula antecedentes respiratorios estrictamente desde admisiones PREVIAS del mismo
    paciente (admittime_previa < intime_actual y hadm_id_previo != hadm_id_actual).
    Jamás filtra información del episodio actual ni futuro.
    """
    enfermedades_ant = {
        "ant_asma": "asma",
        "ant_epoc": "epoc",
        "ant_neumonia": "neumonia",
        "ant_bronquitis_bronquiolitis": "bronquitis_aguda",
        "ant_insuficiencia_respiratoria": "insuficiencia_respiratoria",
    }

    # Mapear cada (subject_id, hadm_id) -> conjunto de enfermedades confirmadas + fecha admittime
    historia_por_paciente: dict[int, list[tuple[int, pd.Timestamp, set[str]]]] = {}
    if not df_icd10.empty and "hadm_id" in df_icd10.columns:
        agrupado: dict[tuple[int, int], set[str]] = {}
        for _, f in df_icd10.dropna(subset=["subject_id", "hadm_id"]).iterrows():
            subj = int(f["subject_id"])
            hadm = int(f["hadm_id"])
            comp = str(f["codigo_compacto"])
            enfs = agrupado.setdefault((subj, hadm), set())
            for enf_id in enfermedades_ant.values():
                if normalizador_cie.evaluar_codigo_para_enfermedad(comp, 10, enf_id)["coincide"]:
                    enfs.add(enf_id)
        for (subj, hadm), enfs in agrupado.items():
            adm_dt = admisiones_tiempos.get((subj, hadm), pd.NaT)
            if pd.notna(adm_dt) and enfs:
                historia_por_paciente.setdefault(subj, []).append((hadm, adm_dt, enfs))

    filas_ant: list[dict[str, Any]] = []
    for _, f in df_stays.iterrows():
        subj = int(f["subject_id"])
        hadm_act = None if pd.isna(f.get("hadm_id")) else int(f["hadm_id"])
        intime_act = pd.to_datetime(f.get("intime"), errors="coerce")
        registros_pac = historia_por_paciente.get(subj, [])

        enfs_previas: set[str] = set()
        if pd.notna(intime_act):
            for hadm_p, dt_p, enfs_p in registros_pac:
                if dt_p < intime_act and (hadm_act is None or hadm_p != hadm_act):
                    enfs_previas.update(enfs_p)

        fila_a = {"stay_id": int(f["stay_id"])}
        for col_ant, enf_id in enfermedades_ant.items():
            if pd.isna(intime_act):
                fila_a[col_ant] = "DESCONOCIDO"
            else:
                fila_a[col_ant] = "SI" if enf_id in enfs_previas else "NO"
        filas_ant.append(fila_a)

    return pd.DataFrame(filas_ant)


def _escribir_informes_fase2b_bloqueado(
    reports_dir: Path,
    validacion_fuentes: dict[str, Any],
    catalogo: dict[str, Any],
    seed: int,
) -> list[str]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    fecha_gen = datetime.now(timezone.utc).isoformat()
    estado = "BLOQUEADO_POR_FUENTE"
    nombre_cat = catalogo.get(
        "nombre_catalogo",
        "Condiciones respiratorias y cardiorrespiratorias priorizadas",
    )
    capitulos_cat = catalogo.get("capitulos_cie10_incluidos", {})
    olas_cat = catalogo.get("orden_evaluacion_futura_olas", {})
    matriz_vars = generar_matriz_disponibilidad_variables(catalogo, None)

    ranking_bloqueado = []
    for i, (eid, spec) in enumerate(catalogo.get("enfermedades", {}).items(), start=1):
        es_ext = bool(spec.get("es_modelo_existente", False) or spec.get("tipo") == "preservado")
        estado_m = "PRESERVADO_FASE1" if es_ext else estado
        ranking_bloqueado.append(
            {
                "indice_catalogo": i,
                "posicion": None,
                "modelo_id": eid,
                "nombre": spec["nombre"],
                "tipo": "preservado" if es_ext else "candidato",
                "familia_cie10": spec.get("familia_cie10"),
                "capitulo_cie10": spec.get("capitulo_cie10"),
                "etiqueta_objetivo": spec.get("etiqueta_objetivo", spec.get("columna_objetivo")),
                "ola_evaluacion": spec.get("ola_evaluacion"),
                "positivos": None,
                "negativos": None,
                "desconocidos": None,
                "pacientes_positivos_unicos": None,
                "pacientes_negativos_unicos": None,
                "pacientes_unicos": None,
                "atenciones_unicas": None,
                "cobertura_pct": None,
                "prevalencia_pct": None,
                "conteos_disponibles": False,
                "entrenable": "NO_DETERMINADO",
                "estado": estado_m,
                "motivo_bloqueo": MOTIVO_BLOQUEO_FUENTES,
            }
        )

    payloads: dict[str, dict[str, Any]] = {
        "tamaño_cohorte.json": {
            "estado_general": estado,
            "fecha_generacion_utc": fecha_gen,
            "cohorte_construida": False,
            "conteos_disponibles": False,
            "motivo_bloqueo": MOTIVO_BLOQUEO_FUENTES,
            "atenciones_iniciales_edstays": None,
            "pacientes_iniciales_edstays": None,
            "duplicados_stay_id_eliminados": None,
            "excluidos_pediatricos": None,
            "excluidos_edad_nula": None,
            "excluidos_no_respiratorios": None,
            "atenciones_con_hadm_id": None,
            "atenciones_sin_hadm_id": None,
            "admisiones_relacionadas": None,
            "atenciones_cohorte_final": None,
            "pacientes_unicos": None,
            "atenciones_unicas": None,
            "admisiones_unicas": None,
        },
        "cobertura_fuentes.json": {
            "estado_general": estado,
            "fecha_generacion_utc": fecha_gen,
            "conteos_disponibles": False,
            "motivo_bloqueo": MOTIVO_BLOQUEO_FUENTES,
            **validacion_fuentes,
        },
        "calidad_variables.json": {
            "estado_general": estado,
            "fecha_generacion_utc": fecha_gen,
            "conteos_disponibles": False,
            "motivo_bloqueo": MOTIVO_BLOQUEO_FUENTES,
            "variables": [],
            "matriz_disponibilidad_variables": matriz_vars,
            "variables_probablemente_ausentes": VARIABLES_PROBABLEMENTE_AUSENTES,
        },
        "distribucion_diagnosticos.json": {
            "estado_general": estado,
            "fecha_generacion_utc": fecha_gen,
            "conteos_disponibles": False,
            "motivo_bloqueo": MOTIVO_BLOQUEO_FUENTES,
            "icd10_encontrados": None,
            "filas_icd10_leidas": None,
            "filas_icd9_separadas": None,
            "filas_invalidas_descartadas": None,
        },
        "ranking_modelos.json": {
            "estado_general": estado,
            "fecha_generacion_utc": fecha_gen,
            "nombre_catalogo": nombre_cat,
            "capitulos_cie10_incluidos": capitulos_cat,
            "semilla": seed,
            "conteos_disponibles": False,
            "motivo_bloqueo": MOTIVO_BLOQUEO_FUENTES,
            "modelos_entrenables": None,
            "modelos_preservados": sum(1 for r in ranking_bloqueado if r["tipo"] == "preservado"),
            "candidatos_nuevos_bloqueados": sum(1 for r in ranking_bloqueado if r["tipo"] == "candidato"),
            "orden_evaluacion_futura_olas": olas_cat,
            "ranking": ranking_bloqueado,
        },
        "auditoria_temporal.json": {
            "estado_general": estado,
            "fecha_generacion_utc": fecha_gen,
            "conteos_disponibles": False,
            "motivo_bloqueo": MOTIVO_BLOQUEO_FUENTES,
            "filas_triage_leidas": None,
            "stays_con_triage": None,
            "filas_vitalsign_leidas": None,
            "filas_vitalsign_descartadas_fuera_ventana_futura": None,
            "regla": "Sin ejecución por ausencia de archivos triage/vitalsign.",
        },
        "auditoria_joins.json": {
            "estado_general": estado,
            "fecha_generacion_utc": fecha_gen,
            "conteos_disponibles": False,
            "motivo_bloqueo": MOTIVO_BLOQUEO_FUENTES,
            "filas_antes_join": None,
            "filas_despues_join": None,
            "porcentaje_cobertura_visitas": None,
            "joins": {},
        },
        "variables_sintomaticas.json": {
            "estado_general": estado,
            "fecha_generacion_utc": fecha_gen,
            "conteos_disponibles": False,
            "motivo_bloqueo": MOTIVO_BLOQUEO_FUENTES,
            **ExtractorSintomasTriaje().exportar_documentacion_reglas(),
        },
    }

    for nombre, payload in payloads.items():
        _escritura_atomica_json(reports_dir / nombre, payload)

    filas_csv_bloqueado = [
        {
            "indice_catalogo": r["indice_catalogo"],
            "posicion": "",
            "modelo_id": r["modelo_id"],
            "nombre": r["nombre"],
            "tipo": r["tipo"],
            "familia_cie10": r["familia_cie10"],
            "ola_evaluacion": r["ola_evaluacion"] or "",
            "etiqueta_objetivo": r["etiqueta_objetivo"],
            "positivos": None,
            "negativos": None,
            "desconocidos": None,
            "pacientes_unicos": None,
            "atenciones_unicas": None,
            "conteos_disponibles": "false",
            "entrenable": "NO_DETERMINADO",
            "estado": r["estado"],
            "motivo_bloqueo": r["motivo_bloqueo"],
        }
        for r in ranking_bloqueado
    ]
    pd.DataFrame(filas_csv_bloqueado).to_csv(
        reports_dir / "pacientes_por_modelo.csv",
        index=False,
        encoding="utf-8-sig",
        na_rep="",
    )

    lineas = [
        f"# Resumen de Fase 2B — {nombre_cat}",
        "",
        f"**ESTADO GENERAL: {estado}**",
        "",
        f"- **Fecha (UTC):** {fecha_gen}",
        "- **conteos_disponibles:** `false` (no existen conteos reales; no se representan ceros ficticios)",
        f"- **Motivo de bloqueo:** {MOTIVO_BLOQUEO_FUENTES}",
        "- **Dataset `prosys_cohorte_respiratoria_v2.csv`:** No construido (no se generaron datos ni archivos falsos).",
        "",
        "## Alcance CIE-10 del catálogo (no exclusivamente J00-J99)",
        *[f"- **Capítulo {cap}:** {desc}" for cap, desc in capitulos_cat.items()],
        "",
        "## Estado de los 16 modelos del catálogo (4 preservados + 12 candidatos)",
        "| # | Modelo | Tipo | Familia CIE-10 | Ola | Positivos | Negativos | Pacientes únicos | Conteos disponibles | Entrenable | Estado |",
        "|---:|---|---|---|---|---|---|---|---|---|---|",
        *[
            f"| {r['indice_catalogo']} | `{r['modelo_id']}` ({r['nombre']}) | {r['tipo']} | `{r['familia_cie10']}` | {r['ola_evaluacion'] or '-'} | `null` | `null` | `null` | `false` | `{r['entrenable']}` | `{r['estado']}` |"
            for r in ranking_bloqueado
        ],
        "",
        "## Archivos faltantes requeridos",
        "| Rol | Ruta esperada | Columnas requeridas | Obligatorio |",
        "|---|---|---|---|",
        *[
            f"| `{f['rol']}` | `{f['ruta_esperada']}` | `{', '.join(f['columnas_requeridas'])}` | {'Sí' if f['obligatorio'] else 'Opcional'} |"
            for f in validacion_fuentes["fuentes_faltantes"]
        ],
        "",
        "## Matriz de disponibilidad de variables por candidato",
        "| Modelo | Variable | Requerida | Disponible en fuentes actuales | Fuente | Cobertura real | Estado |",
        "|---|---|---|---|---|---|---|",
        *[
            f"| `{m['modelo']}` | `{m['variable']}` | {'Sí' if m['requerida'] else 'No'} | {'Sí' if m['disponible_en_fuentes_actuales'] else 'No'} | `{m['fuente']}` | `null` | `{m['estado']}` |"
            for m in matriz_vars
        ],
        "",
        "## Variables clínicas probablemente ausentes (sin imputación)",
        *[
            f"- **{v['variable']}** (`{v['fuente_requerida_no_integrada']}`): {v['manejo_fase2b']}"
            for v in VARIABLES_PROBABLEMENTE_AUSENTES
        ],
        "",
        "## Comandos PowerShell seguros",
        "```powershell",
        "# 1. Prevalidar fuentes (--validate-only)",
        ".\\venv\\Scripts\\python.exe -m app.models.build_respiratory_cohort `",
        "  --validate-only `",
        "  --patients data/mimic/hosp/patients.csv.gz `",
        "  --admissions data/mimic/hosp/admissions.csv.gz `",
        "  --diagnoses data/mimic/hosp/diagnoses_icd.csv.gz `",
        "  --dictionary data/mimic/hosp/d_icd_diagnoses.csv.gz `",
        "  --edstays data/mimic/ed/edstays.csv.gz `",
        "  --triage data/mimic/ed/triage.csv.gz `",
        "  --vitalsign data/mimic/ed/vitalsign.csv.gz `",
        "  --catalog app/modelos_bayesianos/catalogo_enfermedades_respiratorias.json `",
        "  --output app/datasets/procesados/prosys_cohorte_respiratoria_v2.csv `",
        "  --reports-dir reports/fase2b",
        "",
        "# 2. Construir cohorte cuando la prevalidación devuelva código 0",
        ".\\venv\\Scripts\\python.exe -m app.models.build_respiratory_cohort `",
        "  --patients data/mimic/hosp/patients.csv.gz `",
        "  --admissions data/mimic/hosp/admissions.csv.gz `",
        "  --diagnoses data/mimic/hosp/diagnoses_icd.csv.gz `",
        "  --dictionary data/mimic/hosp/d_icd_diagnoses.csv.gz `",
        "  --edstays data/mimic/ed/edstays.csv.gz `",
        "  --triage data/mimic/ed/triage.csv.gz `",
        "  --vitalsign data/mimic/ed/vitalsign.csv.gz `",
        "  --catalog app/modelos_bayesianos/catalogo_enfermedades_respiratorias.json `",
        "  --output app/datasets/procesados/prosys_cohorte_respiratoria_v2.csv `",
        "  --reports-dir reports/fase2b `",
        "  --adult-only `",
        "  --chunksize 50000 `",
        "  --seed 42 `",
        "  --force",
        "```",
    ]
    _escritura_atomica_texto(reports_dir / "resumen_fase_2b.md", "\n".join(lineas) + "\n")

    return [
        _ruta_relativa_segura(reports_dir / n)
        for n in (
            "resumen_fase_2b.md",
            "tamaño_cohorte.json",
            "cobertura_fuentes.json",
            "calidad_variables.json",
            "distribucion_diagnosticos.json",
            "ranking_modelos.json",
            "auditoria_temporal.json",
            "auditoria_joins.json",
            "variables_sintomaticas.json",
            "pacientes_por_modelo.csv",
        )
    ]


def prevalidar_cohorte_fase2b(
    patients_path: Path | None = None,
    admissions_path: Path | None = None,
    diagnoses_path: Path | None = None,
    dictionary_path: Path | None = None,
    edstays_path: Path | None = None,
    triage_path: Path | None = None,
    vitalsign_path: Path | None = None,
    catalogo_path: Path = RUTA_CATALOGO_PREDETERMINADO,
    output_path: Path = RUTA_COHORTE_V2_PREDETERMINADA,
    reports_dir: Path = RUTA_REPORTES_FASE2B_PREDETERMINADA,
    force: bool = False,
    workspace_permitido: Path = RUTA_RAIZ_BACKEND,
) -> dict[str, Any]:
    """
    Ejecuta el modo --validate-only:
    - No escribe dataset v2 ni manifest definitivo ni PKL.
    - Escribe únicamente reports/fase2b/prevalidacion_fuentes.json sin datos sensibles.
    - Devuelve codigo_salida: 0 (válidas), 2 (faltantes) o 3 (existentes inválidas).
    """
    rutas_fuentes = {
        "patients": patients_path,
        "admissions": admissions_path,
        "diagnoses": diagnoses_path,
        "dictionary": dictionary_path,
        "edstays": edstays_path,
        "triage": triage_path,
        "vitalsign": vitalsign_path,
    }
    reporte = ValidadorFuentesMimic.prevalidar_fuentes(
        rutas=rutas_fuentes,
        output_path=output_path,
        catalogo_path=catalogo_path,
        reports_dir=reports_dir,
        force=force,
        workspace_permitido=workspace_permitido,
    )
    if ValidadorFuentesMimic._es_ruta_dentro_workspace(reports_dir, workspace_permitido):
        reports_dir.mkdir(parents=True, exist_ok=True)
        ruta_rep = reports_dir / "prevalidacion_fuentes.json"
        _escritura_atomica_json(
            ruta_rep,
            ValidadorPrivacidadClinica.validar_sin_identificadores_en_endpoint(reporte),
        )
        reporte["ruta_reporte_prevalidacion"] = _ruta_relativa_segura(ruta_rep)
    else:
        reporte["ruta_reporte_prevalidacion"] = None
    return reporte


def construir_cohorte_respiratoria_fase2b(
    patients_path: Path | None = None,
    admissions_path: Path | None = None,
    diagnoses_path: Path | None = None,
    dictionary_path: Path | None = None,
    edstays_path: Path | None = None,
    triage_path: Path | None = None,
    vitalsign_path: Path | None = None,
    catalogo_path: Path = RUTA_CATALOGO_PREDETERMINADO,
    output_path: Path = RUTA_COHORTE_V2_PREDETERMINADA,
    reports_dir: Path = RUTA_REPORTES_FASE2B_PREDETERMINADA,
    adult_only: bool = True,
    chunksize: int = 50000,
    seed: int = 42,
    force: bool = False,
    comando_usado: str = "python -m app.models.build_respiratory_cohort",
) -> dict[str, Any]:
    """
    Construye la cohorte respiratoria ampliada desde tablas MIMIC-IV y MIMIC-IV-ED
    procesadas por chunks, sin entrenar ni activar modelos nuevos ni modificar v1.
    """
    if output_path.resolve() == RUTA_DATASET_PREDETERMINADA.resolve():
        raise ValueError("Prohibido sobrescribir prosys_dataset_final_v1.csv.")

    with open(catalogo_path, "r", encoding="utf-8") as f:
        catalogo = json.load(f)
    catalogo_sha256 = calcular_sha256_archivo(catalogo_path)
    comando_seguro = _sanitizar_comando_sin_rutas_absolutas(comando_usado)

    rutas_fuentes = {
        "patients": patients_path,
        "admissions": admissions_path,
        "diagnoses": diagnoses_path,
        "dictionary": dictionary_path,
        "edstays": edstays_path,
        "triage": triage_path,
        "vitalsign": vitalsign_path,
    }
    validacion = ValidadorFuentesMimic.validar(rutas_fuentes)

    if not validacion["disponible"]:
        if validacion["estado_general"] == "BLOQUEADO_POR_FUENTE":
            archivos_rep = _escribir_informes_fase2b_bloqueado(
                reports_dir=reports_dir,
                validacion_fuentes=validacion,
                catalogo=catalogo,
                seed=seed,
            )
            return {
                "estado_general": "BLOQUEADO_POR_FUENTE",
                "cohorte_construida": False,
                "conteos_disponibles": False,
                "motivo_bloqueo": MOTIVO_BLOQUEO_FUENTES,
                "validacion_fuentes": validacion,
                "archivos_reportes": archivos_rep,
            }
        reports_dir.mkdir(parents=True, exist_ok=True)
        _escritura_atomica_json(reports_dir / "cobertura_fuentes.json", validacion)
        return {
            "estado_general": "FUENTES_INVALIDAS",
            "cohorte_construida": False,
            "conteos_disponibles": False,
            "motivo_bloqueo": "Una o más fuentes existentes fallaron la validación de integridad o esquema.",
            "validacion_fuentes": validacion,
            "archivos_reportes": [_ruta_relativa_segura(reports_dir / "cobertura_fuentes.json")],
        }

    if output_path.exists() and not force:
        raise FileExistsError(
            f"La salida '{output_path}' ya existe. Usa --force para sobrescribir."
        )

    # PASO 2A: Cargar edstays por chunks (1 fila por stay_id)
    partes_ed: list[pd.DataFrame] = []
    filas_ed_leidas = 0
    for chunk in _iterar_chunks_archivo(edstays_path, chunksize=chunksize):  # type: ignore[arg-type]
        filas_ed_leidas += int(len(chunk))
        chunk, _ = ValidadorPrivacidadClinica.detectar_y_eliminar_pii(chunk)
        chunk.columns = [c.strip().lower() for c in chunk.columns]
        cols_keep = [c for c in ("subject_id", "hadm_id", "stay_id", "intime", "outtime", "gender") if c in chunk.columns]
        partes_ed.append(chunk[cols_keep].copy())
    df_ed = pd.concat(partes_ed, ignore_index=True) if partes_ed else pd.DataFrame()
    df_ed["subject_id"] = pd.to_numeric(df_ed["subject_id"], errors="coerce").astype("Int64")
    df_ed["stay_id"] = pd.to_numeric(df_ed["stay_id"], errors="coerce").astype("Int64")
    if "hadm_id" in df_ed.columns:
        df_ed["hadm_id"] = pd.to_numeric(df_ed["hadm_id"], errors="coerce").astype("Int64")
    else:
        df_ed["hadm_id"] = pd.Series(pd.NA, index=df_ed.index, dtype="Int64")

    atenciones_iniciales = int(len(df_ed))
    pacientes_iniciales = int(df_ed["subject_id"].nunique(dropna=True))
    duplicados_stay = int(df_ed["stay_id"].duplicated().sum())
    if duplicados_stay > 0:
        df_ed = df_ed.drop_duplicates(subset=["stay_id"], keep="first").reset_index(drop=True)

    sujetos_ed = set(df_ed["subject_id"].dropna().astype(int).tolist())

    # PASO 2B: Cargar patients filtrado por sujetos_ed
    partes_pat: list[pd.DataFrame] = []
    filas_pat_leidas = 0
    for chunk in _iterar_chunks_archivo(patients_path, chunksize=chunksize):  # type: ignore[arg-type]
        filas_pat_leidas += int(len(chunk))
        chunk, _ = ValidadorPrivacidadClinica.detectar_y_eliminar_pii(chunk)
        chunk.columns = [c.strip().lower() for c in chunk.columns]
        chunk["subject_id"] = pd.to_numeric(chunk["subject_id"], errors="coerce")
        sub = chunk[chunk["subject_id"].isin(sujetos_ed)]
        cols_keep = [c for c in ("subject_id", "gender", "anchor_age", "anchor_year") if c in sub.columns]
        if not sub.empty:
            partes_pat.append(sub[cols_keep].copy())
    df_pat = pd.concat(partes_pat, ignore_index=True) if partes_pat else pd.DataFrame(columns=["subject_id", "gender", "anchor_age"])
    df_pat["subject_id"] = pd.to_numeric(df_pat["subject_id"], errors="coerce").astype("Int64")
    df_pat = df_pat.drop_duplicates(subset=["subject_id"], keep="first")

    df_base = df_ed.merge(
        df_pat,
        on="subject_id",
        how="left",
        suffixes=("_ed", ""),
        validate="many_to_one",
    )
    if "gender" not in df_base.columns and "gender_ed" in df_base.columns:
        df_base["gender"] = df_base["gender_ed"]
    elif "gender_ed" in df_base.columns:
        df_base["gender"] = df_base["gender"].fillna(df_base["gender_ed"])

    # Calcular edad real a la atención
    intime_dt = pd.to_datetime(df_base["intime"], errors="coerce")
    if "anchor_year" in df_base.columns:
        ay = pd.to_numeric(df_base["anchor_year"], errors="coerce")
        aa = pd.to_numeric(df_base["anchor_age"], errors="coerce")
        df_base["edad_atencion"] = np.where(
            intime_dt.notna() & ay.notna() & aa.notna(),
            aa + (intime_dt.dt.year - ay),
            aa,
        )
    else:
        df_base["edad_atencion"] = pd.to_numeric(df_base["anchor_age"], errors="coerce")

    excluidos_pediatricos = 0
    excluidos_edad_nula = 0
    if adult_only:
        mask_nula = df_base["edad_atencion"].isna()
        mask_menor = (~mask_nula) & (df_base["edad_atencion"] < 18)
        excluidos_edad_nula = int(mask_nula.sum())
        excluidos_pediatricos = int(mask_menor.sum())
        df_base = df_base[~(mask_nula | mask_menor)].reset_index(drop=True)

    # PASO 2C: Cargar admissions filtrado por sujetos restantes
    sujetos_adultos = set(df_base["subject_id"].dropna().astype(int).tolist())
    partes_adm: list[pd.DataFrame] = []
    filas_adm_leidas = 0
    for chunk in _iterar_chunks_archivo(admissions_path, chunksize=chunksize):  # type: ignore[arg-type]
        filas_adm_leidas += int(len(chunk))
        chunk, _ = ValidadorPrivacidadClinica.detectar_y_eliminar_pii(chunk)
        chunk.columns = [c.strip().lower() for c in chunk.columns]
        chunk["subject_id"] = pd.to_numeric(chunk["subject_id"], errors="coerce")
        sub = chunk[chunk["subject_id"].isin(sujetos_adultos)]
        cols_keep = [c for c in ("subject_id", "hadm_id", "admittime", "dischtime") if c in sub.columns]
        if not sub.empty:
            partes_adm.append(sub[cols_keep].copy())
    df_adm = pd.concat(partes_adm, ignore_index=True) if partes_adm else pd.DataFrame(columns=["subject_id", "hadm_id", "admittime"])
    df_adm["subject_id"] = pd.to_numeric(df_adm["subject_id"], errors="coerce").astype("Int64")
    df_adm["hadm_id"] = pd.to_numeric(df_adm["hadm_id"], errors="coerce").astype("Int64")
    df_adm = df_adm.dropna(subset=["subject_id", "hadm_id"]).drop_duplicates(
        subset=["subject_id", "hadm_id"], keep="first"
    )

    admisiones_tiempos: dict[tuple[int, int], pd.Timestamp] = {
        (int(f["subject_id"]), int(f["hadm_id"])): pd.to_datetime(f["admittime"], errors="coerce")
        for _, f in df_adm.iterrows()
    }
    admisiones_confirmadas = set(admisiones_tiempos.keys())

    df_base = df_base.merge(
        df_adm,
        on=["subject_id", "hadm_id"],
        how="left",
        validate="many_to_one",
    )

    atenciones_con_hadm = int(df_base["hadm_id"].notna().sum())
    atenciones_sin_hadm = int(df_base["hadm_id"].isna().sum())
    admisiones_relacionadas = int(df_base["admittime"].notna().sum())

    # PASO 4: Signos vitales tempranos (triage prioridad 1, vitalsign prioridad 2 sin fuga temporal)
    ext_vitales = ExtractorSignosVitalesTempranos()
    res_vitales = ext_vitales.extraer(
        df_stays=df_base,
        ruta_triage=triage_path,  # type: ignore[arg-type]
        ruta_vitalsign=vitalsign_path,
        chunksize=chunksize,
    )
    df_base = df_base.merge(res_vitales["df_vitales"], on="stay_id", how="left", validate="one_to_one")

    # PASO 5: Transformación categórica versionada (v2 + compatibilidad v1 en temperatura)
    df_base["grupo_edad"] = df_base["edad_atencion"].apply(TransformadorCategoriasClinicas.categorizar_edad)
    df_base["sexo_cat"] = df_base["gender"].apply(TransformadorCategoriasClinicas.categorizar_sexo)
    df_base["temperatura_cat"] = df_base["temperature"].apply(
        lambda v: TransformadorCategoriasClinicas.categorizar_temperatura(v, version="v2")
    )
    df_base["temperatura_cat_v1"] = df_base["temperature"].apply(
        lambda v: TransformadorCategoriasClinicas.categorizar_temperatura(v, version="v1")
    )
    df_base["rr_cat"] = df_base["resprate"].apply(
        lambda v: TransformadorCategoriasClinicas.categorizar_rr(v, version="v2")
    )
    df_base["spo2_cat"] = df_base["o2sat"].apply(
        lambda v: TransformadorCategoriasClinicas.categorizar_spo2(v, version="v2")
    )
    df_base["fc_cat"] = df_base["heartrate"].apply(
        lambda v: TransformadorCategoriasClinicas.categorizar_fc(v, version="v2")
    )
    df_base["pas_cat"] = df_base["sbp"].apply(
        lambda v: TransformadorCategoriasClinicas.categorizar_pas(v, version="v2")
    )
    df_base["pad_cat"] = df_base["dbp"].apply(TransformadorCategoriasClinicas.categorizar_pad)
    df_base["version_categorias_clinicas"] = TransformadorCategoriasClinicas.VERSION

    # Variables de UCI/chartevents no presentes en triage/vitalsign -> DESCONOCIDO explícito
    for col_no_disp in ("tipo_tos", "esfuerzo_respiratorio", "patron_respiratorio", "tabaquismo"):
        df_base[col_no_disp] = "DESCONOCIDO"

    # PASO 6: Variables sintomáticas desde chiefcomplaint (solo como entrada de triaje)
    ext_sint = ExtractorSintomasTriaje()
    sintomas_df = pd.DataFrame([ext_sint.extraer_fila(v) for v in df_base["chiefcomplaint"]])
    for col_s in sintomas_df.columns:
        df_base[col_s] = sintomas_df[col_s].values
    df_base["regla_sintomas_version"] = ExtractorSintomasTriaje.VERSION

    # PASO 7: Cargar diagnósticos CIE-10 por chunks e integrar estrictamente por (subject_id, hadm_id)
    normalizador_cie = NormalizadorCodigoCIE10(catalogo)
    cargador_dx = CargadorDiagnosticosCIE10(normalizador_cie)
    dx_res = cargador_dx.cargar_y_normalizar(
        ruta=diagnoses_path,  # type: ignore[arg-type]
        subject_ids_objetivo=sujetos_adultos,
        chunksize=chunksize,
    )
    dic_titulos = CargadorDiccionarioCIE10.cargar(dictionary_path, chunksize=chunksize)

    # Antecedentes estrictamente de admisiones previas (< intime)
    df_ant = _calcular_antecedentes_temporales_previos(
        df_stays=df_base,
        df_icd10=dx_res["df_icd10"],
        admisiones_tiempos=admisiones_tiempos,
        normalizador_cie=normalizador_cie,
    )
    df_base = df_base.merge(df_ant, on="stay_id", how="left", validate="one_to_one")

    integrador = IntegradorDiagnosticosAdmision()
    join_res = integrador.integrar(
        df_base=df_base,
        df_icd10=dx_res["df_icd10"],
        df_icd9=dx_res["df_icd9"],
        diccionario_titulos=dic_titulos,
        admisiones_confirmadas=admisiones_confirmadas,
    )

    gen_etiquetas = GeneradorEtiquetasRespiratorias(normalizador_cie)
    etiquetas_res = gen_etiquetas.generar_para_cohorte(
        df_integrado=join_res["df_integrado"],
        episodios_icd10=join_res["episodios_icd10"],
    )
    df_completo = etiquetas_res["df_etiquetado"]

    # PASO 3: Filtrar cohorte respiratoria (positivos CIE-10 + negativos/diferenciales con síntomas o signos respiratorios)
    cols_dx_todas = [spec["columna_objetivo"] for spec in catalogo.get("enfermedades", {}).values()]
    tiene_dx_resp = df_completo[cols_dx_todas].apply(lambda col: col == 1).any(axis=1)
    tiene_sint_resp = (
        (df_completo["tos_cat"] == "SI")
        | (df_completo["disnea_cat"] == "SI")
        | (df_completo["fiebre_cat"] == "SI")
        | (df_completo["dolor_toracico_cat"] == "SI")
        | (df_completo["hipoxia_motivo_cat"] == "SI")
    )
    tiene_vital_resp = df_completo["spo2_cat"].isin(["<=91", "92-93", "94-95"]) | df_completo["rr_cat"].isin(["21-24", ">=25"])

    criterios: list[str] = []
    for dx_b, si_b, vi_b in zip(tiene_dx_resp, tiene_sint_resp, tiene_vital_resp):
        tags = []
        if dx_b:
            tags.append("diagnostico_cie10")
        if si_b:
            tags.append("sintoma_triaje")
        if vi_b:
            tags.append("signo_respiratorio")
        criterios.append("|".join(tags) if tags else "excluido_no_respiratorio")

    df_completo["criterio_inclusion_cohorte"] = criterios
    mask_cohorte = tiene_dx_resp | tiene_sint_resp | tiene_vital_resp
    df_cohorte = df_completo[mask_cohorte].reset_index(drop=True)
    excluidos_no_respiratorios = int((~mask_cohorte).sum())

    # Garantizar 1 fila por stay_id (Paso 8)
    if df_cohorte["stay_id"].duplicated().any():
        raise ValueError("Se detectaron stay_id duplicados en la cohorte final.")

    # Eliminar columnas crudas innecesarias o PII y agregar caso_id secuencial
    df_cohorte = df_cohorte.drop(columns=["chiefcomplaint", "gender_ed"], errors="ignore")
    df_cohorte.insert(0, "caso_id", range(1, len(df_cohorte) + 1))
    df_cohorte, pii_elim = ValidadorPrivacidadClinica.detectar_y_eliminar_pii(df_cohorte)

    # Guardar CSV atómicamente con na_rep='NA' (sin sobrescribir v1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd_csv, tmp_csv_str = tempfile.mkstemp(
        dir=str(output_path.parent), prefix=f".{output_path.stem}_", suffix=".tmp.csv"
    )
    os.close(fd_csv)
    tmp_csv = Path(tmp_csv_str)
    try:
        df_cohorte.to_csv(tmp_csv, index=False, encoding="utf-8-sig", na_rep="NA")
        os.replace(tmp_csv, output_path)
    except Exception:
        if tmp_csv.exists():
            tmp_csv.unlink(missing_ok=True)
        raise
    sha_salida = calcular_sha256_archivo(output_path)

    # PASO 9: Auditoría y ranking de la cohorte final (reutilizando lógica de Fase 2)
    calidad_vars = auditar_calidad_variables(df_cohorte, "subject_id", "stay_id")
    calidad_por_col = {c["columna"]: c for c in calidad_vars["columnas"]}
    detector_fuga = DetectorFugaInformacion()
    selector_ev = SelectorEvidencias()

    ranking_items: list[dict[str, Any]] = []
    cols_excluir_fuga = COLUMNAS_METADATOS_EPISODIO_V2 | COLUMNAS_CALIDAD_VITALES_2B | {
        "intime",
        "outtime",
        "admittime",
        "dischtime",
        "gender",
        "anchor_age",
        "anchor_year",
        "edad_atencion",
        "temperature",
        "heartrate",
        "resprate",
        "o2sat",
        "sbp",
        "dbp",
        "chiefcomplaint",
        "temperatura_cat_v1",
    }

    for enf_id, spec in catalogo.get("enfermedades", {}).items():
        col_obj = spec["columna_objetivo"]
        serie = df_cohorte[col_obj]
        mask_pos = serie == 1
        mask_neg = serie == 0
        mask_na = serie.isna()

        vis_pos = int(mask_pos.sum())
        vis_neg = int(mask_neg.sum())
        vis_desc = int(mask_na.sum())
        pac_pos = set(df_cohorte.loc[mask_pos, "subject_id"].tolist())
        pac_neg = set(df_cohorte.loc[mask_neg, "subject_id"].tolist()) - pac_pos
        pos_u = len(pac_pos)
        neg_u = len(pac_neg)

        cubiertos = vis_pos + vis_neg
        cobertura_pct = round((cubiertos / len(df_cohorte)) * 100.0, 2) if len(df_cohorte) else 0.0
        prev_pct = round((pos_u / (pos_u + neg_u)) * 100.0, 2) if (pos_u + neg_u) else 0.0

        fugas = detector_fuga.evaluar(
            df=df_cohorte.drop(columns=[c for c in cols_excluir_fuga if c in df_cohorte.columns], errors="ignore"),
            enfermedad_id=enf_id,
            columna_objetivo=col_obj,
        )
        vars_sel = selector_ev.seleccionar(
            fugas["variables_permitidas"],
            sugeridas=spec.get("variables_evidencia_sugeridas"),
        )
        falt_prom = (
            round(
                sum(calidad_por_col[v]["pct_faltantes_total"] for v in vars_sel if v in calidad_por_col)
                / len(vars_sel),
                2,
            )
            if vars_sel
            else 100.0
        )

        clasif = AuditorCohorteRespiratoria.clasificar_estado_capacidad(pos_u)
        viabilidad, desglose = calcular_puntuacion_viabilidad(
            pacientes_positivos_unicos=pos_u,
            pacientes_negativos_unicos=neg_u,
            variables_utiles=len(vars_sel),
            pct_faltantes_promedio=falt_prom,
            fuente_etiqueta_confiable=(cubiertos > 0),
        )
        particion = (
            validar_division_preliminar_por_paciente(df_cohorte, "subject_id", col_obj, semilla=seed)
            if (pos_u >= 20 and neg_u >= 20)
            else {"factible": False, "motivo": "Menos de 20 pacientes positivos o negativos con cobertura."}
        )
        es_ext = bool(spec.get("es_modelo_existente", False))
        if es_ext:
            estado_m = "PRESERVADO_FASE1"
        elif pos_u >= 20 and neg_u >= 20 and particion.get("factible"):
            estado_m = "LISTO_PARA_ENTRENAR" if pos_u >= 40 else "EXPLORATORIO"
        else:
            estado_m = "DATOS_INSUFICIENTES"

        ranking_items.append(
            {
                "modelo_id": enf_id,
                "nombre": spec["nombre"],
                "es_modelo_existente": es_ext,
                "columna_objetivo": col_obj,
                "visitas_positivas": vis_pos,
                "pacientes_positivos_unicos": pos_u,
                "visitas_negativas_con_cobertura": vis_neg,
                "pacientes_negativos_unicos": neg_u,
                "desconocidos": vis_desc,
                "cobertura_pct": cobertura_pct,
                "prevalencia_pct": prev_pct,
                "variables_utiles": len(vars_sel),
                "variables_seleccionadas": vars_sel,
                "pct_faltantes_evidencias": falt_prom,
                "clasificacion": clasif,
                "viabilidad": viabilidad,
                "desglose_viabilidad": desglose,
                "particion_preliminar": particion,
                "estado": estado_m,
                "entrenable_nuevo": (not es_ext) and estado_m in {"EXPLORATORIO", "LISTO_PARA_ENTRENAR"},
            }
        )

    ranking_ordenado = [
        {"posicion": i, **item}
        for i, item in enumerate(
            sorted(
                ranking_items,
                key=lambda x: (-x["pacientes_positivos_unicos"], -x["viabilidad"], x["modelo_id"]),
            ),
            start=1,
        )
    ]

    # PASO 10: Manifiesto reproducible completo (Fase F)
    fecha_gen = datetime.now(timezone.utc).isoformat()
    ruta_manifiesto = output_path.parent / f"{output_path.stem}_manifest.json"
    matriz_vars_real = generar_matriz_disponibilidad_variables(catalogo, calidad_por_col)
    tamano_cohorte = {
        "estado_general": "COMPLETADO_CON_DATOS_REALES",
        "fecha_generacion_utc": fecha_gen,
        "conteos_disponibles": True,
        "atenciones_iniciales_edstays": atenciones_iniciales,
        "pacientes_iniciales_edstays": pacientes_iniciales,
        "duplicados_stay_id_eliminados": duplicados_stay,
        "excluidos_pediatricos": excluidos_pediatricos,
        "excluidos_edad_nula": excluidos_edad_nula,
        "excluidos_no_respiratorios": excluidos_no_respiratorios,
        "atenciones_con_hadm_id": atenciones_con_hadm,
        "atenciones_sin_hadm_id": atenciones_sin_hadm,
        "admisiones_relacionadas": admisiones_relacionadas,
        "atenciones_cohorte_final": int(len(df_cohorte)),
        "pacientes_unicos_cohorte_final": int(df_cohorte["subject_id"].nunique()),
        "admisiones_unicas_cohorte_final": int(df_cohorte["hadm_id"].nunique(dropna=True)),
    }

    filas_leidas_por_tabla = {
        "edstays": filas_ed_leidas,
        "patients": filas_pat_leidas,
        "admissions": filas_adm_leidas,
        "triage": res_vitales["auditoria_temporal"]["filas_triage_leidas"],
        "vitalsign": res_vitales["auditoria_temporal"]["filas_vitalsign_leidas"],
        "diagnoses": dx_res["estadisticas"]["filas_leidas"],
        "dictionary": len(dic_titulos),
    }
    filas_filtradas_resumen = {
        "duplicados_stay_id_eliminados": duplicados_stay,
        "pediatricos": excluidos_pediatricos,
        "edad_nula": excluidos_edad_nula,
        "no_respiratorios": excluidos_no_respiratorios,
        "diagnosticos_fuera_cohorte": dx_res["estadisticas"]["filas_filtradas_fuera_cohorte"],
        "filas_icd9_separadas": dx_res["estadisticas"]["filas_icd9_separadas"],
        "filas_invalidas_dx_descartadas": dx_res["estadisticas"]["filas_invalidas_descartadas"],
        "vitalsign_descartados_antes_ingreso": res_vitales["auditoria_temporal"]["filas_vitalsign_descartadas_antes_ingreso"],
        "vitalsign_descartados_fuera_ventana_futura": res_vitales["auditoria_temporal"]["filas_vitalsign_descartadas_fuera_ventana_futura"],
        "pii_eliminadas": pii_elim,
    }
    sha256_fuentes = {
        f["rol"]: f["sha256"] for f in validacion["fuentes_encontradas"]
    }
    ruta_salida_rel = _ruta_relativa_segura(output_path)
    total_pac_final = int(df_cohorte["subject_id"].nunique())
    total_ate_final = int(df_cohorte["stay_id"].nunique())
    cols_generadas = list(df_cohorte.columns)

    manifiesto = {
        "version": VERSION_COHORTE_V2,
        "version_constructor": VERSION_COHORTE_V2,
        "fecha_generacion_utc": fecha_gen,
        "estado_construccion": "COMPLETADO_CON_DATOS_REALES",
        "semilla": seed,
        "parametros": {
            "adult_only": adult_only,
            "chunksize": chunksize,
            "seed": seed,
            "force": force,
        },
        "fuentes": validacion["fuentes_encontradas"],
        "sha256_fuentes": sha256_fuentes,
        "version_mimic_hosp": validacion["version_mimic_hosp"],
        "version_mimic_ed": validacion["version_mimic_ed"],
        "filas_leidas_por_tabla": filas_leidas_por_tabla,
        "filas_filtradas": filas_filtradas_resumen,
        "cobertura_joins": join_res["resumen_join"],
        "total_pacientes": total_pac_final,
        "total_atenciones": total_ate_final,
        "total_admisiones": int(df_cohorte["hadm_id"].nunique(dropna=True)),
        "columnas_generadas": cols_generadas,
        "version_reglas_sintomaticas": ExtractorSintomasTriaje.VERSION,
        "version_categorias_clinicas": TransformadorCategoriasClinicas.VERSION,
        "catalogo": {
            "nombre_catalogo": catalogo.get("nombre_catalogo"),
            "version": catalogo.get("version"),
            "ruta_relativa": _ruta_relativa_segura(catalogo_path),
            "sha256": catalogo_sha256,
        },
        "catalogo_ruta_relativa": _ruta_relativa_segura(catalogo_path),
        "catalogo_sha256": catalogo_sha256,
        "ruta_salida_relativa": ruta_salida_rel,
        "ruta_salida_csv": ruta_salida_rel,
        "sha256_salida_csv": sha_salida,
        "numero_filas": int(len(df_cohorte)),
        "numero_columnas": int(len(cols_generadas)),
        "pacientes_unicos": total_pac_final,
        "atenciones_unicas": total_ate_final,
        "admisiones_unicas": int(df_cohorte["hadm_id"].nunique(dropna=True)),
        "prevalencias": {r["modelo_id"]: r["prevalencia_pct"] for r in ranking_ordenado},
        "reglas_seleccion": {
            "adult_only": adult_only,
            "criterios_cohorte": ["diagnostico_cie10", "sintoma_triaje", "signo_respiratorio"],
        },
        "transformaciones": {
            "categorias_clinicas_version": TransformadorCategoriasClinicas.VERSION,
            "sintomas_triaje_version": ExtractorSintomasTriaje.VERSION,
        },
        "variables": cols_generadas,
        "etiquetas": cols_dx_todas,
        "datos_faltantes_resumen": calidad_vars["variables_alta_tasa_faltantes"],
        "exclusiones": {
            "pediatricos": excluidos_pediatricos,
            "edad_nula": excluidos_edad_nula,
            "no_respiratorios": excluidos_no_respiratorios,
            "pii_eliminadas": pii_elim,
        },
        "git_commit": GeneradorManifiestoDataset._obtener_commit_git(),
        "versiones_dependencias": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "pgmpy": pgmpy.__version__,
        },
        "comando_ejecutado": comando_seguro,
        "ningun_modelo_entrenado_ni_activado": True,
    }
    _escritura_atomica_json(ruta_manifiesto, manifiesto)

    # PASO 11: Escribir los 10 informes en reports/fase2b/ sin identificadores individuales
    reports_dir.mkdir(parents=True, exist_ok=True)
    _escritura_atomica_json(reports_dir / "tamaño_cohorte.json", tamano_cohorte)
    _escritura_atomica_json(
        reports_dir / "cobertura_fuentes.json",
        {"conteos_disponibles": True, **validacion},
    )

    # Sanitizar muestra_valores y valor_dominante de columnas identificadoras o sensibles antes de persistir el reporte
    cols_sensibles_muestra = {"subject_id", "hadm_id", "stay_id", "caso_id", "chiefcomplaint"}
    calidad_vars_segura = {
        **calidad_vars,
        "conteos_disponibles": True,
        "matriz_disponibilidad_variables": matriz_vars_real,
        "variables_probablemente_ausentes": VARIABLES_PROBABLEMENTE_AUSENTES,
        "columnas": [
            {
                **col_info,
                "valor_dominante": (
                    None
                    if col_info.get("columna") in cols_sensibles_muestra
                    else col_info.get("valor_dominante")
                ),
                "muestra_valores": (
                    []
                    if col_info.get("columna") in cols_sensibles_muestra
                    else col_info.get("muestra_valores", [])
                ),
            }
            for col_info in calidad_vars.get("columnas", [])
        ],
    }
    _escritura_atomica_json(
        reports_dir / "calidad_variables.json",
        ValidadorPrivacidadClinica.validar_sin_identificadores_en_endpoint(calidad_vars_segura),
    )
    _escritura_atomica_json(
        reports_dir / "distribucion_diagnosticos.json",
        {
            "estado_general": "COMPLETADO_CON_DATOS_REALES",
            "conteos_disponibles": True,
            "filas_icd10_leidas": dx_res["estadisticas"]["filas_icd10_validas"],
            "filas_icd9_separadas": dx_res["estadisticas"]["filas_icd9_separadas"],
            "filas_invalidas_descartadas": dx_res["estadisticas"]["filas_invalidas_descartadas"],
            "duplicados_diagnosticos_eliminados": dx_res["estadisticas"]["duplicados_eliminados"],
            "icd10_encontrados": etiquetas_res["diagnosticos_cie10_encontrados"],
        },
    )
    _escritura_atomica_json(
        reports_dir / "ranking_modelos.json",
        {
            "estado_general": "COMPLETADO_CON_DATOS_REALES",
            "conteos_disponibles": True,
            "nombre_catalogo": catalogo.get("nombre_catalogo"),
            "semilla": seed,
            "modelos_entrenables_nuevos": [r["modelo_id"] for r in ranking_ordenado if r["entrenable_nuevo"]],
            "orden_evaluacion_futura_olas": catalogo.get("orden_evaluacion_futura_olas", {}),
            "ranking": ranking_ordenado,
        },
    )
    _escritura_atomica_json(
        reports_dir / "auditoria_temporal.json",
        {"conteos_disponibles": True, **res_vitales["auditoria_temporal"]},
    )
    _escritura_atomica_json(
        reports_dir / "auditoria_joins.json",
        {"conteos_disponibles": True, **join_res["resumen_join"]},
    )

    conteo_sintomas = {
        col: {
            "SI": int((df_cohorte[col] == "SI").sum()),
            "NO": int((df_cohorte[col] == "NO").sum()),
            "DESCONOCIDO": int((df_cohorte[col] == "DESCONOCIDO").sum()),
        }
        for col in ExtractorSintomasTriaje.REGLAS.keys()
        if col in df_cohorte.columns
    }
    _escritura_atomica_json(
        reports_dir / "variables_sintomaticas.json",
        {
            "conteos_disponibles": True,
            **ext_sint.exportar_documentacion_reglas(),
            "conteo_en_cohorte": conteo_sintomas,
        },
    )
    pd.DataFrame(
        [
            {
                "posicion": r["posicion"],
                "modelo_id": r["modelo_id"],
                "nombre": r["nombre"],
                "visitas_positivas": r["visitas_positivas"],
                "pacientes_positivos_unicos": r["pacientes_positivos_unicos"],
                "visitas_negativas_con_cobertura": r["visitas_negativas_con_cobertura"],
                "pacientes_negativos_unicos": r["pacientes_negativos_unicos"],
                "desconocidos": r["desconocidos"],
                "cobertura_pct": r["cobertura_pct"],
                "prevalencia_pct": r["prevalencia_pct"],
                "viabilidad": r["viabilidad"],
                "clasificacion": r["clasificacion"],
                "conteos_disponibles": "true",
                "estado": r["estado"],
            }
            for r in ranking_ordenado
        ]
    ).to_csv(reports_dir / "pacientes_por_modelo.csv", index=False, encoding="utf-8-sig")

    md = [
        "# Resumen de Fase 2B — Cohorte Respiratoria Ampliada",
        "",
        "**ESTADO GENERAL: COMPLETADO_CON_DATOS_REALES**",
        "",
        f"- **Dataset generado:** `{ruta_salida_rel}` (SHA-256: `{sha_salida}`)",
        f"- **Atenciones finales (1 fila por `stay_id`):** {len(df_cohorte)} | **Pacientes únicos:** {total_pac_final}",
        f"- **Cobertura diagnóstica de visitas:** {join_res['resumen_join']['porcentaje_cobertura_visitas']}%",
        "",
        "| Ranking | Modelo | Pacientes positivos | Pacientes negativos | Desconocidos | Cobertura | Prevalencia | Viabilidad | Estado |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
        *[
            f"| {r['posicion']} | {r['nombre']} | {r['pacientes_positivos_unicos']} | {r['pacientes_negativos_unicos']} | {r['desconocidos']} | {r['cobertura_pct']:.2f}% | {r['prevalencia_pct']:.2f}% | {r['viabilidad']:.2f} | {r['estado']} |"
            for r in ranking_ordenado
        ],
    ]
    _escritura_atomica_texto(reports_dir / "resumen_fase_2b.md", "\n".join(md) + "\n")

    return {
        "estado_general": "COMPLETADO_CON_DATOS_REALES",
        "cohorte_construida": True,
        "conteos_disponibles": True,
        "ruta_csv": ruta_salida_rel,
        "ruta_manifiesto": _ruta_relativa_segura(ruta_manifiesto),
        "sha256_csv": sha_salida,
        "tamano_cohorte": tamano_cohorte,
        "ranking": ranking_ordenado,
        "auditoria_temporal": res_vitales["auditoria_temporal"],
        "auditoria_joins": join_res["resumen_join"],
    }
