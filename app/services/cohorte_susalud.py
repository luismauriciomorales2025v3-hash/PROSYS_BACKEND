import csv
import gzip
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.services.arquitectura_modelos_bayesianos import (
    RUTA_RAIZ_BACKEND,
    _convertir_a_nativo,
    _ruta_relativa_segura,
    calcular_sha256_archivo,
)
from app.services.integracion_datos_clinicos import (
    _escritura_atomica_json,
    _escritura_atomica_texto,
)

VERSION_CONSTRUCTOR_SUSALUD = "1.0.0"

RUTA_FUENTES_SUSALUD_DEFECTO = (
    RUTA_RAIZ_BACKEND / "app" / "datasets" / "peru" / "susalud"
)
RUTA_SALIDA_SUSALUD_DEFECTO = (
    RUTA_RAIZ_BACKEND / "app" / "datasets" / "procesados" / "susalud"
)
RUTA_REPORTES_SUSALUD_DEFECTO = RUTA_RAIZ_BACKEND / "reports" / "susalud"

ARCHIVOS_SUSALUD_ESPERADOS: tuple[dict[str, str], ...] = (
    {
        "rol": "2025-09",
        "nombre": "PCM_BD_atenciones_tedef_2025_septiembre.csv",
        "periodo_respaldo": "2025-09",
        "mes_numero": "09",
        "esquema_esperado": "descriptivo_40cols",
        "codificacion_esperada": "latin-1",
        "separador_esperado": ",",
    },
    {
        "rol": "2025-10",
        "nombre": "PCM_BD_atenciones_tedef_2025_octubre_v2.csv",
        "periodo_respaldo": "2025-10",
        "mes_numero": "10",
        "esquema_esperado": "descriptivo_40cols",
        "codificacion_esperada": "latin-1",
        "separador_esperado": ",",
    },
    {
        "rol": "2025-11",
        "nombre": "PCM_BD_atenciones_tedef_2025_noviembre.csv",
        "periodo_respaldo": "2025-11",
        "mes_numero": "11",
        "esquema_esperado": "descriptivo_40cols",
        "codificacion_esperada": "latin-1",
        "separador_esperado": ",",
    },
    {
        "rol": "2025-12",
        "nombre": "PCM_BD_atenciones_tedef_2025_diciembre_v2.csv",
        "periodo_respaldo": "2025-12",
        "mes_numero": "12",
        "esquema_esperado": "tedef_tecnico_39cols",
        "codificacion_esperada": "utf-8-sig",
        "separador_esperado": ";",
    },
)

MAPA_DEPARTAMENTOS_UBIGEO: dict[str, str] = {
    "01": "AMAZONAS",
    "02": "ANCASH",
    "03": "APURIMAC",
    "04": "AREQUIPA",
    "05": "AYACUCHO",
    "06": "CAJAMARCA",
    "07": "CALLAO",
    "08": "CUSCO",
    "09": "HUANCAVELICA",
    "10": "HUANUCO",
    "11": "ICA",
    "12": "JUNIN",
    "13": "LA LIBERTAD",
    "14": "LAMBAYEQUE",
    "15": "LIMA",
    "16": "LORETO",
    "17": "MADRE DE DIOS",
    "18": "MOQUEGUA",
    "19": "PASCO",
    "20": "PIURA",
    "21": "PUNO",
    "22": "SAN MARTIN",
    "23": "TACNA",
    "24": "TUMBES",
    "25": "UCAYALI",
}

MAPEO_CANONICO_SUSALUD: dict[str, tuple[str, ...]] = {
    "paciente_hash": ("NUMERO_DOC_IDENTIDAD_CRIPTO", "VNUMDOCIDEN_ATE", "paciente_hash"),
    "codigo_ipress_hash": ("CODIGO_IPRESS_CRIPTO", "VCODIPRESS_FAC", "codigo_ipress_hash"),
    "codigo_iafas_hash": ("CODIGO_IAFAS_CRIPTO", "VCODIAFAS_FAC", "codigo_iafas_hash"),
    "numero_doc_pago_hash": ("NUMERO_DOC_PAGO_CRIPTO", "VNDOCPAGO_FAC", "numero_doc_pago_hash"),
    "correlativo_atencion": ("CORRELATIVO_ATENCION", "VCORRPRESTA_ATE", "correlativo_atencion"),
    "diagnostico_cie10": ("PRIMER_DIAGNOSTICO", "VPRIDIAGCIE_ATE", "diagnostico_cie10"),
    "fecha_prestacion": ("FECHA_PRESTACION", "VFECPRES_ATE", "fecha_prestacion"),
    "fecha_nacimiento": ("FECHA_NACIMIENTO_PACIENTE", "VFECNACPAC_ATE", "fecha_nacimiento"),
    "sexo": ("SEXO_PACIENTE", "VSEXOPAC_ATE", "sexo"),
    "ubigeo_ipress": ("UBIGEO_IPRESS", "VUBIGEOIPRESS_ATE", "ubigeo_ipress"),
    "ubigeo_afiliado": ("UBIGEO_AFILIADO", "ubigeo_afiliado"),
    "tipo_afiliacion": ("TIPO_AFILIACION_DEL_PACIENTE", "VTAFILPAC_ATE", "tipo_afiliacion"),
    "tipo_cobertura": ("TIPO_COBERTURA", "VTIPOCOBERT_ATE", "tipo_cobertura"),
    "subtipo_cobertura": ("SUBTIPO_COBERTURA", "VSUBTIPCOBERT_ATE", "subtipo_cobertura"),
    "tipo_profesional": ("TIPO_PROFESIONAL", "VTITPRORESPRES_ATE", "tipo_profesional"),
    "tipo_hospitalizacion": ("TIPO_HOSPITALIZACION", "VTIPOHOSPI_ATE", "tipo_hospitalizacion"),
    "fecha_ingreso": ("FECHA_INGRESO_HOSPITALARIO", "VFECINGRHOSP_ATE", "fecha_ingreso"),
    "fecha_egreso": ("FECHA_EGRESO_HOSPITALARIO", "VFECEGRHOSP_ATE", "fecha_egreso"),
    "tipo_egreso": ("TIPO_EGRESO_HOSPITALARIO", "VTIPEGREHOSP_ATE", "tipo_egreso"),
    "dias_estancia": ("NRO_DIAS_ESTANCIA_FACTURABLE", "VDIASESTFAC_ATE", "dias_estancia"),
    "periodo": ("PERIODO_PUBLICACION", "periodo"),
}

COLUMNAS_MINIMAS_CANONICAS: tuple[str, ...] = (
    "paciente_hash",
    "diagnostico_cie10",
    "fecha_prestacion",
    "fecha_nacimiento",
    "sexo",
)

PREDICTORES_PERMITIDOS_SUSALUD: tuple[str, ...] = (
    "grupo_edad",
    "sexo",
    "mes",
    "departamento_afiliado",
    "departamento_ipress",
    "tipo_afiliacion",
    "tipo_cobertura",
    "subtipo_cobertura",
    "tipo_profesional",
)

VARIABLES_PROHIBIDAS_SUSALUD: list[dict[str, str]] = [
    {
        "variable": "codigo_cie10_original / codigo_cie10_normalizado / PRIMER_DIAGNOSTICO / VPRIDIAGCIE_ATE",
        "motivo": "Fuga directa de etiqueta objetivo (es el diagnóstico mismo).",
    },
    {
        "variable": "tipo_hospitalizacion (TIPO_HOSPITALIZACION / VTIPOHOSPI_ATE)",
        "motivo": "Desenlace asistencial/administrativo posterior o concurrente al diagnóstico inicial.",
    },
    {
        "variable": "fecha_ingreso (FECHA_INGRESO_HOSPITALARIO / VFECINGRHOSP_ATE)",
        "motivo": "Variable hospitalaria posterior o condicionada por el episodio diagnóstico.",
    },
    {
        "variable": "fecha_egreso (FECHA_EGRESO_HOSPITALARIO / VFECEGRHOSP_ATE)",
        "motivo": "Fuga temporal explícita: ocurre al término de la estancia.",
    },
    {
        "variable": "tipo_egreso (TIPO_EGRESO_HOSPITALARIO / VTIPEGREHOSP_ATE)",
        "motivo": "Desenlace clínico final al alta/defunción; fuga temporal grave.",
    },
    {
        "variable": "dias_estancia (NRO_DIAS_ESTANCIA_FACTURABLE / VDIASESTFAC_ATE)",
        "motivo": "Calculado tras concluir la hospitalización; fuga temporal y gravedad post-evento.",
    },
    {
        "variable": "gasto_honorarios (GASTO_HONORARIOS_Y_PROCED / VGASTHONPROSIGV_ATE)",
        "motivo": "Dato de facturación/liquidación posterior al acto médico; riesgo de sesgo económico.",
    },
    {
        "variable": "gasto_odontologicos (GASTO_PROCED_ODONTOLOGICOS / VGASTPRODOSIGV_ATE)",
        "motivo": "Dato financiero posterior; no es variable clínica.",
    },
    {
        "variable": "gasto_hoteleria (GASTO_HOTELERIA_SERVICIO_CLINICO_Y_TOPICO / VGASTHTSCLITOPSIGV_ATE)",
        "motivo": "Dato de facturación de estancia/servicios posterior a la atención.",
    },
    {
        "variable": "gasto_laboratorio (GASTO_EXAMENES_LABORATORIO / VGASTEXAUXLABSIGV_ATE)",
        "motivo": "Gasto financiero en laboratorio; no representa un resultado clínico de laboratorio.",
    },
    {
        "variable": "gasto_imagenes (GASTO_EXAMENES_DE_IMAGENES / VGASTEXAUXIMGSIGV_ATE)",
        "motivo": "Gasto financiero en imágenes; no equivale a un hallazgo radiológico.",
    },
    {
        "variable": "gasto_farmacia (GASTO_EN_FARMACIA / VGASTFARINSSIGV_ATE)",
        "motivo": "Gasto posterior en medicamentos prescritos como consecuencia del diagnóstico.",
    },
    {
        "variable": "gasto_protesis (GASTO_EN_PROTESIS / VGASTPROTSIGV_ATE)",
        "motivo": "Gasto de facturación posterior; prohibido como predictor.",
    },
    {
        "variable": "gasto_exonerados (GASTO_PRODUCTOS_SERVICIOS_MEDICAMENTOS_EXONERADOS / VGASTMEDEXOIGV_ATE)",
        "motivo": "Gasto financiero posterior; prohibido como predictor.",
    },
    {
        "variable": "gasto_otros (GASTO_OTROS / VOGPRESSLDSIGV_ATE)",
        "motivo": "Gasto financiero posterior; prohibido como predictor.",
    },
    {
        "variable": "copagos (TOTAL_COPAGO_FIJO*, TOTAL_COPAGO_VARIABLE*, VCOPAGO*, VCPAGO*)",
        "motivo": "Variables económicas de cobertura/liquidación; sesgo administrativo.",
    },
    {
        "variable": "total_gastos_cubiertos (TOTAL_GASTOS_CUBIERTOS / VTOTGASTCUBSIGV_ATE)",
        "motivo": "Agregado financiero posterior a toda la prestación.",
    },
    {
        "variable": "total_liquidado (TOTAL_LIQUIDADO_IAFAS / VTOTLIQIAFAS_ATE)",
        "motivo": "Liquidación financiera final; fuga administrativa y económica.",
    },
    {
        "variable": "paciente_hash / codigo_ipress_hash / codigo_iafas_hash / correlativo_atencion / prestacion_id",
        "motivo": "Identificadores de persona, establecimiento, aseguradora o comprobante; prohibidos como predictores y en reportes.",
    },
]

ARQUITECTURA_CANDIDATOS_SUSALUD: dict[str, dict[str, Any]] = {
    "bronquitis_aguda": {
        "modelo_id": "bronquitis_aguda",
        "nombre": "Bronquitis aguda",
        "grupo": "EPIDEMIOLOGICO_PREVISTO",
        "columna_objetivo": "dx_bronquitis_aguda",
        "regla_descripcion": "Prefijo CIE-10 J20",
        "tipo_regla": "prefijos",
        "patrones": ("J20",),
    },
    "laringitis_aguda": {
        "modelo_id": "laringitis_aguda",
        "nombre": "Laringitis aguda",
        "grupo": "EPIDEMIOLOGICO_PREVISTO",
        "columna_objetivo": "dx_laringitis_aguda",
        "regla_descripcion": "Prefijo CIE-10 J04",
        "tipo_regla": "prefijos",
        "patrones": ("J04",),
    },
    "covid_19": {
        "modelo_id": "covid_19",
        "nombre": "COVID-19",
        "grupo": "EPIDEMIOLOGICO_PREVISTO",
        "columna_objetivo": "dx_covid_19",
        "regla_descripcion": "Exactos/prefijos U07.1, U07.2 y J12.82 (excluye U07.0)",
        "tipo_regla": "prefijos",
        "patrones": ("U071", "U072", "J1282"),
    },
    "fibrosis_pulmonar": {
        "modelo_id": "fibrosis_pulmonar",
        "nombre": "Fibrosis pulmonar",
        "grupo": "EPIDEMIOLOGICO_PREVISTO",
        "columna_objetivo": "dx_fibrosis_pulmonar",
        "regla_descripcion": "Prefijos específicos J84.1, J84.8, J84.9 (excluye J84 completo / J84.0)",
        "tipo_regla": "prefijos",
        "patrones": ("J841", "J848", "J849"),
    },
    "cancer_pulmon": {
        "modelo_id": "cancer_pulmon",
        "nombre": "Cáncer de pulmón",
        "grupo": "EPIDEMIOLOGICO_PREVISTO",
        "columna_objetivo": "dx_cancer_pulmon",
        "regla_descripcion": "Prefijo CIE-10 C34",
        "tipo_regla": "prefijos",
        "patrones": ("C34",),
    },
    "influenza": {
        "modelo_id": "influenza",
        "nombre": "Influenza",
        "grupo": "EXPERIMENTAL",
        "columna_objetivo": "dx_influenza",
        "regla_descripcion": "Prefijos CIE-10 J09, J10, J11",
        "tipo_regla": "prefijos",
        "patrones": ("J09", "J10", "J11"),
    },
    "bronquiectasias": {
        "modelo_id": "bronquiectasias",
        "nombre": "Bronquiectasias",
        "grupo": "EXPERIMENTAL",
        "columna_objetivo": "dx_bronquiectasias",
        "regla_descripcion": "Prefijo CIE-10 J47",
        "tipo_regla": "prefijos",
        "patrones": ("J47",),
    },
    "tuberculosis_pulmonar": {
        "modelo_id": "tuberculosis_pulmonar",
        "nombre": "Tuberculosis pulmonar",
        "grupo": "EXPERIMENTAL",
        "columna_objetivo": "dx_tuberculosis_pulmonar",
        "regla_descripcion": "Prefijos CIE-10 A15, A16",
        "tipo_regla": "prefijos",
        "patrones": ("A15", "A16"),
    },
    "derrame_pleural": {
        "modelo_id": "derrame_pleural",
        "nombre": "Derrame pleural",
        "grupo": "EXPERIMENTAL",
        "columna_objetivo": "dx_derrame_pleural",
        "regla_descripcion": "Prefijos CIE-10 J90, J91",
        "tipo_regla": "prefijos",
        "patrones": ("J90", "J91"),
    },
    "embolia_pulmonar": {
        "modelo_id": "embolia_pulmonar",
        "nombre": "Embolia pulmonar",
        "grupo": "EXPERIMENTAL",
        "columna_objetivo": "dx_embolia_pulmonar",
        "regla_descripcion": "Prefijo CIE-10 I26",
        "tipo_regla": "prefijos",
        "patrones": ("I26",),
    },
    "sdra": {
        "modelo_id": "sdra",
        "nombre": "Síndrome de dificultad respiratoria aguda",
        "grupo": "EXPERIMENTAL",
        "columna_objetivo": "dx_sdra",
        "regla_descripcion": "Prefijo CIE-10 J80",
        "tipo_regla": "prefijos",
        "patrones": ("J80",),
    },
    "paro_respiratorio": {
        "modelo_id": "paro_respiratorio",
        "nombre": "Paro respiratorio",
        "grupo": "EXPERIMENTAL",
        "columna_objetivo": "dx_paro_respiratorio",
        "regla_descripcion": "Coincidencia exacta exclusiva R09.2 (no R09 completo ni R09.02)",
        "tipo_regla": "exacto",
        "patrones": ("R092",),
    },
}

CANDIDATOS_ORDEN_ESTABLE: tuple[str, ...] = tuple(ARQUITECTURA_CANDIDATOS_SUSALUD.keys())
COLUMNAS_ETIQUETAS_DOCE: tuple[str, ...] = tuple(
    ARQUITECTURA_CANDIDATOS_SUSALUD[k]["columna_objetivo"] for k in CANDIDATOS_ORDEN_ESTABLE
)

ORDEN_GRUPOS_EDAD: tuple[str, ...] = (
    "0-11",
    "12-17",
    "18-29",
    "30-44",
    "45-59",
    "60-74",
    "75+",
    "DESCONOCIDO",
)

COLUMNAS_COHORTE_CANONICA: tuple[str, ...] = (
    "paciente_hash",
    "prestacion_id",
    "fecha_prestacion",
    "periodo",
    "anio",
    "mes",
    "edad",
    "grupo_edad",
    "sexo",
    "departamento_afiliado",
    "departamento_ipress",
    "tipo_afiliacion",
    "tipo_cobertura",
    "subtipo_cobertura",
    "tipo_profesional",
    "codigo_cie10_original",
    "codigo_cie10_normalizado",
    "fuente_archivo",
    "tipo_hospitalizacion",
    "fecha_ingreso",
    "fecha_egreso",
    "tipo_egreso",
    "dias_estancia",
    *COLUMNAS_ETIQUETAS_DOCE,
)

MARCADORES_NO_CSV: tuple[bytes, ...] = (
    b"<!doctype",
    b"<html",
    b"<head",
    b"<body",
    b"<title",
    b"<?xml",
    b"{",
    b"[",
)

CLAVES_NO_EXPUESTAS_EN_REPORTES = (
    "paciente_hash",
    "codigo_ipress_hash",
    "codigo_iafas_hash",
    "numero_doc_pago_hash",
    "NUMERO_DOC_IDENTIDAD_CRIPTO",
    "VNUMDOCIDEN_ATE",
)


def suprimir_celda_pequena(valor: int, umbral: int = 5) -> str | int:
    """
    Regla de privacidad en reportes públicos (Fase 11):
    celdas agregadas con 1 <= valor < 5 se representan como '<5'.
    El cero permanece como 0 para distinguir ausencia real de supresión.
    """
    val = int(valor)
    if 0 < val < umbral:
        return f"<{umbral}"
    return val


def _extraer_periodo_desde_nombre(nombre_archivo: str) -> str:
    low = nombre_archivo.lower()
    meses = {
        "enero": "01",
        "febrero": "02",
        "marzo": "03",
        "abril": "04",
        "mayo": "05",
        "junio": "06",
        "julio": "07",
        "agosto": "08",
        "septiembre": "09",
        "setiembre": "09",
        "octubre": "10",
        "noviembre": "11",
        "diciembre": "12",
    }
    anio_match = re.search(r"(20\d{2})", low)
    anio = anio_match.group(1) if anio_match else "2025"
    for palabra, mm in meses.items():
        if palabra in low:
            return f"{anio}-{mm}"
    m_num = re.search(r"(20\d{2})[-_]?(0[1-9]|1[0-2])", low)
    if m_num:
        return f"{m_num.group(1)}-{m_num.group(2)}"
    return "DESCONOCIDO"


def _sanitizar_texto_sin_rutas_absolutas(texto: str) -> str:
    if not texto:
        return ""

    def _reemp(m: re.Match[str]) -> str:
        raw = m.group(0)
        try:
            return _ruta_relativa_segura(Path(raw))
        except Exception:
            return Path(raw).name

    res = re.sub(r"[A-Za-z]:\\[^\s\"']+", _reemp, texto)
    res = re.sub(r"/(?:Users|home|var|tmp|opt|etc|mnt|app)/[^\s\"']+", _reemp, res)
    return res


def resolver_rutas_fuentes_susalud(
    input_dir: Path = RUTA_FUENTES_SUSALUD_DEFECTO,
    files: list[Path] | None = None,
) -> list[dict[str, Any]]:
    """Resuelve los 4 archivos SUSALUD esperados de forma determinista."""
    if files:
        resueltas: list[dict[str, Any]] = []
        for idx, p in enumerate(files, start=1):
            p_path = Path(p)
            periodo_esp = _extraer_periodo_desde_nombre(p_path.name)
            resueltas.append(
                {
                    "indice": idx,
                    "nombre": p_path.name,
                    "ruta": p_path,
                    "periodo_respaldo": periodo_esp,
                }
            )
        return resueltas

    return [
        {
            "indice": idx,
            "nombre": spec["nombre"],
            "ruta": Path(input_dir) / spec["nombre"],
            "periodo_respaldo": spec["periodo_respaldo"],
        }
        for idx, spec in enumerate(ARCHIVOS_SUSALUD_ESPERADOS, start=1)
    ]


def detectar_formato_y_esquema_susalud(ruta: Path) -> dict[str, Any]:
    """
    Detecta codificación, separador, esquema (descriptivo 40 cols vs TEDEF 39 cols)
    y verifica columnas mínimas sin cargar el archivo completo.
    """
    if not ruta.exists() or not ruta.is_file():
        return {
            "valido": False,
            "existe": False,
            "motivo": "archivo_no_encontrado",
            "ruta_relativa": _ruta_relativa_segura(ruta),
        }

    tam_bytes = int(ruta.stat().st_size)
    if tam_bytes <= 0:
        return {
            "valido": False,
            "existe": True,
            "tamano_bytes": 0,
            "motivo": "archivo_vacio",
            "ruta_relativa": _ruta_relativa_segura(ruta),
        }

    with open(ruta, "rb") as fb:
        muestra_bytes = fb.read(524288)

    if not muestra_bytes.strip():
        return {
            "valido": False,
            "existe": True,
            "tamano_bytes": tam_bytes,
            "motivo": "archivo_sin_contenido",
            "ruta_relativa": _ruta_relativa_segura(ruta),
        }

    muestra_strip = muestra_bytes.lstrip().lower()
    if any(muestra_strip[:64].startswith(m) for m in MARCADORES_NO_CSV):
        return {
            "valido": False,
            "existe": True,
            "tamano_bytes": tam_bytes,
            "motivo": "archivo_html_json_o_xml_renombrado_no_es_csv",
            "ruta_relativa": _ruta_relativa_segura(ruta),
        }

    tiene_bom = muestra_bytes.startswith(b"\xef\xbb\xbf")
    if tiene_bom:
        codificacion = "utf-8-sig"
        try:
            texto_inicio = muestra_bytes.decode(codificacion)
        except UnicodeDecodeError:
            return {
                "valido": False,
                "existe": True,
                "tamano_bytes": tam_bytes,
                "motivo": "error_decodificacion_utf8_bom",
                "ruta_relativa": _ruta_relativa_segura(ruta),
            }
    else:
        try:
            texto_inicio = muestra_bytes.decode("utf-8")
            codificacion = "utf-8"
        except UnicodeDecodeError:
            codificacion = "latin-1"
            texto_inicio = muestra_bytes.decode("latin-1")

    lineas = texto_inicio.splitlines()
    if not lineas or not lineas[0].strip():
        return {
            "valido": False,
            "existe": True,
            "tamano_bytes": tam_bytes,
            "motivo": "encabezado_vacio",
            "ruta_relativa": _ruta_relativa_segura(ruta),
        }

    primera_linea = lineas[0]
    if "<html" in primera_linea.lower() or "<!doctype" in primera_linea.lower():
        return {
            "valido": False,
            "existe": True,
            "tamano_bytes": tam_bytes,
            "motivo": "archivo_html_renombrado_no_es_csv",
            "ruta_relativa": _ruta_relativa_segura(ruta),
        }

    n_pc = primera_linea.count(";")
    n_coma = primera_linea.count(",")
    if n_pc == 0 and n_coma == 0:
        return {
            "valido": False,
            "existe": True,
            "tamano_bytes": tam_bytes,
            "motivo": "separador_no_detectado",
            "ruta_relativa": _ruta_relativa_segura(ruta),
        }
    separador = ";" if n_pc > n_coma else ","

    encabezados = [c.strip() for c in next(csv.reader([primera_linea], delimiter=separador))]
    enc_set = set(encabezados)
    n_cols = len(encabezados)

    if "PRIMER_DIAGNOSTICO" in enc_set and "NUMERO_DOC_IDENTIDAD_CRIPTO" in enc_set:
        esquema = "descriptivo_40cols" if n_cols == 40 else f"descriptivo_{n_cols}cols"
    elif "VPRIDIAGCIE_ATE" in enc_set and "VNUMDOCIDEN_ATE" in enc_set:
        esquema = "tedef_tecnico_39cols" if n_cols == 39 else f"tedef_tecnico_{n_cols}cols"
    elif "diagnostico_cie10" in enc_set and "paciente_hash" in enc_set:
        esquema = f"canonico_{n_cols}cols"
    else:
        return {
            "valido": False,
            "existe": True,
            "tamano_bytes": tam_bytes,
            "codificacion": codificacion,
            "separador": separador,
            "cantidad_columnas": n_cols,
            "motivo": "esquema_no_reconocido_ni_descriptivo_ni_tedef",
            "ruta_relativa": _ruta_relativa_segura(ruta),
        }

    # Mapear columnas canónicas presentes
    mapa_col: dict[str, str] = {}
    faltantes_minimas: list[str] = []
    for canon, candidatas in MAPEO_CANONICO_SUSALUD.items():
        encontrada = next((c for c in candidatas if c in enc_set), None)
        if encontrada:
            mapa_col[canon] = encontrada
        elif canon in COLUMNAS_MINIMAS_CANONICAS:
            faltantes_minimas.append(canon)

    if faltantes_minimas:
        return {
            "valido": False,
            "existe": True,
            "tamano_bytes": tam_bytes,
            "codificacion": codificacion,
            "separador": separador,
            "esquema": esquema,
            "cantidad_columnas": n_cols,
            "motivo": f"faltan_columnas_minimas:{faltantes_minimas}",
            "ruta_relativa": _ruta_relativa_segura(ruta),
        }

    return {
        "valido": True,
        "existe": True,
        "tamano_bytes": tam_bytes,
        "codificacion": codificacion,
        "tiene_bom": tiene_bom,
        "separador": separador,
        "esquema": esquema,
        "cantidad_columnas": n_cols,
        "tiene_periodo_publicacion": "periodo" in mapa_col,
        "encabezados": encabezados,
        "mapa_canonico_a_fuente": mapa_col,
        "ruta_relativa": _ruta_relativa_segura(ruta),
    }


def _verificar_muestra_archivo(ruta: Path, info_esquema: dict[str, Any], nrows: int = 2000) -> dict[str, Any]:
    mapa = info_esquema["mapa_canonico_a_fuente"]
    cols_leer = [
        mapa[k]
        for k in ("diagnostico_cie10", "paciente_hash", "fecha_prestacion", "fecha_nacimiento", "sexo")
        if k in mapa
    ]
    df_m = pd.read_csv(
        ruta,
        encoding=info_esquema["codificacion"],
        sep=info_esquema["separador"],
        usecols=cols_leer,
        nrows=nrows,
        dtype=str,
        keep_default_na=False,
    )
    if df_m.empty:
        return {"ok": False, "motivo": "archivo_sin_filas_de_datos", "filas_muestra": 0}

    col_dx = mapa["diagnostico_cie10"]
    col_pac = mapa["paciente_hash"]
    col_fp = mapa["fecha_prestacion"]
    col_fn = mapa["fecha_nacimiento"]
    col_sx = mapa["sexo"]

    dx_no_vacios = int((df_m[col_dx].str.strip() != "").sum())
    if dx_no_vacios == 0:
        return {
            "ok": False,
            "motivo": "columna_diagnostico_completamente_vacia_en_muestra",
            "filas_muestra": int(len(df_m)),
        }

    return {
        "ok": True,
        "motivo": None,
        "filas_muestra": int(len(df_m)),
        "diagnostico_no_vacio_muestra": dx_no_vacios,
        "paciente_hash_no_vacio_muestra": int((df_m[col_pac].str.strip() != "").sum()),
        "fecha_prestacion_no_vacia_muestra": int((df_m[col_fp].str.strip() != "").sum()),
        "fecha_nacimiento_no_vacia_muestra": int((df_m[col_fn].str.strip() != "").sum()),
        "sexo_no_vacio_muestra": int((df_m[col_sx].str.strip() != "").sum()),
    }


def prevalidar_fuentes_susalud(
    input_dir: Path = RUTA_FUENTES_SUSALUD_DEFECTO,
    files: list[Path] | None = None,
    output_dir: Path = RUTA_SALIDA_SUSALUD_DEFECTO,
    reports_dir: Path = RUTA_REPORTES_SUSALUD_DEFECTO,
    force: bool = False,
    nrows_muestra: int = 2000,
) -> dict[str, Any]:
    """
    Ejecuta la prevalidación completa (--validate-only) cumpliendo los 21 controles de Fase 2
    sin crear cohorte, particiones, PKL ni ejecutar entrenamiento.
    """
    rutas_especificadas = resolver_rutas_fuentes_susalud(input_dir=input_dir, files=files)
    hay_pyarrow = importlib.util.find_spec("pyarrow") is not None
    nombre_salida = (
        "cohorte_susalud_2025_sep_dic.parquet"
        if hay_pyarrow
        else "cohorte_susalud_2025_sep_dic.csv.gz"
    )
    ruta_salida = output_dir / nombre_salida

    archivos_detalle: list[dict[str, Any]] = []
    faltantes: list[str] = []
    errores_validacion: list[str] = []

    for item in rutas_especificadas:
        ruta: Path = item["ruta"]
        info = detectar_formato_y_esquema_susalud(ruta)
        if not info.get("existe"):
            faltantes.append(item["nombre"])
            archivos_detalle.append(
                {
                    "archivo": item["nombre"],
                    "periodo_respaldo": item["periodo_respaldo"],
                    "existe": False,
                    "valido": False,
                    "motivo": info["motivo"],
                    "ruta_relativa": _ruta_relativa_segura(ruta),
                }
            )
            continue

        if not info.get("valido"):
            errores_validacion.append(f"{item['nombre']}: {info['motivo']}")
            archivos_detalle.append(
                {
                    "archivo": item["nombre"],
                    "periodo_respaldo": item["periodo_respaldo"],
                    "existe": True,
                    "valido": False,
                    "motivo": info["motivo"],
                    "tamano_bytes": info.get("tamano_bytes"),
                    "codificacion": info.get("codificacion"),
                    "separador": info.get("separador"),
                    "cantidad_columnas": info.get("cantidad_columnas"),
                    "ruta_relativa": info["ruta_relativa"],
                }
            )
            continue

        muestra_res = _verificar_muestra_archivo(ruta, info, nrows=nrows_muestra)
        if not muestra_res["ok"]:
            errores_validacion.append(f"{item['nombre']}: {muestra_res['motivo']}")
            archivos_detalle.append(
                {
                    "archivo": item["nombre"],
                    "periodo_respaldo": item["periodo_respaldo"],
                    "existe": True,
                    "valido": False,
                    "motivo": muestra_res["motivo"],
                    "tamano_bytes": info["tamano_bytes"],
                    "codificacion": info["codificacion"],
                    "separador": info["separador"],
                    "esquema": info["esquema"],
                    "cantidad_columnas": info["cantidad_columnas"],
                    "ruta_relativa": info["ruta_relativa"],
                }
            )
            continue

        archivos_detalle.append(
            {
                "archivo": item["nombre"],
                "periodo_respaldo": item["periodo_respaldo"],
                "existe": True,
                "valido": True,
                "tamano_bytes": info["tamano_bytes"],
                "tamano_mb": round(info["tamano_bytes"] / (1024 * 1024), 2),
                "codificacion": info["codificacion"],
                "tiene_bom": info["tiene_bom"],
                "separador": info["separador"],
                "esquema": info["esquema"],
                "cantidad_columnas": info["cantidad_columnas"],
                "tiene_periodo_publicacion": info["tiene_periodo_publicacion"],
                "muestra_validada": muestra_res,
                "ruta_relativa": info["ruta_relativa"],
            }
        )

    # Espacio libre en disco
    ancla_disco = output_dir
    while not ancla_disco.exists() and ancla_disco != ancla_disco.parent:
        ancla_disco = ancla_disco.parent
    disco = shutil.disk_usage(str(ancla_disco if ancla_disco.exists() else RUTA_RAIZ_BACKEND))
    espacio_libre_mb = round(disco.free / (1024 * 1024), 2)
    espacio_ok = espacio_libre_mb >= 500.0
    if not espacio_ok:
        errores_validacion.append(
            f"Espacio insuficiente en disco ({espacio_libre_mb} MB < 500 MB requeridos)."
        )

    # Verificar que no exista salida previa sin --force
    sobrescritura_bloqueada = False
    for candidato_out in (
        output_dir / "cohorte_susalud_2025_sep_dic.parquet",
        output_dir / "cohorte_susalud_2025_sep_dic.csv.gz",
    ):
        if candidato_out.exists() and not force:
            sobrescritura_bloqueada = True
            errores_validacion.append(
                f"La salida '{candidato_out.name}' ya existe; use --force para sobrescribir."
            )

    if faltantes and not any(a.get("existe") and not a.get("valido") for a in archivos_detalle):
        estado = "FUENTES_FALTANTES"
        codigo_salida = 2
    elif errores_validacion or faltantes:
        estado = "FUENTES_INVALIDAS"
        codigo_salida = 3
    else:
        estado = "FUENTES_VALIDAS"
        codigo_salida = 0

    reporte = {
        "fecha_validacion_utc": datetime.now(timezone.utc).isoformat(),
        "modo": "validate-only",
        "estado_general": estado,
        "codigo_salida": codigo_salida,
        "cohorte_creada": False,
        "particiones_creadas": False,
        "pkl_creados": 0,
        "entrenamiento_ejecutado": False,
        "motor_parquet_disponible": hay_pyarrow,
        "formato_salida_previsto": "parquet" if hay_pyarrow else "csv.gz",
        "dependencia_parquet_nota": (
            "pyarrow disponible"
            if hay_pyarrow
            else "pyarrow no instalado en entorno ni requirements.txt; se usará cohorte_susalud_2025_sep_dic.csv.gz"
        ),
        "ruta_salida_prevista_relativa": _ruta_relativa_segura(ruta_salida),
        "espacio_disco_libre_mb": espacio_libre_mb,
        "espacio_disco_suficiente": espacio_ok,
        "sobrescritura_sin_force_detectada": sobrescritura_bloqueada,
        "total_archivos_evaluados": len(archivos_detalle),
        "archivos_faltantes": faltantes,
        "errores_validacion": errores_validacion,
        "archivos": archivos_detalle,
        "sin_identificadores_individuales": True,
        "sin_rutas_absolutas": True,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    ruta_rep = reports_dir / "prevalidacion_fuentes.json"
    _escritura_atomica_json(ruta_rep, reporte)
    reporte["ruta_reporte_relativa"] = _ruta_relativa_segura(ruta_rep)
    return reporte


def _parsear_fechas_vectorizado(serie: pd.Series) -> pd.Series:
    """Parsea fechas YYYYMMDD rápidamente con respaldo ISO para filas atípicas."""
    limpio = serie.str.strip()
    dt = pd.to_datetime(limpio, format="%Y%m%d", errors="coerce")
    mask_reintento = (limpio != "") & dt.isna()
    if bool(mask_reintento.any()):
        dt.loc[mask_reintento] = pd.to_datetime(limpio[mask_reintento], errors="coerce")
    return dt


def _normalizar_periodo_publicacion(
    serie_periodo: pd.Series | None,
    dt_prestacion: pd.Series,
    periodo_respaldo_archivo: str,
) -> tuple[pd.Series, int]:
    """
    Normaliza PERIODO_PUBLICACION (MMYYYY -> YYYY-MM). Si no existe o es vacío (diciembre),
    deriva YYYY-MM desde fecha_prestacion, usando el periodo del nombre de archivo solo como respaldo.
    """
    n = len(dt_prestacion)
    fp_ym = dt_prestacion.dt.strftime("%Y-%m")
    mask_fp_valida = dt_prestacion.notna()

    res = pd.Series([""] * n, index=dt_prestacion.index, dtype="object")
    usado_respaldo_archivo = 0

    if serie_periodo is not None:
        raw = serie_periodo.str.strip()
        # Formato MMYYYY (ej. 092025 -> 2025-09)
        m_mmyyyy = raw.str.match(r"^(0[1-9]|1[0-2])(20\d{2})$", na=False)
        res.loc[m_mmyyyy] = raw.loc[m_mmyyyy].str.slice(2, 6) + "-" + raw.loc[m_mmyyyy].str.slice(0, 2)

        # Formato YYYYMM (ej. 202509 -> 2025-09)
        m_yyyymm = raw.str.match(r"^(20\d{2})(0[1-9]|1[0-2])$", na=False)
        res.loc[m_yyyymm] = raw.loc[m_yyyymm].str.slice(0, 4) + "-" + raw.loc[m_yyyymm].str.slice(4, 6)

        # Formato YYYY-MM ya normalizado
        m_ym = raw.str.match(r"^(20\d{2})-(0[1-9]|1[0-2])$", na=False)
        res.loc[m_ym] = raw.loc[m_ym]

    mask_faltante = res == ""
    if bool(mask_faltante.any()):
        mask_desde_fp = mask_faltante & mask_fp_valida
        res.loc[mask_desde_fp] = fp_ym.loc[mask_desde_fp]
        mask_archivo = mask_faltante & (~mask_fp_valida)
        usado_respaldo_archivo = int(mask_archivo.sum())
        if usado_respaldo_archivo > 0:
            res.loc[mask_archivo] = periodo_respaldo_archivo

    return res, usado_respaldo_archivo


def _extraer_departamento_desde_ubigeo(serie_ubigeo: pd.Series) -> tuple[pd.Series, int]:
    """Mapea los 2 primeros dígitos de UBIGEO INEI válido (6 dígitos, 01..25) a departamento."""
    limpio = serie_ubigeo.str.strip()
    limpio = limpio.str.replace(r"\.0$", "", regex=True)
    # Rellenar a 6 dígitos si llegó como 5 dígitos numéricos sin cero inicial (p. ej. 40101 -> 040101)
    mask_5 = limpio.str.match(r"^\d{5}$", na=False)
    if bool(mask_5.any()):
        limpio = limpio.where(~mask_5, "0" + limpio)

    mask_6 = limpio.str.match(r"^\d{6}$", na=False)
    cod_dep = limpio.str.slice(0, 2).where(mask_6, "")
    dep = cod_dep.map(MAPA_DEPARTAMENTOS_UBIGEO).fillna("DESCONOCIDO")
    # Todo registro cuya entrada no sea UBIGEO válido (incluyendo vacío o fuera de 01..25) cuenta como ubigeo inválido
    ubigeos_invalidos = int((dep == "DESCONOCIDO").sum())
    return dep, ubigeos_invalidos


def normalizar_cie10_serie(serie_original: pd.Series) -> tuple[pd.Series, pd.Series]:
    """
    Conserva codigo_cie10_original intacto externamente y genera:
    - codigo_cie10_normalizado (mayúsculas, sin espacios, conserva letras/números/punto; '' si ausente)
    - serie_compacta (sin puntos solo para comparación interna de reglas CIE-10)
    """
    sin_esp = serie_original.str.upper().str.replace(r"\s+", "", regex=True)
    # Limpiar caracteres extraños distintos de A-Z, 0-9 o '.' únicamente en la representación normalizada
    norm = sin_esp.str.replace(r"[^A-Z0-9.]", "", regex=True)
    comp = norm.str.replace(".", "", regex=False)
    return norm, comp


def evaluar_doce_etiquetas_cie10(serie_compacta: pd.Series) -> dict[str, np.ndarray]:
    """Evalúa vectorizadamente las 12 reglas CIE-10 sobre códigos sin punto."""
    etiquetas: dict[str, np.ndarray] = {}
    for cid in CANDIDATOS_ORDEN_ESTABLE:
        spec = ARQUITECTURA_CANDIDATOS_SUSALUD[cid]
        col_dx = spec["columna_objetivo"]
        if spec["tipo_regla"] == "exacto":
            objetivo_exacto = spec["patrones"][0]
            mask = serie_compacta == objetivo_exacto
        else:
            mask = serie_compacta.str.startswith(spec["patrones"], na=False)
        etiquetas[col_dx] = mask.to_numpy(dtype=np.int8)
    return etiquetas


def normalizar_chunk_susalud(
    chunk_raw: pd.DataFrame,
    info_esquema: dict[str, Any],
    fuente_nombre: str,
    periodo_respaldo_archivo: str,
    offset_fila: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Transforma un chunk crudo al esquema canónico de SUSALUD y acumula métricas locales
    sin utilizar variables prohibidas como predictores.
    """
    mapa_inv = {src: canon for canon, src in info_esquema["mapa_canonico_a_fuente"].items()}
    df_src = chunk_raw.rename(columns=mapa_inv)
    n = int(len(df_src))
    fuente_corta = periodo_respaldo_archivo.replace("-", "")

    def _get_str_col(nombre: str) -> pd.Series:
        if nombre in df_src.columns:
            return df_src[nombre].astype(str)
        return pd.Series([""] * n, index=df_src.index, dtype="object")

    paciente_raw = _get_str_col("paciente_hash").str.strip()
    correlativo_raw = _get_str_col("correlativo_atencion").str.strip()
    ipress_raw = _get_str_col("codigo_ipress_hash").str.strip()
    docpago_raw = _get_str_col("numero_doc_pago_hash").str.strip()

    idx_global = pd.Series(np.arange(offset_fila + 1, offset_fila + n + 1, dtype=np.int64), index=df_src.index).astype(str)
    corr_clean = correlativo_raw.where(correlativo_raw != "", "SIN_CORR")
    prestacion_id = fuente_corta + "_" + corr_clean + "_" + idx_global

    # Fechas y edad
    dt_fp = _parsear_fechas_vectorizado(_get_str_col("fecha_prestacion"))
    dt_fn = _parsear_fechas_vectorizado(_get_str_col("fecha_nacimiento"))
    fechas_prest_invalidas = int(dt_fp.isna().sum())
    fechas_nac_invalidas = int(dt_fn.isna().sum())

    fecha_prest_str = dt_fp.dt.strftime("%Y-%m-%d").fillna("")

    serie_per_src = _get_str_col("periodo") if "periodo" in df_src.columns else None
    periodo, periodo_respaldo_usado = _normalizar_periodo_publicacion(
        serie_per_src,
        dt_prestacion=dt_fp,
        periodo_respaldo_archivo=periodo_respaldo_archivo,
    )

    anio = dt_fp.dt.year.fillna(0).astype(int).astype(str)
    mask_anio_bad = dt_fp.isna()
    if bool(mask_anio_bad.any()):
        anio.loc[mask_anio_bad] = periodo.loc[mask_anio_bad].str.slice(0, 4)

    mes_num = dt_fp.dt.month.fillna(0).astype(int)
    mes = mes_num.astype(str).str.zfill(2)
    if bool(mask_anio_bad.any()):
        mes.loc[mask_anio_bad] = periodo.loc[mask_anio_bad].str.slice(5, 7)

    # Edad calculada (excluir < 0 o > 120 -> DESCONOCIDO)
    edad_calc = np.where(
        dt_fp.notna() & dt_fn.notna(),
        (
            dt_fp.dt.year.fillna(0).to_numpy(dtype=np.int32)
            - dt_fn.dt.year.fillna(0).to_numpy(dtype=np.int32)
            - (
                (dt_fp.dt.month.fillna(0) < dt_fn.dt.month.fillna(0))
                | (
                    (dt_fp.dt.month.fillna(0) == dt_fn.dt.month.fillna(0))
                    & (dt_fp.dt.day.fillna(0) < dt_fn.dt.day.fillna(0))
                )
            ).to_numpy(dtype=np.int32)
        ),
        -999,
    )
    mask_edad_fuera_rango = dt_fp.notna() & dt_fn.notna() & ((edad_calc < 0) | (edad_calc > 120))
    edades_fuera_rango = int(mask_edad_fuera_rango.sum())
    mask_edad_valida = (edad_calc >= 0) & (edad_calc <= 120)

    edad_col = pd.Series(pd.NA, index=df_src.index, dtype="Int64")
    edad_col.loc[mask_edad_valida] = edad_calc[mask_edad_valida]

    condiciones_edad = [
        mask_edad_valida & (edad_calc <= 11),
        mask_edad_valida & (edad_calc >= 12) & (edad_calc <= 17),
        mask_edad_valida & (edad_calc >= 18) & (edad_calc <= 29),
        mask_edad_valida & (edad_calc >= 30) & (edad_calc <= 44),
        mask_edad_valida & (edad_calc >= 45) & (edad_calc <= 59),
        mask_edad_valida & (edad_calc >= 60) & (edad_calc <= 74),
        mask_edad_valida & (edad_calc >= 75),
    ]
    grupo_edad = pd.Series(
        np.select(
            condiciones_edad,
            ["0-11", "12-17", "18-29", "30-44", "45-59", "60-74", "75+"],
            default="DESCONOCIDO",
        ),
        index=df_src.index,
        dtype="object",
    )
    edades_desconocidas = int((grupo_edad == "DESCONOCIDO").sum())

    # Sexo
    sx_up = _get_str_col("sexo").str.strip().str.upper()
    sexo = pd.Series(
        np.select(
            [
                sx_up.isin(["1", "M", "MASCULINO", "HOMBRE"]),
                sx_up.isin(["2", "F", "FEMENINO", "MUJER"]),
            ],
            ["M", "F"],
            default="DESCONOCIDO",
        ),
        index=df_src.index,
        dtype="object",
    )
    sexo_desconocido = int((sexo == "DESCONOCIDO").sum())

    # Departamentos desde UBIGEO
    dep_afil, ubigeo_afil_inv = _extraer_departamento_desde_ubigeo(_get_str_col("ubigeo_afiliado"))
    dep_ipress, ubigeo_ipress_inv = _extraer_departamento_desde_ubigeo(_get_str_col("ubigeo_ipress"))

    # Variables administrativas permitidas (manteniendo valores limpios o DESCONOCIDO)
    def _limpiar_cat(nombre: str) -> pd.Series:
        s = _get_str_col(nombre).str.strip().str.upper()
        return s.where(s != "", "DESCONOCIDO")

    tipo_afiliacion = _limpiar_cat("tipo_afiliacion")
    tipo_cobertura = _limpiar_cat("tipo_cobertura")
    subtipo_cobertura = _limpiar_cat("subtipo_cobertura")
    tipo_profesional = _limpiar_cat("tipo_profesional")

    # Variables descriptivas de hospitalización (NUNCA predictores)
    tipo_hosp = _limpiar_cat("tipo_hospitalizacion")
    fec_ing = _parsear_fechas_vectorizado(_get_str_col("fecha_ingreso")).dt.strftime("%Y-%m-%d").fillna("")
    fec_egr = _parsear_fechas_vectorizado(_get_str_col("fecha_egreso")).dt.strftime("%Y-%m-%d").fillna("")
    tipo_egr = _limpiar_cat("tipo_egreso")
    dias_est = pd.to_numeric(_get_str_col("dias_estancia").str.strip(), errors="coerce").astype("Int64")

    # CIE-10 y 12 objetivos
    cie_orig = _get_str_col("diagnostico_cie10")
    cie_norm, cie_comp = normalizar_cie10_serie(cie_orig)
    dx_ausente = int((cie_norm == "").sum())
    pac_ausente = int((paciente_raw == "").sum())

    etiquetas_arr = evaluar_doce_etiquetas_cie10(cie_comp)

    data_canon: dict[str, Any] = {
        "paciente_hash": paciente_raw,
        "prestacion_id": prestacion_id,
        "fecha_prestacion": fecha_prest_str,
        "periodo": periodo,
        "anio": anio,
        "mes": mes,
        "edad": edad_col,
        "grupo_edad": grupo_edad,
        "sexo": sexo,
        "departamento_afiliado": dep_afil,
        "departamento_ipress": dep_ipress,
        "tipo_afiliacion": tipo_afiliacion,
        "tipo_cobertura": tipo_cobertura,
        "subtipo_cobertura": subtipo_cobertura,
        "tipo_profesional": tipo_profesional,
        "codigo_cie10_original": cie_orig,
        "codigo_cie10_normalizado": cie_norm,
        "fuente_archivo": fuente_nombre,
        "tipo_hospitalizacion": tipo_hosp,
        "fecha_ingreso": fec_ing,
        "fecha_egreso": fec_egr,
        "tipo_egreso": tipo_egr,
        "dias_estancia": dias_est,
    }
    for col_dx in COLUMNAS_ETIQUETAS_DOCE:
        data_canon[col_dx] = etiquetas_arr[col_dx]

    df_canon = pd.DataFrame(data_canon)

    # Hashes ligeros 64-bit internos para agregación exacta sin saturar RAM
    pac_u64 = pd.util.hash_pandas_object(paciente_raw, index=False).to_numpy(dtype=np.uint64)
    pac_u64 = np.where((paciente_raw != "").to_numpy(), pac_u64, np.uint64(0))

    # Hash de fila exacta excluyendo prestacion_id y fuente_archivo para detectar filas repetidas dentro o entre tablas
    cols_dup_exacto = [c for c in df_src.columns]
    raw_row_u64 = pd.util.hash_pandas_object(df_src[cols_dup_exacto], index=False).to_numpy(dtype=np.uint64)

    clave_corr_df = pd.DataFrame(
        {
            "fuente": fuente_corta,
            "ipress": ipress_raw,
            "doc": docpago_raw,
            "corr": correlativo_raw,
        }
    )
    corr_u64 = pd.util.hash_pandas_object(clave_corr_df, index=False).to_numpy(dtype=np.uint64)

    bitmask = np.zeros(n, dtype=np.uint16)
    for bit_idx, col_dx in enumerate(COLUMNAS_ETIQUETAS_DOCE):
        bitmask |= (etiquetas_arr[col_dx].astype(np.uint16) << bit_idx)

    metricas_chunk = {
        "filas": n,
        "diagnostico_ausente": dx_ausente,
        "paciente_hash_ausente": pac_ausente,
        "fechas_prestacion_invalidas": fechas_prest_invalidas,
        "fechas_nacimiento_invalidas": fechas_nac_invalidas,
        "edades_fuera_rango": edades_fuera_rango,
        "edades_desconocidas": edades_desconocidas,
        "sexo_desconocido": sexo_desconocido,
        "ubigeo_afiliado_invalido": ubigeo_afil_inv,
        "ubigeo_ipress_invalido": ubigeo_ipress_inv,
        "periodo_respaldo_archivo": periodo_respaldo_usado,
        "cie10_unicos_chunk": set(cie_norm[cie_norm != ""].unique().tolist()),
        "pac_u64": pac_u64,
        "raw_row_u64": raw_row_u64,
        "corr_u64": corr_u64,
        "bitmask": bitmask,
    }
    return df_canon, metricas_chunk


def _proponer_particion_paciente_70_15_15(
    pac_u64: np.ndarray,
    bitmask: np.ndarray,
    semilla: int = 42,
) -> dict[str, Any]:
    """
    Diseña la partición agrupada por paciente (70% train / 15% val / 15% test)
    estratificada por enfermedad positiva más rara y determinista con semilla 42.
    No escribe archivos definitivos de entrenamiento.
    """
    valid_mask = pac_u64 != 0
    pac_valid = pac_u64[valid_mask]
    bm_valid = bitmask[valid_mask]

    if len(pac_valid) == 0:
        return {
            "semilla": semilla,
            "fracciones_objetivo": {"train": 0.70, "validation": 0.15, "test": 0.15},
            "interseccion_train_val": 0,
            "interseccion_train_test": 0,
            "interseccion_val_test": 0,
            "pacientes_totales": 0,
            "por_candidato": {},
        }

    # Ordenar por pac_u64 para agrupar rápidamente por paciente en NumPy C-speed
    orden = np.argsort(pac_valid, kind="mergesort")
    pac_sorted = pac_valid[orden]
    bm_sorted = bm_valid[orden]

    cambios = np.flatnonzero(np.concatenate(([True], pac_sorted[1:] != pac_sorted[:-1])))
    pac_unicos = pac_sorted[cambios]
    bm_paciente = np.bitwise_or.reduceat(bm_sorted, cambios)
    conteo_prest_pac = np.diff(np.append(cambios, len(pac_sorted)))

    # Precalcular positivos por candidato para ordenar los más raros primero
    n_pac = len(pac_unicos)
    pos_pac_por_cand = [int(((bm_paciente & (1 << i)) != 0).sum()) for i in range(12)]
    orden_cands_raros = sorted(range(12), key=lambda i: (pos_pac_por_cand[i], CANDIDATOS_ORDEN_ESTABLE[i]))

    # Asignar cada paciente al estrato del diagnóstico más raro que posee (o -1 si ninguno)
    estrato_pac = np.full(n_pac, -1, dtype=np.int16)
    for bit_idx in orden_cands_raros:
        m = (estrato_pac == -1) & ((bm_paciente & (1 << bit_idx)) != 0)
        estrato_pac[m] = bit_idx

    # Partición por estrato: 0=train, 1=validation, 2=test
    split_pac = np.zeros(n_pac, dtype=np.int8)
    rng = np.random.default_rng(semilla)

    for s_val in [*orden_cands_raros, -1]:
        idxs = np.flatnonzero(estrato_pac == s_val)
        m_len = len(idxs)
        if m_len == 0:
            continue
        perm = idxs[rng.permutation(m_len)]
        if m_len == 1:
            split_pac[perm[0]] = 0
        elif m_len == 2:
            split_pac[perm[0]] = 0
            split_pac[perm[1]] = 2
        else:
            n_val = max(1, int(round(m_len * 0.15)))
            n_test = max(1, int(round(m_len * 0.15)))
            while n_val + n_test >= m_len:
                if n_test > 1:
                    n_test -= 1
                elif n_val > 1:
                    n_val -= 1
                else:
                    break
            n_train = m_len - n_val - n_test
            split_pac[perm[:n_train]] = 0
            split_pac[perm[n_train : n_train + n_val]] = 1
            split_pac[perm[n_train + n_val :]] = 2

    # Verificación explícita de intersecciones vacías entre conjuntos de pacientes
    pac_tr = set(pac_unicos[split_pac == 0].tolist())
    pac_va = set(pac_unicos[split_pac == 1].tolist())
    pac_te = set(pac_unicos[split_pac == 2].tolist())
    inter_tr_va = len(pac_tr & pac_va)
    inter_tr_te = len(pac_tr & pac_te)
    inter_va_te = len(pac_va & pac_te)

    # También necesitamos conteos de prestaciones por split usando bitmask original
    # Construir conteo de prestaciones por paciente para cada bit? Más exacto con bm_sorted y reduce por split:
    prest_split = np.repeat(split_pac, conteo_prest_pac)

    por_candidato: dict[str, dict[str, Any]] = {}
    for bit_idx, cid in enumerate(CANDIDATOS_ORDEN_ESTABLE):
        pos_pac_mask = (bm_paciente & (1 << bit_idx)) != 0
        neg_pac_mask = ~pos_pac_mask
        pos_prest_mask = (bm_sorted & (1 << bit_idx)) != 0
        neg_prest_mask = ~pos_prest_mask

        por_candidato[cid] = {
            "pacientes_positivos_train": int((pos_pac_mask & (split_pac == 0)).sum()),
            "pacientes_positivos_val": int((pos_pac_mask & (split_pac == 1)).sum()),
            "pacientes_positivos_test": int((pos_pac_mask & (split_pac == 2)).sum()),
            "pacientes_negativos_train": int((neg_pac_mask & (split_pac == 0)).sum()),
            "pacientes_negativos_val": int((neg_pac_mask & (split_pac == 1)).sum()),
            "pacientes_negativos_test": int((neg_pac_mask & (split_pac == 2)).sum()),
            "prestaciones_positivas_train": int((pos_prest_mask & (prest_split == 0)).sum()),
            "prestaciones_positivas_val": int((pos_prest_mask & (prest_split == 1)).sum()),
            "prestaciones_positivas_test": int((pos_prest_mask & (prest_split == 2)).sum()),
        }

    return {
        "semilla": semilla,
        "estrategia": "agrupada_por_paciente_estratificada_por_diagnostico_mas_raro",
        "archivo_definitivo_creado": False,
        "fracciones_objetivo": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "pacientes_totales": int(n_pac),
        "pacientes_train": int((split_pac == 0).sum()),
        "pacientes_validation": int((split_pac == 1).sum()),
        "pacientes_test": int((split_pac == 2).sum()),
        "interseccion_train_val": inter_tr_va,
        "interseccion_train_test": inter_tr_te,
        "interseccion_val_test": inter_va_te,
        "por_candidato": por_candidato,
    }


def _analizar_duplicados_y_pacientes(
    pac_u64: np.ndarray,
    raw_row_u64: np.ndarray,
    corr_u64: np.ndarray,
    bitmask: np.ndarray,
) -> dict[str, Any]:
    """Calcula duplicados exactos, duplicados de correlativo y métricas exactas por paciente."""
    total_filas = int(len(raw_row_u64))

    # Duplicados exactos
    _, idx_unicos_exactos = np.unique(raw_row_u64, return_index=True)
    mask_sin_dup_exactos = np.zeros(total_filas, dtype=bool)
    mask_sin_dup_exactos[idx_unicos_exactos] = True
    duplicados_exactos = total_filas - int(len(idx_unicos_exactos))

    # Duplicados por correlativo de comprobante/atención
    _, idx_unicos_corr = np.unique(corr_u64, return_index=True)
    duplicados_correlativo = total_filas - int(len(idx_unicos_corr))

    # Conteo global de pacientes únicos y repetición global
    valid_mask = pac_u64 != 0
    pac_valid = pac_u64[valid_mask]
    bm_valid = bitmask[valid_mask]
    mask_sin_dup_valid = mask_sin_dup_exactos[valid_mask]

    if len(pac_valid) > 0:
        orden = np.argsort(pac_valid, kind="mergesort")
        pac_sorted = pac_valid[orden]
        bm_sorted = bm_valid[orden]
        dedup_sorted = mask_sin_dup_valid[orden]

        cambios = np.flatnonzero(np.concatenate(([True], pac_sorted[1:] != pac_sorted[:-1])))
        pac_unicos = int(len(cambios))
        prest_por_pac = np.diff(np.append(cambios, len(pac_sorted)))
        pac_con_repeticion = int((prest_por_pac > 1).sum())
        bm_pac = np.bitwise_or.reduceat(bm_sorted, cambios)
    else:
        pac_sorted = np.empty(0, dtype=np.uint64)
        bm_sorted = np.empty(0, dtype=np.uint16)
        dedup_sorted = np.empty(0, dtype=bool)
        cambios = np.empty(0, dtype=np.int64)
        pac_unicos = 0
        prest_por_pac = np.empty(0, dtype=np.int64)
        pac_con_repeticion = 0
        bm_pac = np.empty(0, dtype=np.uint16)

    # Efecto de duplicados exactos y métricas por candidato
    efecto_duplicados_por_candidato: dict[str, dict[str, int]] = {}
    repeticion_por_candidato: dict[str, dict[str, Any]] = {}
    pacientes_pos_por_candidato: dict[str, int] = {}
    prestaciones_pos_por_candidato: dict[str, int] = {}
    cobertura_pos_con_paciente_pct: dict[str, float] = {}

    for bit_idx, cid in enumerate(CANDIDATOS_ORDEN_ESTABLE):
        pos_all = (bitmask & (1 << bit_idx)) != 0
        prest_pos = int(pos_all.sum())
        prest_pos_sin_dup = int((pos_all & mask_sin_dup_exactos).sum())

        if len(pac_valid) > 0:
            pos_valid = (bm_sorted & (1 << bit_idx)) != 0
            pac_pos_valid = pac_sorted[pos_valid]
            if len(pac_pos_valid) > 0:
                u_pos_vals, counts_pos = np.unique(pac_pos_valid, return_counts=True)
                pac_pos_unicos = int(len(u_pos_vals))
                media_rep = round(float(np.mean(counts_pos)), 3)
                mediana_rep = float(np.median(counts_pos))
                p90_rep = float(np.percentile(counts_pos, 90))
                max_rep = int(np.max(counts_pos))
                pct_con_rep = round(float((counts_pos > 1).mean() * 100.0), 2)
            else:
                pac_pos_unicos = 0
                media_rep = 0.0
                mediana_rep = 0.0
                p90_rep = 0.0
                max_rep = 0
                pct_con_rep = 0.0

            # Pacientes positivos únicos eliminando duplicados exactos
            pos_dedup = pos_valid & dedup_sorted
            pac_pos_dedup = pac_sorted[pos_dedup]
            pac_pos_unicos_sin_dup = int(len(np.unique(pac_pos_dedup))) if len(pac_pos_dedup) else 0
        else:
            pac_pos_unicos = 0
            pac_pos_unicos_sin_dup = 0
            media_rep = 0.0
            mediana_rep = 0.0
            p90_rep = 0.0
            max_rep = 0
            pct_con_rep = 0.0

        prestaciones_pos_por_candidato[cid] = prest_pos
        pacientes_pos_por_candidato[cid] = pac_pos_unicos
        efecto_duplicados_por_candidato[cid] = {
            "positivos_totales": prest_pos,
            "positivos_sin_duplicados_exactos": prest_pos_sin_dup,
            "duplicados_exactos_en_positivos": prest_pos - prest_pos_sin_dup,
            "pacientes_unicos_totales": pac_pos_unicos,
            "pacientes_unicos_sin_duplicados_exactos": pac_pos_unicos_sin_dup,
            "diferencia_pacientes_unicos": pac_pos_unicos - pac_pos_unicos_sin_dup,
        }
        repeticion_por_candidato[cid] = {
            "modelo_id": cid,
            "prestaciones_positivas": prest_pos,
            "pacientes_positivos_unicos": pac_pos_unicos,
            "media_prestaciones_por_paciente": media_rep,
            "mediana_prestaciones_por_paciente": mediana_rep,
            "p90_prestaciones_por_paciente": p90_rep,
            "max_prestaciones_por_paciente": max_rep,
            "pct_pacientes_con_mas_de_1_prestacion": pct_con_rep,
        }
        cobertura_pos_con_paciente_pct[cid] = (
            round((int((bm_sorted & (1 << bit_idx) != 0).sum()) / prest_pos) * 100.0, 2)
            if prest_pos > 0 and len(bm_sorted) > 0
            else 0.0
        )

    # Solapamiento diagnóstico (prestaciones y pacientes únicos)
    solapamiento_filas: list[dict[str, Any]] = []
    for i, cid_a in enumerate(CANDIDATOS_ORDEN_ESTABLE):
        mask_prest_a = (bitmask & (1 << i)) != 0
        mask_pac_a = ((bm_pac & (1 << i)) != 0) if len(bm_pac) > 0 else np.empty(0, dtype=bool)
        for j, cid_b in enumerate(CANDIDATOS_ORDEN_ESTABLE):
            if j <= i:
                continue
            mask_prest_b = (bitmask & (1 << j)) != 0
            comp_prest = int((mask_prest_a & mask_prest_b).sum())
            if len(bm_pac) > 0:
                mask_pac_b = (bm_pac & (1 << j)) != 0
                comp_pac = int((mask_pac_a & mask_pac_b).sum())
            else:
                comp_pac = 0
            solapamiento_filas.append(
                {
                    "modelo_a": cid_a,
                    "modelo_b": cid_b,
                    "prestaciones_simultaneas": comp_prest,
                    "pacientes_unicos_con_ambos": comp_pac,
                }
            )

    return {
        "pacientes_anonimizados_unicos": pac_unicos,
        "pacientes_con_multiples_prestaciones": pac_con_repeticion,
        "media_prestaciones_por_paciente": (
            round(float(np.mean(prest_por_pac)), 3) if len(prest_por_pac) > 0 else 0.0
        ),
        "mediana_prestaciones_por_paciente": (
            float(np.median(prest_por_pac)) if len(prest_por_pac) > 0 else 0.0
        ),
        "duplicados_exactos": duplicados_exactos,
        "duplicados_correlativo": duplicados_correlativo,
        "efecto_duplicados_por_candidato": efecto_duplicados_por_candidato,
        "repeticion_por_candidato": repeticion_por_candidato,
        "pacientes_pos_por_candidato": pacientes_pos_por_candidato,
        "prestaciones_pos_por_candidato": prestaciones_pos_por_candidato,
        "solapamiento": solapamiento_filas,
    }


def _clasificar_viabilidad_susalud(
    cid: str,
    spec: dict[str, Any],
    prest_pos: int,
    pac_pos: int,
    positivos_test: int,
    meses_activos: int,
    cv_mensual: float | None,
    max_dep_pct: float,
    media_rep: float,
    cobertura_edad_ok_pct: float,
    cobertura_sexo_ok_pct: float,
    cobertura_dep_ok_pct: float,
) -> dict[str, Any]:
    """
    Evalúa la viabilidad epidemiológica futura combinando múltiples criterios objetivos.
    Prohibido usar CLINICAMENTE_VALIDADO, DIAGNOSTICO_CONFIRMADO o MODELO_MEDICO_COMPLETO.
    """
    riesgos: list[str] = []
    riesgos.append(
        "Solo predictores demográficos/administrativos disponibles (sin síntomas ni signos vitales clínicos)."
    )
    riesgos.append(
        "Deriva de codificación en diciembre (esquema TEDEF numérico vs descriptivo Sep-Nov en tipo_afiliacion, tipo_cobertura y tipo_profesional)."
    )
    if max_dep_pct >= 65.0:
        riesgos.append(f"Alta concentración geográfica ({max_dep_pct:.1f}% de casos positivos en un departamento).")
    if media_rep >= 2.0:
        riesgos.append(f"Alta repetición de prestaciones por paciente positivo ({media_rep:.2f}x).")
    if meses_activos < 4:
        riesgos.append(f"Presente solo en {meses_activos}/4 periodos mensuales analizados.")
    if cv_mensual is not None and cv_mensual > 0.50:
        riesgos.append(f"Inestabilidad temporal intermensual significativa (CV={cv_mensual:.2f}).")

    if prest_pos == 0 or pac_pos == 0:
        clasificacion = "DATOS_POSITIVOS_INSUFICIENTES"
        riesgos.append("Cero casos positivos detectados en los 4 archivos SUSALUD.")
    elif cobertura_edad_ok_pct < 40.0 or cobertura_sexo_ok_pct < 40.0 or cobertura_dep_ok_pct < 30.0:
        clasificacion = "BLOQUEADO_POR_CALIDAD"
        riesgos.append("Cobertura de variables demográficas/geográficas base inferior al mínimo.")
    elif pac_pos < 100 or positivos_test < 15:
        clasificacion = "DATOS_POSITIVOS_INSUFICIENTES"
        riesgos.append(
            f"Volumen insuficiente para partición robusta ({pac_pos} pacientes positivos únicos; {positivos_test} en test 15%)."
        )
    elif (
        pac_pos >= 500
        and positivos_test >= 75
        and meses_activos >= 3
        and cobertura_edad_ok_pct >= 85.0
        and cobertura_sexo_ok_pct >= 85.0
    ):
        clasificacion = "APTO_EPIDEMIOLOGICO"
    else:
        clasificacion = "EXPERIMENTAL_LIMITADO"

    return {
        "modelo_id": cid,
        "nombre": spec["nombre"],
        "grupo_arquitectura": spec["grupo"],
        "regla_cie10": spec["regla_descripcion"],
        "prestaciones_positivas": prest_pos,
        "pacientes_positivos_unicos": pac_pos,
        "positivos_test_previstos": positivos_test,
        "meses_con_positivos": meses_activos,
        "coeficiente_variacion_mensual": cv_mensual,
        "concentracion_max_departamento_pct": max_dep_pct,
        "media_prestaciones_por_paciente": media_rep,
        "cobertura_predictores_core_pct": {
            "grupo_edad": cobertura_edad_ok_pct,
            "sexo": cobertura_sexo_ok_pct,
            "departamento_afiliado": cobertura_dep_ok_pct,
        },
        "clasificacion": clasificacion,
        "riesgos_y_limitaciones": riesgos,
        "nota_validacion": (
            "Auditoría epidemiológica sobre registros administrativos TEDEF/SUSALUD; "
            "NO constituye validación clínica ni diagnóstico médico completo."
        ),
    }


def construir_cohorte_susalud(
    input_dir: Path = RUTA_FUENTES_SUSALUD_DEFECTO,
    files: list[Path] | None = None,
    output_dir: Path = RUTA_SALIDA_SUSALUD_DEFECTO,
    reports_dir: Path = RUTA_REPORTES_SUSALUD_DEFECTO,
    chunksize: int = 100000,
    seed: int = 42,
    force: bool = False,
    comando_usado: str = "python -m app.models.build_susalud_cohort",
) -> dict[str, Any]:
    """
    Construye, valida y audita la cohorte epidemiológica canónica SUSALUD (sep-dic 2025)
    procesando por chunks sin entrenar modelos ni crear PKLs.
    """
    preval = prevalidar_fuentes_susalud(
        input_dir=input_dir,
        files=files,
        output_dir=output_dir,
        reports_dir=reports_dir,
        force=force,
    )
    if preval["codigo_salida"] != 0:
        return preval

    rutas_especificadas = resolver_rutas_fuentes_susalud(input_dir=input_dir, files=files)
    hay_pyarrow = importlib.util.find_spec("pyarrow") is not None
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    nombre_salida = (
        "cohorte_susalud_2025_sep_dic.parquet"
        if hay_pyarrow
        else "cohorte_susalud_2025_sep_dic.csv.gz"
    )
    ruta_salida = output_dir / nombre_salida
    ruta_manifest_cohorte = output_dir / "cohorte_susalud_2025_sep_dic_manifest.json"

    if (ruta_salida.exists() or ruta_manifest_cohorte.exists()) and not force:
        raise FileExistsError(
            f"La salida '{ruta_salida.name}' ya existe. Use --force para sobrescribir."
        )

    fd_tmp, tmp_out_str = tempfile.mkstemp(
        dir=str(output_dir),
        prefix=f".{ruta_salida.stem}_",
        suffix=".tmp" + (".parquet" if hay_pyarrow else ".csv.gz"),
    )
    os.close(fd_tmp)
    tmp_out = Path(tmp_out_str)

    # Acumuladores streaming globales
    filas_por_archivo: list[dict[str, Any]] = []
    calidad_totales: dict[str, int] = defaultdict(int)
    cie10_unicos_global: set[str] = set()

    pac_u64_chunks: list[np.ndarray] = []
    raw_u64_chunks: list[np.ndarray] = []
    corr_u64_chunks: list[np.ndarray] = []
    bm_chunks: list[np.ndarray] = []

    # Tablas de contingencia por candidato y global
    mensual_global: Counter[str] = Counter()
    mensual_pos: dict[str, Counter[str]] = {c: Counter() for c in CANDIDATOS_ORDEN_ESTABLE}
    archivo_pos: dict[str, Counter[str]] = {c: Counter() for c in CANDIDATOS_ORDEN_ESTABLE}
    edad_sexo_global: Counter[tuple[str, str]] = Counter()
    edad_sexo_pos: dict[str, Counter[tuple[str, str]]] = {
        c: Counter() for c in CANDIDATOS_ORDEN_ESTABLE
    }
    dep_global: Counter[tuple[str, str]] = Counter()
    dep_pos: dict[str, Counter[tuple[str, str]]] = {c: Counter() for c in CANDIDATOS_ORDEN_ESTABLE}

    predictores_conteo: dict[str, Counter[str]] = {p: Counter() for p in PREDICTORES_PERMITIDOS_SUSALUD}
    predictores_por_periodo: dict[str, dict[str, Counter[str]]] = {
        p: defaultdict(Counter) for p in ("tipo_afiliacion", "tipo_cobertura", "tipo_profesional")
    }

    parquet_writer = None
    gz_raw_fh = None
    gz_file = None
    encabezado_escrito = False

    try:
        if hay_pyarrow:
            import pyarrow as pa  # type: ignore
            import pyarrow.parquet as pq  # type: ignore
        else:
            gz_raw_fh = open(tmp_out, "wb")
            gz_file = gzip.GzipFile(
                filename="cohorte_susalud_2025_sep_dic.csv",
                mode="wb",
                compresslevel=1,
                fileobj=gz_raw_fh,
                mtime=0,
            )

        for item in rutas_especificadas:
            ruta: Path = item["ruta"]
            info = detectar_formato_y_esquema_susalud(ruta)
            sha_fuente = calcular_sha256_archivo(ruta)
            filas_archivo = 0
            offset_archivo = 0
            dx_aus_arch = 0
            pac_aus_arch = 0
            fp_inv_arch = 0
            fn_inv_arch = 0
            edad_des_arch = 0
            periodo_resp_arch = 0

            reader = pd.read_csv(
                ruta,
                encoding=info["codificacion"],
                sep=info["separador"],
                chunksize=chunksize,
                dtype=str,
                keep_default_na=False,
                low_memory=False,
            )

            for chunk_raw in reader:
                df_canon, met = normalizar_chunk_susalud(
                    chunk_raw=chunk_raw,
                    info_esquema=info,
                    fuente_nombre=item["nombre"],
                    periodo_respaldo_archivo=item["periodo_respaldo"],
                    offset_fila=offset_archivo,
                )
                n_c = met["filas"]
                filas_archivo += n_c
                offset_archivo += n_c

                calidad_totales["filas_totales"] += n_c
                calidad_totales["diagnostico_ausente"] += met["diagnostico_ausente"]
                calidad_totales["paciente_hash_ausente"] += met["paciente_hash_ausente"]
                calidad_totales["fechas_prestacion_invalidas"] += met["fechas_prestacion_invalidas"]
                calidad_totales["fechas_nacimiento_invalidas"] += met["fechas_nacimiento_invalidas"]
                calidad_totales["edades_fuera_rango"] += met["edades_fuera_rango"]
                calidad_totales["edades_desconocidas"] += met["edades_desconocidas"]
                calidad_totales["sexo_desconocido"] += met["sexo_desconocido"]
                calidad_totales["ubigeo_afiliado_invalido"] += met["ubigeo_afiliado_invalido"]
                calidad_totales["ubigeo_ipress_invalido"] += met["ubigeo_ipress_invalido"]
                calidad_totales["periodo_respaldo_archivo"] += met["periodo_respaldo_archivo"]

                dx_aus_arch += met["diagnostico_ausente"]
                pac_aus_arch += met["paciente_hash_ausente"]
                fp_inv_arch += met["fechas_prestacion_invalidas"]
                fn_inv_arch += met["fechas_nacimiento_invalidas"]
                edad_des_arch += met["edades_desconocidas"]
                periodo_resp_arch += met["periodo_respaldo_archivo"]

                cie10_unicos_global.update(met["cie10_unicos_chunk"])
                pac_u64_chunks.append(met["pac_u64"])
                raw_u64_chunks.append(met["raw_row_u64"])
                corr_u64_chunks.append(met["corr_u64"])
                bm_chunks.append(met["bitmask"])

                # Acumular conteos globales por chunk de forma vectorizada
                for k_m, v_m in df_canon["periodo"].value_counts().items():
                    mensual_global[str(k_m)] += int(v_m)
                for (ge, sx), v_es in df_canon.groupby(["grupo_edad", "sexo"], sort=False).size().items():
                    edad_sexo_global[(str(ge), str(sx))] += int(v_es)
                for (da, di), v_dp in df_canon.groupby(["departamento_afiliado", "departamento_ipress"], sort=False).size().items():
                    dep_global[(str(da), str(di))] += int(v_dp)

                for pred in PREDICTORES_PERMITIDOS_SUSALUD:
                    for k_p, v_p in df_canon[pred].value_counts().items():
                        predictores_conteo[pred][str(k_p)] += int(v_p)

                for pred_esquema in ("tipo_afiliacion", "tipo_cobertura", "tipo_profesional"):
                    grp_pe = df_canon.groupby(["periodo", pred_esquema], sort=False).size()
                    for (per_val, cat_val), cnt_pe in grp_pe.items():
                        predictores_por_periodo[pred_esquema][str(per_val)][str(cat_val)] += int(cnt_pe)

                # Acumular breakdowns solo sobre filas positivas por candidato
                for cid in CANDIDATOS_ORDEN_ESTABLE:
                    col_dx = ARQUITECTURA_CANDIDATOS_SUSALUD[cid]["columna_objetivo"]
                    mask_c = df_canon[col_dx] == 1
                    if not bool(mask_c.any()):
                        continue
                    archivo_pos[cid][item["periodo_respaldo"]] += int(mask_c.sum())
                    sub_pos = df_canon.loc[mask_c, ["periodo", "grupo_edad", "sexo", "departamento_afiliado", "departamento_ipress"]]
                    for k_m, v_m in sub_pos["periodo"].value_counts().items():
                        mensual_pos[cid][str(k_m)] += int(v_m)
                    for (ge, sx), v_es in sub_pos.groupby(["grupo_edad", "sexo"], sort=False).size().items():
                        edad_sexo_pos[cid][(str(ge), str(sx))] += int(v_es)
                    for (da, di), v_dp in sub_pos.groupby(["departamento_afiliado", "departamento_ipress"], sort=False).size().items():
                        dep_pos[cid][(str(da), str(di))] += int(v_dp)

                # Guardar salida incremental manteniendo orden reproducible
                if hay_pyarrow:
                    table = pa.Table.from_pandas(df_canon, preserve_index=False)
                    if parquet_writer is None:
                        parquet_writer = pq.ParquetWriter(str(tmp_out), table.schema, compression="snappy")
                    parquet_writer.write_table(table)
                else:
                    assert gz_file is not None
                    csv_bytes = df_canon.to_csv(
                        index=False,
                        header=(not encabezado_escrito),
                        lineterminator="\n",
                    ).encode("utf-8")
                    gz_file.write(csv_bytes)
                    encabezado_escrito = True

            filas_por_archivo.append(
                {
                    "archivo": item["nombre"],
                    "periodo_archivo": item["periodo_respaldo"],
                    "ruta_relativa": info["ruta_relativa"],
                    "sha256": sha_fuente,
                    "tamano_bytes": info["tamano_bytes"],
                    "esquema": info["esquema"],
                    "codificacion": info["codificacion"],
                    "separador": info["separador"],
                    "cantidad_columnas": info["cantidad_columnas"],
                    "tiene_periodo_publicacion": info["tiene_periodo_publicacion"],
                    "filas_leidas": filas_archivo,
                    "diagnostico_ausente": dx_aus_arch,
                    "paciente_hash_ausente": pac_aus_arch,
                    "fechas_prestacion_invalidas": fp_inv_arch,
                    "fechas_nacimiento_invalidas": fn_inv_arch,
                    "edades_desconocidas": edad_des_arch,
                    "periodo_respaldo_archivo": periodo_resp_arch,
                }
            )

        if parquet_writer is not None:
            parquet_writer.close()
            parquet_writer = None
        if gz_file is not None:
            gz_file.close()
            gz_file = None
        if gz_raw_fh is not None:
            gz_raw_fh.close()
            gz_raw_fh = None

        os.replace(tmp_out, ruta_salida)
    except Exception:
        if parquet_writer is not None:
            parquet_writer.close()
        if gz_file is not None:
            gz_file.close()
        if gz_raw_fh is not None:
            gz_raw_fh.close()
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
        raise

    sha_cohorte = calcular_sha256_archivo(ruta_salida)

    # Consolidar vectores 64-bit ligeros para métricas exactas globales
    pac_all_u64 = np.concatenate(pac_u64_chunks) if pac_u64_chunks else np.empty(0, dtype=np.uint64)
    raw_all_u64 = np.concatenate(raw_u64_chunks) if raw_u64_chunks else np.empty(0, dtype=np.uint64)
    corr_all_u64 = np.concatenate(corr_u64_chunks) if corr_u64_chunks else np.empty(0, dtype=np.uint64)
    bm_all = np.concatenate(bm_chunks) if bm_chunks else np.empty(0, dtype=np.uint16)

    analisis_global = _analizar_duplicados_y_pacientes(
        pac_u64=pac_all_u64,
        raw_row_u64=raw_all_u64,
        corr_u64=corr_all_u64,
        bitmask=bm_all,
    )
    particion_prop = _proponer_particion_paciente_70_15_15(
        pac_u64=pac_all_u64,
        bitmask=bm_all,
        semilla=seed,
    )

    total_filas = int(calidad_totales["filas_totales"])
    total_pacientes = int(analisis_global["pacientes_anonimizados_unicos"])

    # Evaluar calidad de predictores permitidos
    cobertura_edad_ok = round(
        ((total_filas - predictores_conteo["grupo_edad"].get("DESCONOCIDO", 0)) / total_filas) * 100.0, 2
    ) if total_filas else 0.0
    cobertura_sexo_ok = round(
        ((total_filas - predictores_conteo["sexo"].get("DESCONOCIDO", 0)) / total_filas) * 100.0, 2
    ) if total_filas else 0.0
    cobertura_dep_afil_ok = round(
        ((total_filas - predictores_conteo["departamento_afiliado"].get("DESCONOCIDO", 0)) / total_filas) * 100.0, 2
    ) if total_filas else 0.0

    variables_permitidas_detalle: list[dict[str, Any]] = []
    for pred in PREDICTORES_PERMITIDOS_SUSALUD:
        cnt = predictores_conteo[pred]
        desconocidos = int(cnt.get("DESCONOCIDO", 0))
        pct_desc = round((desconocidos / total_filas) * 100.0, 2) if total_filas else 0.0
        cobertura = round(100.0 - pct_desc, 2)
        cats_no_desc = {k: v for k, v in cnt.items() if k != "DESCONOCIDO"}
        raras = [k for k, v in cats_no_desc.items() if total_filas > 0 and (v / total_filas) < 0.01]
        riesgo_institucional = pred in {
            "departamento_ipress",
            "tipo_afiliacion",
            "tipo_cobertura",
            "subtipo_cobertura",
            "tipo_profesional",
        }
        nota_deriva = None
        if pred in {"tipo_afiliacion", "tipo_cobertura", "tipo_profesional"}:
            nota_deriva = (
                "En sep-nov usa etiquetas de texto descriptivo y en dic (esquema TEDEF) usa códigos numéricos; "
                "requiere tabla oficial de homologación SUSALUD antes de entrenar."
            )
        variables_permitidas_detalle.append(
            {
                "variable": pred,
                "cardinalidad": int(len(cnt)),
                "categorias_raras_menor_1pct": len(raras),
                "pct_desconocido": pct_desc,
                "cobertura_pct": cobertura,
                "riesgo_identificacion_indirecta": "bajo" if len(cnt) <= 30 else "moderado",
                "riesgo_sesgo_institucional": riesgo_institucional,
                "estabilidad_mensual_nota": nota_deriva or "Codificación homogénea sep-dic.",
                "top_categorias_agregadas": {
                    k: v for k, v in cnt.most_common(10)
                },
            }
        )

    # Construir conteos, viabilidad y CSVs de desglose
    conteos_modelos_rows: list[dict[str, Any]] = []
    pacientes_por_modelo_rows: list[dict[str, Any]] = []
    dist_mensual_rows: list[dict[str, Any]] = []
    dist_edad_sexo_rows: list[dict[str, Any]] = []
    dist_geo_rows: list[dict[str, Any]] = []
    repeticion_rows: list[dict[str, Any]] = []
    viabilidad_lista: list[dict[str, Any]] = []

    periodos_ordenados = sorted(mensual_global.keys())

    # Desglose mensual global primero
    for per in periodos_ordenados:
        dist_mensual_rows.append(
            {
                "modelo_id": "TOTAL_COHORTE",
                "periodo": per,
                "prestaciones": suprimir_celda_pequena(mensual_global[per]),
            }
        )

    for cid in CANDIDATOS_ORDEN_ESTABLE:
        spec = ARQUITECTURA_CANDIDATOS_SUSALUD[cid]
        prest_pos = int(analisis_global["prestaciones_pos_por_candidato"][cid])
        pac_pos = int(analisis_global["pacientes_pos_por_candidato"][cid])
        prev_prest = round((prest_pos / total_filas) * 100.0, 4) if total_filas else 0.0
        prev_pac = round((pac_pos / total_pacientes) * 100.0, 4) if total_pacientes else 0.0
        rep_info = analisis_global["repeticion_por_candidato"][cid]
        dup_info = analisis_global["efecto_duplicados_por_candidato"][cid]
        part_cand = particion_prop["por_candidato"].get(cid, {})
        pos_test = int(part_cand.get("pacientes_positivos_test", 0))

        # Estabilidad mensual sobre los 4 lotes mensuales reales (2025-09..2025-12)
        vals_lote = [
            int(archivo_pos[cid].get(sp["periodo_respaldo"], 0))
            for sp in ARCHIVOS_SUSALUD_ESPERADOS
        ]
        if sum(vals_lote) > 0:
            meses_activos = sum(1 for v in vals_lote if v > 0)
            vals_activos = [v for v in vals_lote if v > 0]
        else:
            vals_mens = [int(mensual_pos[cid].get(per, 0)) for per in periodos_ordenados]
            meses_activos = sum(1 for v in vals_mens if v > 0)
            vals_activos = [v for v in vals_mens if v > 0]
        if len(vals_activos) >= 2 and np.mean(vals_activos) > 0:
            cv_mens = round(float(np.std(vals_activos) / np.mean(vals_activos)), 3)
        else:
            cv_mens = None

        # Concentración geográfica por departamento de afiliado
        dep_afil_pos_c: Counter[str] = Counter()
        for (da, _di), cnt_d in dep_pos[cid].items():
            dep_afil_pos_c[da] += cnt_d
        max_dep_pct = (
            round((max(dep_afil_pos_c.values()) / prest_pos) * 100.0, 2)
            if prest_pos > 0 and dep_afil_pos_c
            else 0.0
        )

        viab = _clasificar_viabilidad_susalud(
            cid=cid,
            spec=spec,
            prest_pos=prest_pos,
            pac_pos=pac_pos,
            positivos_test=pos_test,
            meses_activos=meses_activos,
            cv_mensual=cv_mens,
            max_dep_pct=max_dep_pct,
            media_rep=float(rep_info["media_prestaciones_por_paciente"]),
            cobertura_edad_ok_pct=cobertura_edad_ok,
            cobertura_sexo_ok_pct=cobertura_sexo_ok,
            cobertura_dep_ok_pct=cobertura_dep_afil_ok,
        )
        viabilidad_lista.append(viab)

        conteos_modelos_rows.append(
            {
                "modelo_id": cid,
                "nombre": spec["nombre"],
                "grupo_arquitectura": spec["grupo"],
                "regla_cie10": spec["regla_descripcion"],
                "prestaciones_positivas": prest_pos,
                "pacientes_positivos_unicos": pac_pos,
                "prevalencia_prestacion_pct": prev_prest,
                "prevalencia_paciente_pct": prev_pac,
                "media_prestaciones_por_paciente": rep_info["media_prestaciones_por_paciente"],
                "mediana_prestaciones_por_paciente": rep_info["mediana_prestaciones_por_paciente"],
                "duplicados_exactos_en_positivos": dup_info["duplicados_exactos_en_positivos"],
                "clasificacion_viabilidad": viab["clasificacion"],
            }
        )
        pacientes_por_modelo_rows.append(
            {
                "modelo_id": cid,
                "nombre": spec["nombre"],
                "grupo_arquitectura": spec["grupo"],
                "pacientes_positivos_unicos": pac_pos,
                "pacientes_negativos_unicos": max(0, total_pacientes - pac_pos),
                "pacientes_pos_train": part_cand.get("pacientes_positivos_train", 0),
                "pacientes_pos_val": part_cand.get("pacientes_positivos_val", 0),
                "pacientes_pos_test": pos_test,
                "clasificacion_viabilidad": viab["clasificacion"],
            }
        )
        repeticion_rows.append(rep_info)

        for per in periodos_ordenados:
            dist_mensual_rows.append(
                {
                    "modelo_id": cid,
                    "periodo": per,
                    "prestaciones": suprimir_celda_pequena(int(mensual_pos[cid].get(per, 0))),
                }
            )
        for (ge, sx), cnt_es in sorted(edad_sexo_pos[cid].items()):
            dist_edad_sexo_rows.append(
                {
                    "modelo_id": cid,
                    "grupo_edad": ge,
                    "sexo": sx,
                    "prestaciones_positivas": suprimir_celda_pequena(cnt_es),
                }
            )
        for dep_nom, cnt_d in sorted(dep_afil_pos_c.items()):
            dist_geo_rows.append(
                {
                    "modelo_id": cid,
                    "departamento_afiliado": dep_nom,
                    "prestaciones_positivas": suprimir_celda_pequena(cnt_d),
                }
            )

    # Desglose geográfico y edad/sexo del total de la cohorte también (con supresión <5)
    for (ge, sx), cnt_es in sorted(edad_sexo_global.items()):
        dist_edad_sexo_rows.append(
            {
                "modelo_id": "TOTAL_COHORTE",
                "grupo_edad": ge,
                "sexo": sx,
                "prestaciones_positivas": suprimir_celda_pequena(cnt_es),
            }
        )
    dep_afil_tot: Counter[str] = Counter()
    for (da, _di), cnt_d in dep_global.items():
        dep_afil_tot[da] += cnt_d
    for dep_nom, cnt_d in sorted(dep_afil_tot.items()):
        dist_geo_rows.append(
            {
                "modelo_id": "TOTAL_COHORTE",
                "departamento_afiliado": dep_nom,
                "prestaciones_positivas": suprimir_celda_pequena(cnt_d),
            }
        )

    solapamiento_publico = [
        {
            "modelo_a": s["modelo_a"],
            "modelo_b": s["modelo_b"],
            "prestaciones_simultaneas": suprimir_celda_pequena(s["prestaciones_simultaneas"]),
            "pacientes_unicos_con_ambos": suprimir_celda_pequena(s["pacientes_unicos_con_ambos"]),
        }
        for s in analisis_global["solapamiento"]
    ]

    fecha_utc = datetime.now(timezone.utc).isoformat()
    comando_sanitizado = _sanitizar_texto_sin_rutas_absolutas(comando_usado)
    ruta_salida_rel = _ruta_relativa_segura(ruta_salida)

    # Guardar los 16 reportes en reports/susalud/
    resumen_cohorte = {
        "fecha_generacion_utc": fecha_utc,
        "version_constructor": VERSION_CONSTRUCTOR_SUSALUD,
        "origen_datos": "SUSALUD Perú TEDEF (sep-dic 2025)",
        "formato_cohorte": "parquet" if hay_pyarrow else "csv.gz",
        "dependencia_parquet_nota": preval["dependencia_parquet_nota"],
        "ruta_cohorte_relativa": ruta_salida_rel,
        "sha256_cohorte": sha_cohorte,
        "filas_totales_prestaciones": total_filas,
        "pacientes_anonimizados_unicos": total_pacientes,
        "codigos_cie10_normalizados_unicos": len(cie10_unicos_global),
        "pacientes_con_multiples_prestaciones": analisis_global["pacientes_con_multiples_prestaciones"],
        "media_prestaciones_por_paciente": analisis_global["media_prestaciones_por_paciente"],
        "mediana_prestaciones_por_paciente": analisis_global["mediana_prestaciones_por_paciente"],
        "cobertura_predictores_core_pct": {
            "grupo_edad": cobertura_edad_ok,
            "sexo": cobertura_sexo_ok,
            "departamento_afiliado": cobertura_dep_afil_ok,
        },
        "modelos_clinicos_actuales_intactos": 4,
        "modelos_nuevos_entrenados": 0,
        "pkl_creados": 0,
        "entrenamiento_ejecutado": False,
        "archivos_fuente": filas_por_archivo,
    }
    _escritura_atomica_json(reports_dir / "resumen_cohorte.json", resumen_cohorte)

    calidad_datos = {
        "fecha_generacion_utc": fecha_utc,
        "filas_totales": total_filas,
        "pacientes_anonimizados_unicos": total_pacientes,
        "codigos_cie10_unicos": len(cie10_unicos_global),
        "diagnostico_ausente": int(calidad_totales["diagnostico_ausente"]),
        "paciente_hash_ausente": int(calidad_totales["paciente_hash_ausente"]),
        "fechas_prestacion_invalidas": int(calidad_totales["fechas_prestacion_invalidas"]),
        "fechas_nacimiento_invalidas": int(calidad_totales["fechas_nacimiento_invalidas"]),
        "edades_fuera_rango_0_120": int(calidad_totales["edades_fuera_rango"]),
        "edades_desconocidas": int(calidad_totales["edades_desconocidas"]),
        "sexo_desconocido": int(calidad_totales["sexo_desconocido"]),
        "ubigeo_afiliado_invalido": int(calidad_totales["ubigeo_afiliado_invalido"]),
        "ubigeo_ipress_invalido": int(calidad_totales["ubigeo_ipress_invalido"]),
        "periodo_derivado_de_archivo_respaldo": int(calidad_totales["periodo_respaldo_archivo"]),
        "duplicados_exactos": int(analisis_global["duplicados_exactos"]),
        "duplicados_correlativo": int(analisis_global["duplicados_correlativo"]),
        "politica_duplicados": (
            "No se eliminan filas silenciosamente en la cohorte canónica; "
            "se documenta el conteo de duplicados exactos y de comprobante/correlativo y su efecto por candidato."
        ),
        "efecto_duplicados_por_candidato": analisis_global["efecto_duplicados_por_candidato"],
        "diferencias_esquema_codificacion_y_separador": [
            {
                "archivo": f["archivo"],
                "esquema": f["esquema"],
                "codificacion": f["codificacion"],
                "separador": f["separador"],
                "cantidad_columnas": f["cantidad_columnas"],
                "tiene_periodo_publicacion": f["tiene_periodo_publicacion"],
                "filas_leidas": f["filas_leidas"],
            }
            for f in filas_por_archivo
        ],
    }
    _escritura_atomica_json(reports_dir / "calidad_datos.json", calidad_datos)

    pd.DataFrame(conteos_modelos_rows).to_csv(reports_dir / "conteos_modelos.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pacientes_por_modelo_rows).to_csv(reports_dir / "pacientes_por_modelo.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dist_mensual_rows).to_csv(reports_dir / "distribucion_mensual.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dist_edad_sexo_rows).to_csv(reports_dir / "distribucion_edad_sexo.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dist_geo_rows).to_csv(reports_dir / "distribucion_geografica.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(repeticion_rows).to_csv(reports_dir / "repeticion_prestaciones.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(solapamiento_publico).to_csv(reports_dir / "solapamiento_diagnosticos.csv", index=False, encoding="utf-8-sig")

    viabilidad_report = {
        "fecha_generacion_utc": fecha_utc,
        "arquitectura": {
            "clinicos_actuales_intactos": ["neumonia", "insuficiencia_respiratoria", "epoc", "asma"],
            "epidemiologicos_previstos_5": [
                "bronquitis_aguda",
                "laringitis_aguda",
                "covid_19",
                "fibrosis_pulmonar",
                "cancer_pulmon",
            ],
            "experimentales_7": [
                "influenza",
                "bronquiectasias",
                "tuberculosis_pulmonar",
                "derrame_pleural",
                "embolia_pulmonar",
                "sdra",
                "paro_respiratorio",
            ],
        },
        "modelos": viabilidad_lista,
        "advertencia_metodologica": (
            "Ningún candidato está aprobado ni entrenado. Clasificación preliminar exclusivamente epidemiológica/administrativa."
        ),
    }
    _escritura_atomica_json(reports_dir / "viabilidad_modelos.json", viabilidad_report)
    _escritura_atomica_json(reports_dir / "particion_propuesta.json", particion_prop)
    _escritura_atomica_json(
        reports_dir / "variables_permitidas.json",
        {
            "fecha_generacion_utc": fecha_utc,
            "predictores_permitidos": list(PREDICTORES_PERMITIDOS_SUSALUD),
            "reglas_supresion_privacidad": "Celdas demográficas/geográficas con 1..4 casos suprimidas como <5 en CSVs agregados.",
            "analisis": variables_permitidas_detalle,
        },
    )
    _escritura_atomica_json(
        reports_dir / "variables_prohibidas.json",
        {
            "fecha_generacion_utc": fecha_utc,
            "variables_prohibidas": VARIABLES_PROHIBIDAS_SUSALUD,
        },
    )

    manifest_susalud = {
        "version_constructor": VERSION_CONSTRUCTOR_SUSALUD,
        "fecha_generacion_utc": fecha_utc,
        "semilla": seed,
        "parametros": {
            "chunksize": chunksize,
            "seed": seed,
            "force": force,
            "formato_salida": "parquet" if hay_pyarrow else "csv.gz",
        },
        "fuentes": [
            {
                "archivo": f["archivo"],
                "ruta_relativa": f["ruta_relativa"],
                "sha256": f["sha256"],
                "esquema": f["esquema"],
                "codificacion": f["codificacion"],
                "separador": f["separador"],
                "filas_leidas": f["filas_leidas"],
            }
            for f in filas_por_archivo
        ],
        "filas_leidas_totales": total_filas,
        "filas_validas_con_edad_y_diagnostico": int(
            total_filas - max(calidad_totales["diagnostico_ausente"], 0)
        ),
        "filas_con_errores_parciales": {
            "diagnostico_ausente": int(calidad_totales["diagnostico_ausente"]),
            "paciente_hash_ausente": int(calidad_totales["paciente_hash_ausente"]),
            "fechas_prestacion_invalidas": int(calidad_totales["fechas_prestacion_invalidas"]),
            "fechas_nacimiento_invalidas": int(calidad_totales["fechas_nacimiento_invalidas"]),
            "edades_desconocidas": int(calidad_totales["edades_desconocidas"]),
        },
        "filas_excluidas_eliminadas": 0,
        "reglas_cie10": {
            cid: {
                "columna_objetivo": spec["columna_objetivo"],
                "regla": spec["regla_descripcion"],
                "tipo_regla": spec["tipo_regla"],
                "patrones": list(spec["patrones"]),
            }
            for cid, spec in ARQUITECTURA_CANDIDATOS_SUSALUD.items()
        },
        "columnas_canonicas": list(COLUMNAS_COHORTE_CANONICA),
        "variables_permitidas": list(PREDICTORES_PERMITIDOS_SUSALUD),
        "variables_prohibidas": [v["variable"] for v in VARIABLES_PROHIBIDAS_SUSALUD],
        "sha256_cohorte": sha_cohorte,
        "ruta_cohorte_relativa": ruta_salida_rel,
        "conteo_pacientes": total_pacientes,
        "conteo_prestaciones": total_filas,
        "entrenamiento_ejecutado": False,
        "pkl_creados": 0,
        "comando_ejecutado": comando_sanitizado,
        "sin_rutas_absolutas": True,
        "sin_identificadores_individuales": True,
    }
    _escritura_atomica_json(ruta_manifest_cohorte, manifest_susalud)
    _escritura_atomica_json(reports_dir / "manifest.json", manifest_susalud)

    md_lineas = [
        "# Informe de Auditoría Epidemiológica SUSALUD 2025 (Sep–Dic)",
        "",
        f"- **Fecha UTC:** {fecha_utc}",
        f"- **Prestaciones totales:** {total_filas:,} | **Pacientes anonimizados únicos:** {total_pacientes:,}",
        f"- **Archivo canónico generado:** `{ruta_salida_rel}` (SHA-256: `{sha_cohorte}`)",
        "- **Entrenamiento ejecutado:** No (`0` PKL nuevos; 4 modelos clínicos v1 intactos).",
        "",
        "## Conteos por candidato",
        "| Modelo | Grupo | Regla CIE-10 | Prestaciones (+) | Pacientes únicos (+) | Prev. paciente | Viabilidad |",
        "|---|---|---|---:|---:|---:|---|",
        *[
            f"| `{r['modelo_id']}` | {r['grupo_arquitectura']} | {r['regla_cie10']} | {r['prestaciones_positivas']:,} | {r['pacientes_positivos_unicos']:,} | {r['prevalencia_paciente_pct']:.4f}% | `{r['clasificacion_viabilidad']}` |"
            for r in conteos_modelos_rows
        ],
        "",
        "## Hallazgos de esquema, calidad y privacidad",
        f"- **Duplicados exactos detectados:** {analisis_global['duplicados_exactos']:,} (documentados sin eliminación silenciosa).",
        f"- **Duplicados por clave de comprobante/correlativo:** {analisis_global['duplicados_correlativo']:,}.",
        "- **Deriva de esquema diciembre (TEDEF):** 39 columnas, `;`, UTF-8-BOM, sin `PERIODO_PUBLICACION` (derivado desde `VFECPRES_ATE`/respaldo de archivo), y códigos numéricos en `tipo_afiliacion`, `tipo_cobertura` y `tipo_profesional`.",
        "- **Privacidad:** `paciente_hash`, códigos IPRESS/IAFAS y correlativos omitidos de reportes; celdas demográficas/geográficas `<5` suprimidas como `<5`.",
    ]
    _escritura_atomica_texto(reports_dir / "informe_auditoria.md", "\n".join(md_lineas) + "\n")

    return {
        "estado_general": "COHORTE_CONSTRUIDA_Y_AUDITADA",
        "codigo_salida": 0,
        "cohorte_creada": True,
        "ruta_cohorte_relativa": ruta_salida_rel,
        "ruta_manifest_cohorte_relativa": _ruta_relativa_segura(ruta_manifest_cohorte),
        "sha256_cohorte": sha_cohorte,
        "resumen": resumen_cohorte,
        "calidad": calidad_datos,
        "conteos_modelos": conteos_modelos_rows,
        "viabilidad": viabilidad_report,
        "particion_propuesta": particion_prop,
    }
