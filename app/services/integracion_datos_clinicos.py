import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pgmpy
import sklearn
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from app.services.arquitectura_modelos_bayesianos import (
    RUTA_CATALOGO_PREDETERMINADO,
    RUTA_DATASET_PREDETERMINADA,
    RUTA_MODELOS_PREDETERMINADA,
    RUTA_RAIZ_BACKEND,
    DetectorFugaInformacion,
    NormalizadorDiagnosticos,
    SelectorEvidencias,
    _convertir_a_nativo,
    _ruta_relativa_segura,
    auditar_calidad_variables,
    calcular_puntuacion_viabilidad,
    calcular_sha256_archivo,
    cargar_dataset_auditoria,
    clasificar_columnas_dataset,
    detectar_columna_consulta,
    detectar_columna_paciente,
)


RUTA_DATASET_V2_PREDETERMINADA = (
    RUTA_RAIZ_BACKEND / "app" / "datasets" / "procesados" / "prosys_dataset_cie10_v2.csv"
)
RUTA_MANIFIESTO_V2_PREDETERMINADO = (
    RUTA_RAIZ_BACKEND
    / "app"
    / "datasets"
    / "procesados"
    / "prosys_dataset_cie10_v2_manifest.json"
)
RUTA_REPORTES_FASE2_PREDETERMINADA = RUTA_RAIZ_BACKEND / "reports" / "fase2"

VERSION_DATASET_V2 = "2.0.0"

ARCHIVOS_CLINICOS_BUSCADOS = {
    "diagnoses_icd.csv",
    "diagnoses_icd.csv.gz",
    "d_icd_diagnoses.csv",
    "d_icd_diagnoses.csv.gz",
    "patients.csv",
    "patients.csv.gz",
    "admissions.csv",
    "admissions.csv.gz",
    "edstays.csv",
    "edstays.csv.gz",
    "triage.csv",
    "triage.csv.gz",
    "vitalsign.csv",
    "vitalsign.csv.gz",
    "chartevents.csv",
    "chartevents.csv.gz",
    "icustays.csv",
    "icustays.csv.gz",
    "services.csv",
    "services.csv.gz",
    "procedures_icd.csv",
    "procedures_icd.csv.gz",
    "discharge.csv",
    "discharge.csv.gz",
    "diagnosis.csv",
    "diagnosis.csv.gz",
    "diagnoses.csv",
    "diagnoses.csv.gz",
}

DIRECTORIOS_EXCLUIDOS_BUSQUEDA = {
    "venv",
    ".git",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    "dist",
    "build",
}

COLUMNAS_PII_PROHIBIDAS = {
    "nombre",
    "nombres",
    "apellido",
    "apellidos",
    "name",
    "full_name",
    "patient_name",
    "direccion",
    "address",
    "domicilio",
    "telefono",
    "phone",
    "celular",
    "mobile",
    "email",
    "correo",
    "dni",
    "num_dni",
    "documento",
    "ssn",
    "mrn",
    "historia_clinica_texto",
}

COLUMNAS_METADATOS_EPISODIO_V2 = {
    "cobertura_diagnostica",
    "version_dataset",
    "origen_etiqueta",
    "calidad_emparejamiento",
    "version_icd",
    "cantidad_diagnosticos_episodio",
    "codigos_cie10_episodio",
    "descripciones_cie10_episodio",
}

PATRON_CIE10 = re.compile(r"^[A-Z][0-9][0-9A-Z](?:\.?[0-9A-Z]{1,4})?$")

ALIAS_COLUMNAS_CANONICAS = {
    "subject_id": "subject_id",
    "id_paciente": "subject_id",
    "patient_id": "subject_id",
    "paciente_id": "subject_id",
    "hadm_id": "hadm_id",
    "id_admision": "hadm_id",
    "admision_id": "hadm_id",
    "episodio_id": "hadm_id",
    "stay_id": "stay_id",
    "id_visita": "stay_id",
    "visita_id": "stay_id",
    "icd_code": "icd_code",
    "codigo_cie10": "icd_code",
    "cie10": "icd_code",
    "codigo": "icd_code",
    "icd_version": "icd_version",
    "version_icd": "icd_version",
    "version_codigo": "icd_version",
    "seq_num": "seq_num",
    "secuencia": "seq_num",
    "long_title": "long_title",
    "descripcion_diagnostica": "long_title",
    "descripcion": "long_title",
    "icd_title": "long_title",
    "admittime": "admittime",
    "dischtime": "dischtime",
    "charttime": "charttime",
    "fecha_diagnostico": "diagnosis_time",
    "diagnosis_time": "diagnosis_time",
}

ESPECIFICACION_FUENTES_COMPATIBLES = {
    "diagnoses": {
        "obligatorio": True,
        "ruta_esperada": "data/mimic/hosp/diagnoses_icd.csv.gz",
        "columnas_requeridas": ["subject_id", "hadm_id (o stay_id)", "icd_code", "icd_version"],
        "descripcion": "Diagnósticos hospitalarios o de urgencias codificados (MIMIC-IV diagnoses_icd o exportación autorizada).",
    },
    "dictionary": {
        "obligatorio": False,
        "ruta_esperada": "data/mimic/hosp/d_icd_diagnoses.csv.gz",
        "columnas_requeridas": ["icd_code", "icd_version", "long_title"],
        "descripcion": "Diccionario oficial de códigos ICD-9 / ICD-10.",
    },
    "patients": {
        "obligatorio": False,
        "ruta_esperada": "data/mimic/hosp/patients.csv.gz",
        "columnas_requeridas": ["subject_id", "gender", "anchor_age"],
        "descripcion": "Metadatos demográficos seudonimizados de pacientes.",
    },
    "admissions": {
        "obligatorio": False,
        "ruta_esperada": "data/mimic/hosp/admissions.csv.gz",
        "columnas_requeridas": ["subject_id", "hadm_id", "admittime", "dischtime"],
        "descripcion": "Admisiones hospitalarias vinculadas por subject_id y hadm_id.",
    },
    "edstays": {
        "obligatorio": False,
        "ruta_esperada": "data/mimic/ed/edstays.csv.gz",
        "columnas_requeridas": ["subject_id", "stay_id", "hadm_id"],
        "descripcion": "Estancias en urgencias (MIMIC-IV-ED) para resolver hadm_id desde stay_id.",
    },
}


def _escritura_atomica_texto(ruta_destino: Path, contenido: str) -> None:
    """Escribe un archivo de texto mediante archivo temporal y reemplazo atómico."""
    ruta_destino.parent.mkdir(parents=True, exist_ok=True)
    fd, ruta_tmp_str = tempfile.mkstemp(
        dir=str(ruta_destino.parent),
        prefix=f".{ruta_destino.stem}_",
        suffix=".tmp",
    )
    ruta_tmp = Path(ruta_tmp_str)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as archivo:
            archivo.write(contenido)
        os.replace(ruta_tmp, ruta_destino)
    except Exception:
        if ruta_tmp.exists():
            ruta_tmp.unlink(missing_ok=True)
        raise


def _escritura_atomica_json(ruta_destino: Path, payload: dict[str, Any]) -> None:
    contenido = json.dumps(_convertir_a_nativo(payload), indent=2, ensure_ascii=False)
    _escritura_atomica_texto(ruta_destino, contenido)


def _hash_dict_canonico(datos: dict[str, Any]) -> str:
    canonico = json.dumps(_convertir_a_nativo(datos), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonico.encode("utf-8")).hexdigest()


def _detectar_delimitador_y_encoding(ruta: Path) -> tuple[str, str]:
    """Inspecciona los primeros bytes de CSV o CSV.GZ para detectar encoding y delimitador."""
    if ruta.name.lower().endswith(".gz"):
        import gzip

        with gzip.open(ruta, "rb") as gz:
            muestra = gz.read(8192)
    else:
        with open(ruta, "rb") as f:
            muestra = f.read(8192)

    encoding = "utf-8"
    texto = ""
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            texto = muestra.decode(enc)
            encoding = enc
            break
        except UnicodeDecodeError:
            continue
    else:
        texto = muestra.decode("latin-1", errors="replace")
        encoding = "latin-1"

    sep = ","
    if ";" in texto and texto.count(";") > texto.count(","):
        sep = ";"
    elif "\t" in texto and texto.count("\t") > texto.count(","):
        sep = "\t"
    return encoding, sep


def _iterar_chunks_archivo(
    ruta: Path,
    chunksize: int = 50000,
):
    """Itera DataFrames desde CSV, CSV.GZ o XLSX procesando por bloques."""
    nombre_lower = ruta.name.lower()
    if nombre_lower.endswith(".xlsx"):
        df_excel = pd.read_excel(ruta)
        if df_excel.empty:
            yield df_excel
            return
        for inicio in range(0, len(df_excel), chunksize):
            yield df_excel.iloc[inicio : inicio + chunksize].copy()
        return

    encoding, sep = _detectar_delimitador_y_encoding(ruta)
    lector = pd.read_csv(
        ruta,
        encoding=encoding,
        sep=sep,
        compression="infer",
        chunksize=chunksize,
        low_memory=False,
    )
    for chunk in lector:
        yield chunk


class ValidadorPrivacidadClinica:
    """Detecta y elimina columnas identificables antes de guardar salidas o exponer resúmenes."""

    @staticmethod
    def detectar_y_eliminar_pii(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        eliminadas = [
            col for col in df.columns if col.strip().lower() in COLUMNAS_PII_PROHIBIDAS
        ]
        if not eliminadas:
            return df, []
        return df.drop(columns=eliminadas).copy(), eliminadas

    @staticmethod
    def validar_sin_identificadores_en_endpoint(payload: Any) -> Any:
        """
        Verifica recursivamente que no se expongan claves ni menciones de identificación
        individual (subject_id, hadm_id, stay_id o PII) en respuestas de endpoints administrativos.
        """
        claves_sensibles = (
            {"subject_id", "hadm_id", "stay_id", "nombre_paciente", "nombre_completo"}
            | (COLUMNAS_PII_PROHIBIDAS - {"nombre"})
        )
        if isinstance(payload, dict):
            limpio: dict[str, Any] = {}
            for k, v in payload.items():
                if str(k).strip().lower() in claves_sensibles:
                    continue
                limpio[k] = ValidadorPrivacidadClinica.validar_sin_identificadores_en_endpoint(v)
            return limpio
        if isinstance(payload, list):
            return [
                ValidadorPrivacidadClinica.validar_sin_identificadores_en_endpoint(x)
                for x in payload
            ]
        if isinstance(payload, str):
            sanitizado = re.sub(r"\bsubject_id\b", "clave_paciente_seudonimizada", payload, flags=re.IGNORECASE)
            sanitizado = re.sub(r"\bhadm_id\b", "clave_admision", sanitizado, flags=re.IGNORECASE)
            sanitizado = re.sub(r"\bstay_id\b", "clave_visita", sanitizado, flags=re.IGNORECASE)
            return sanitizado
        return payload


class ValidadorEsquemaFuente:
    """Normaliza encabezados de fuentes externas sin modificar los archivos origen."""

    @staticmethod
    def normalizar_columnas(df: pd.DataFrame) -> pd.DataFrame:
        renombre = {}
        for col in df.columns:
            canon = ALIAS_COLUMNAS_CANONICAS.get(col.strip().lower())
            if canon and canon not in renombre.values():
                renombre[col] = canon
        return df.rename(columns=renombre).copy()

    @staticmethod
    def validar_columnas_diagnosticos(df: pd.DataFrame) -> None:
        faltantes = [c for c in ("subject_id", "icd_code", "icd_version") if c not in df.columns]
        if "hadm_id" not in df.columns and "stay_id" not in df.columns:
            faltantes.append("hadm_id o stay_id")
        if faltantes:
            raise ValueError(
                "La fuente diagnóstica no cumple el esquema requerido; faltan columnas: "
                + ", ".join(faltantes)
            )


class DetectorFuenteClinica:
    """Busca y valida disponibilidad de fuentes clínicas reales en el repositorio o rutas CLI."""

    def __init__(self, raiz: Path = RUTA_RAIZ_BACKEND):
        self.raiz = raiz

    def buscar_archivos_en_repositorio(self) -> list[str]:
        encontrados: list[str] = []
        for root, dirs, files in os.walk(self.raiz):
            dirs[:] = [d for d in dirs if d not in DIRECTORIOS_EXCLUIDOS_BUSQUEDA]
            for nombre in sorted(files):
                if nombre.endswith(".pkl"):
                    continue
                if nombre.lower() in ARCHIVOS_CLINICOS_BUSCADOS:
                    encontrados.append(_ruta_relativa_segura(Path(root) / nombre))
        return encontrados

    def inspeccionar_fuentes(
        self,
        rutas_cli: dict[str, Path | None],
    ) -> dict[str, Any]:
        archivos_repo = self.buscar_archivos_en_repositorio()
        encontrados: list[dict[str, Any]] = []
        faltantes: list[dict[str, Any]] = []
        columnas_por_fuente: dict[str, list[str]] = {}
        rutas_resueltas: dict[str, Path] = {}

        for rol, spec in ESPECIFICACION_FUENTES_COMPATIBLES.items():
            ruta = rutas_cli.get(rol)
            if ruta is not None and ruta.exists():
                encabezado = self._leer_encabezado(ruta)
                columnas_seguras = [
                    c for c in encabezado if c.strip().lower() not in COLUMNAS_PII_PROHIBIDAS
                ]
                columnas_por_fuente[rol] = columnas_seguras
                rutas_resueltas[rol] = ruta
                encontrados.append(
                    {
                        "rol": rol,
                        "ruta_relativa": _ruta_relativa_segura(ruta),
                        "sha256": calcular_sha256_archivo(ruta),
                        "tamano_bytes": int(ruta.stat().st_size),
                        "columnas_detectadas": columnas_seguras,
                    }
                )
            else:
                ruta_ref = _ruta_relativa_segura(ruta) if ruta is not None else spec["ruta_esperada"]
                faltantes.append(
                    {
                        "rol": rol,
                        "obligatorio": spec["obligatorio"],
                        "ruta_esperada": ruta_ref,
                        "columnas_requeridas": spec["columnas_requeridas"],
                        "descripcion": spec["descripcion"],
                    }
                )

        diag_ok = "diagnoses" in rutas_resueltas
        modalidad = "SIN_FUENTE_DIAGNOSTICA"
        if diag_ok:
            nombre_diag = rutas_resueltas["diagnoses"].name.lower()
            cols_diag = {c.strip().lower() for c in columnas_por_fuente["diagnoses"]}
            if "diagnoses_icd" in nombre_diag:
                modalidad = "MIMIC_IV_HOSP"
            elif "diagnosis" in nombre_diag or "stay_id" in cols_diag:
                modalidad = "MIMIC_IV_ED"
            else:
                modalidad = "EXPORTACION_HOSPITALARIA"

        return {
            "disponible": diag_ok,
            "estado_bloqueo": None if diag_ok else "BLOQUEADO_POR_FUENTE",
            "modalidad": modalidad,
            "archivos_encontrados_en_repo": archivos_repo,
            "fuentes_encontradas": encontrados,
            "fuentes_faltantes": faltantes,
            "columnas_por_fuente": columnas_por_fuente,
            "rutas_resueltas": {k: _ruta_relativa_segura(v) for k, v in rutas_resueltas.items()},
        }

    @staticmethod
    def _leer_encabezado(ruta: Path) -> list[str]:
        if ruta.name.lower().endswith(".xlsx"):
            df_head = pd.read_excel(ruta, nrows=0)
            return list(df_head.columns)
        encoding, sep = _detectar_delimitador_y_encoding(ruta)
        df_head = pd.read_csv(
            ruta,
            encoding=encoding,
            sep=sep,
            compression="infer",
            nrows=0,
        )
        return list(df_head.columns)


class NormalizadorCodigoCIE10:
    """Normaliza códigos diagnósticos diferenciando explícitamente ICD-9 de ICD-10."""

    def __init__(self, catalogo: dict[str, Any]):
        self.catalogo = catalogo
        self.sintomas_globales = {
            self.compactar(c) for c in catalogo.get("codigos_sintomas_globales_excluidos", [])
        }
        self.enfermedades: dict[str, dict[str, Any]] = catalogo.get("enfermedades", {})

    @staticmethod
    def compactar(codigo: Any) -> str:
        if codigo is None or (isinstance(codigo, float) and math.isnan(codigo)):
            return ""
        return re.sub(r"\s+", "", str(codigo).strip().upper()).replace(".", "")

    @staticmethod
    def normalizar_registro_codigo(
        codigo_raw: Any,
        version_icd_raw: Any,
    ) -> dict[str, Any]:
        codigo_original = "" if codigo_raw is None else str(codigo_raw)
        limpio = codigo_original.strip().upper()

        version_num: int | None = None
        if version_icd_raw is not None and not (
            isinstance(version_icd_raw, float) and math.isnan(version_icd_raw)
        ):
            try:
                version_num = int(float(str(version_icd_raw).strip()))
            except ValueError:
                version_num = None

        if version_num == 9:
            return {
                "codigo_original": codigo_original,
                "codigo_normalizado": limpio,
                "codigo_compacto": limpio.replace(".", ""),
                "categoria_raiz": limpio[:3] if limpio else "",
                "version_icd": 9,
                "es_icd10_valido": False,
                "motivo_rechazo": "version_icd9_no_convertida",
            }

        if version_num != 10:
            return {
                "codigo_original": codigo_original,
                "codigo_normalizado": "",
                "codigo_compacto": "",
                "categoria_raiz": "",
                "version_icd": version_num,
                "es_icd10_valido": False,
                "motivo_rechazo": "version_icd_no_admitida",
            }

        sin_espacios = re.sub(r"\s+", "", limpio)
        if not sin_espacios or not PATRON_CIE10.match(sin_espacios):
            return {
                "codigo_original": codigo_original,
                "codigo_normalizado": "",
                "codigo_compacto": "",
                "categoria_raiz": "",
                "version_icd": 10,
                "es_icd10_valido": False,
                "motivo_rechazo": "formato_cie10_invalido",
            }

        compacto = sin_espacios.replace(".", "")
        categoria_raiz = compacto[:3]
        normalizado = (
            f"{categoria_raiz}.{compacto[3:]}" if len(compacto) > 3 else compacto
        )

        return {
            "codigo_original": codigo_original,
            "codigo_normalizado": normalizado,
            "codigo_compacto": compacto,
            "categoria_raiz": categoria_raiz,
            "version_icd": 10,
            "es_icd10_valido": True,
            "motivo_rechazo": None,
        }

    def evaluar_codigo_para_enfermedad(
        self,
        codigo_compacto: str,
        version_icd: int | None,
        enfermedad_id: str,
    ) -> dict[str, Any]:
        """Determina si un código normalizado confirma la enfermedad o queda excluido."""
        if not codigo_compacto or version_icd != 10:
            return {"coincide": False, "regla": None, "excluido": False, "motivo": "no_icd10"}

        spec = self.enfermedades[enfermedad_id]
        obj_spec = spec.get("objetivo", {})
        exactos = {self.compactar(c) for c in obj_spec.get("codigos_exactos", [])}

        # Regla general: códigos de síntomas/signos R00-R99 nunca confirman una enfermedad,
        # salvo coincidencia exacta explícita en el catálogo (p. ej. R09.2 en paro_respiratorio)
        if codigo_compacto in self.sintomas_globales:
            return {
                "coincide": False,
                "regla": None,
                "excluido": True,
                "motivo": "codigo_sintoma_r00_r99_excluido",
            }
        if codigo_compacto.startswith("R") and codigo_compacto not in exactos:
            return {
                "coincide": False,
                "regla": None,
                "excluido": True,
                "motivo": "codigo_sintoma_r00_r99_excluido",
            }
        prefijos = [self.compactar(c) for c in obj_spec.get("prefijos_admitidos", [])]
        excluidos = {self.compactar(c) for c in obj_spec.get("codigos_excluidos", [])}
        antecedentes = {self.compactar(c) for c in obj_spec.get("codigos_antecedentes", [])}
        sintomas = {self.compactar(c) for c in obj_spec.get("codigos_sintomas_excluidos", [])}
        no_conf = {
            self.compactar(c) for c in obj_spec.get("codigos_relacionados_no_confirmatorios", [])
        }

        if codigo_compacto in sintomas:
            return {
                "coincide": False,
                "regla": None,
                "excluido": True,
                "motivo": "codigo_sintoma_enfermedad",
            }
        if codigo_compacto in antecedentes:
            return {
                "coincide": False,
                "regla": None,
                "excluido": True,
                "motivo": "codigo_antecedente_historico",
            }
        if any(codigo_compacto == exc or codigo_compacto.startswith(exc) for exc in excluidos if exc):
            return {
                "coincide": False,
                "regla": None,
                "excluido": True,
                "motivo": "codigo_excluido_por_regla",
            }
        if codigo_compacto in no_conf:
            return {
                "coincide": False,
                "regla": None,
                "excluido": False,
                "motivo": "codigo_relacionado_no_confirmatorio",
            }

        if codigo_compacto in exactos:
            return {
                "coincide": True,
                "regla": f"codigo_exacto:{codigo_compacto}",
                "excluido": False,
                "motivo": None,
            }

        for pref in prefijos:
            if len(pref) >= 3 and (codigo_compacto == pref or codigo_compacto.startswith(pref)):
                return {
                    "coincide": True,
                    "regla": f"prefijo_controlado:{pref}",
                    "excluido": False,
                    "motivo": None,
                }

        return {"coincide": False, "regla": None, "excluido": False, "motivo": None}


class CargadorDiccionarioCIE10:
    """Carga descripciones CIE desde d_icd_diagnoses sin alterar el archivo original."""

    @staticmethod
    def cargar(ruta: Path | None, chunksize: int = 50000) -> dict[tuple[str, int], str]:
        if ruta is None or not ruta.exists():
            return {}
        mapa: dict[tuple[str, int], str] = {}
        for chunk in _iterar_chunks_archivo(ruta, chunksize=chunksize):
            chunk_norm = ValidadorEsquemaFuente.normalizar_columnas(chunk)
            chunk_norm, _ = ValidadorPrivacidadClinica.detectar_y_eliminar_pii(chunk_norm)
            if not {"icd_code", "long_title"}.issubset(set(chunk_norm.columns)):
                continue
            tiene_ver = "icd_version" in chunk_norm.columns
            for _, fila in chunk_norm.iterrows():
                compacto = NormalizadorCodigoCIE10.compactar(fila["icd_code"])
                ver_val = 10
                if tiene_ver and pd.notna(fila["icd_version"]):
                    ver_val = int(float(fila["icd_version"]))
                if compacto and pd.notna(fila["long_title"]):
                    mapa[(compacto, ver_val)] = str(fila["long_title"]).strip()
        return mapa


class CargadorDiagnosticosCIE10:
    """Carga diagnósticos externos por chunks, normaliza CIE-10 y elimina duplicados."""

    def __init__(self, normalizador_cie: NormalizadorCodigoCIE10):
        self.normalizador_cie = normalizador_cie

    def cargar_y_normalizar(
        self,
        ruta: Path,
        subject_ids_objetivo: set[int] | None = None,
        chunksize: int = 50000,
    ) -> dict[str, Any]:
        estadisticas = {
            "filas_leidas": 0,
            "filas_filtradas_fuera_cohorte": 0,
            "filas_icd10_validas": 0,
            "filas_icd9_separadas": 0,
            "filas_invalidas_descartadas": 0,
            "duplicados_eliminados": 0,
            "columnas_pii_eliminadas": [],
            "inconsistencias": [],
        }
        acumulado_validas: list[pd.DataFrame] = []
        acumulado_icd9: list[pd.DataFrame] = []

        for chunk_raw in _iterar_chunks_archivo(ruta, chunksize=chunksize):
            estadisticas["filas_leidas"] += int(len(chunk_raw))
            chunk_limpio, pii = ValidadorPrivacidadClinica.detectar_y_eliminar_pii(chunk_raw)
            for c in pii:
                if c not in estadisticas["columnas_pii_eliminadas"]:
                    estadisticas["columnas_pii_eliminadas"].append(c)

            chunk = ValidadorEsquemaFuente.normalizar_columnas(chunk_limpio)
            ValidadorEsquemaFuente.validar_columnas_diagnosticos(chunk)

            if subject_ids_objetivo is not None:
                subj_num = pd.to_numeric(chunk["subject_id"], errors="coerce")
                mask_cohorte = subj_num.isin(subject_ids_objetivo)
                estadisticas["filas_filtradas_fuera_cohorte"] += int((~mask_cohorte).sum())
                chunk = chunk[mask_cohorte].copy()

            if chunk.empty:
                continue

            registros_norm = [
                self.normalizador_cie.normalizar_registro_codigo(
                    fila["icd_code"], fila["icd_version"]
                )
                for _, fila in chunk.iterrows()
            ]
            df_norm = pd.DataFrame(registros_norm, index=chunk.index)
            combinado = pd.concat([chunk.reset_index(drop=True), df_norm.reset_index(drop=True)], axis=1)

            mask_icd10 = combinado["es_icd10_valido"] == True  # noqa: E712
            mask_icd9 = combinado["motivo_rechazo"] == "version_icd9_no_convertida"
            mask_inv = (~mask_icd10) & (~mask_icd9)

            estadisticas["filas_icd10_validas"] += int(mask_icd10.sum())
            estadisticas["filas_icd9_separadas"] += int(mask_icd9.sum())
            estadisticas["filas_invalidas_descartadas"] += int(mask_inv.sum())

            if mask_inv.any():
                muestra_inv = combinado.loc[mask_inv, ["codigo_original", "version_icd", "motivo_rechazo"]].head(10)
                estadisticas["inconsistencias"].extend(muestra_inv.to_dict(orient="records"))

            if mask_icd10.any():
                acumulado_validas.append(combinado[mask_icd10].copy())
            if mask_icd9.any():
                acumulado_icd9.append(combinado[mask_icd9].copy())

        df_validas = (
            pd.concat(acumulado_validas, ignore_index=True)
            if acumulado_validas
            else pd.DataFrame(
                columns=[
                    "subject_id",
                    "hadm_id",
                    "stay_id",
                    "codigo_original",
                    "codigo_normalizado",
                    "codigo_compacto",
                    "categoria_raiz",
                    "version_icd",
                ]
            )
        )
        df_icd9 = (
            pd.concat(acumulado_icd9, ignore_index=True)
            if acumulado_icd9
            else pd.DataFrame(columns=["subject_id", "hadm_id", "stay_id", "version_icd"])
        )

        # Deduplicación diagnóstica controlada por episodio y código normalizado
        if not df_validas.empty:
            cols_clave = ["subject_id"]
            if "hadm_id" in df_validas.columns:
                cols_clave.append("hadm_id")
            if "stay_id" in df_validas.columns:
                cols_clave.append("stay_id")
            cols_clave.extend(["codigo_compacto", "version_icd"])
            antes = len(df_validas)
            df_validas = df_validas.drop_duplicates(subset=cols_clave, keep="first").reset_index(drop=True)
            estadisticas["duplicados_eliminados"] = int(antes - len(df_validas))

        return {
            "df_icd10": df_validas,
            "df_icd9": df_icd9,
            "estadisticas": estadisticas,
        }


class IntegradorDiagnosticosAdmision:
    """
    Integra diagnósticos CIE-10 priorizando (subject_id, hadm_id), con fallback controlado
    a edstays / (subject_id, stay_id) y validación estricta de cardinalidad.
    """

    @staticmethod
    def _normalizar_clave_entera(serie: pd.Series) -> pd.Series:
        return pd.to_numeric(serie, errors="coerce").astype("Int64")

    def cargar_edstays_mapeo(
        self,
        ruta_edstays: Path | None,
        chunksize: int = 50000,
    ) -> dict[tuple[int, int], int]:
        if ruta_edstays is None or not ruta_edstays.exists():
            return {}
        mapeo: dict[tuple[int, int], int] = {}
        for chunk in _iterar_chunks_archivo(ruta_edstays, chunksize=chunksize):
            norm = ValidadorEsquemaFuente.normalizar_columnas(chunk)
            if not {"subject_id", "stay_id", "hadm_id"}.issubset(set(norm.columns)):
                continue
            sub = norm.dropna(subset=["subject_id", "stay_id", "hadm_id"])
            for _, f in sub.iterrows():
                clave = (int(f["subject_id"]), int(f["stay_id"]))
                hadm = int(f["hadm_id"])
                if clave in mapeo and mapeo[clave] != hadm:
                    raise ValueError(
                        f"Inconsistencia muchos-a-muchos en edstays para clave {clave}: "
                        f"múltiples hadm_id ({mapeo[clave]}, {hadm})."
                    )
                mapeo[clave] = hadm
        return mapeo

    def cargar_admisiones_registradas(
        self,
        ruta_admissions: Path | None,
        subject_ids_objetivo: set[int] | None = None,
        chunksize: int = 50000,
    ) -> set[tuple[int, int]]:
        if ruta_admissions is None or not ruta_admissions.exists():
            return set()
        admisiones: set[tuple[int, int]] = set()
        for chunk in _iterar_chunks_archivo(ruta_admissions, chunksize=chunksize):
            norm = ValidadorEsquemaFuente.normalizar_columnas(chunk)
            if not {"subject_id", "hadm_id"}.issubset(set(norm.columns)):
                continue
            if subject_ids_objetivo is not None:
                norm = norm[pd.to_numeric(norm["subject_id"], errors="coerce").isin(subject_ids_objetivo)]
            for _, f in norm.dropna(subset=["subject_id", "hadm_id"]).iterrows():
                admisiones.add((int(f["subject_id"]), int(f["hadm_id"])))
        return admisiones

    def integrar(
        self,
        df_base: pd.DataFrame,
        df_icd10: pd.DataFrame,
        df_icd9: pd.DataFrame,
        diccionario_titulos: dict[tuple[str, int], str] | None = None,
        mapeo_edstays: dict[tuple[int, int], int] | None = None,
        admisiones_confirmadas: set[tuple[int, int]] | None = None,
    ) -> dict[str, Any]:
        filas_antes = int(len(df_base))
        trabajo = df_base.copy()
        dic = diccionario_titulos or {}
        ed_map = mapeo_edstays or {}
        adm_set = admisiones_confirmadas or set()

        col_paciente = detectar_columna_paciente(trabajo)
        trabajo[col_paciente] = self._normalizar_clave_entera(trabajo[col_paciente])
        if "hadm_id" in trabajo.columns:
            trabajo["hadm_id"] = self._normalizar_clave_entera(trabajo["hadm_id"])
        else:
            trabajo["hadm_id"] = pd.Series(pd.NA, index=trabajo.index, dtype="Int64")

        if "stay_id" in trabajo.columns:
            trabajo["stay_id"] = self._normalizar_clave_entera(trabajo["stay_id"])

        # Enriquecer hadm_id desde edstays cuando falte en Urgencias
        hadm_recuperados_edstays = 0
        if ed_map and "stay_id" in trabajo.columns:
            for idx, fila in trabajo.iterrows():
                if pd.isna(fila["hadm_id"]) and pd.notna(fila["stay_id"]) and pd.notna(fila[col_paciente]):
                    clave_ed = (int(fila[col_paciente]), int(fila["stay_id"]))
                    if clave_ed in ed_map:
                        trabajo.at[idx, "hadm_id"] = ed_map[clave_ed]
                        hadm_recuperados_edstays += 1

        tiene_hadm_diag = "hadm_id" in df_icd10.columns and df_icd10["hadm_id"].notna().any()
        tiene_stay_diag = "stay_id" in df_icd10.columns and df_icd10["stay_id"].notna().any()
        if not df_icd10.empty and not tiene_hadm_diag and not tiene_stay_diag:
            raise ValueError(
                "No se permite integrar diagnósticos únicamente por subject_id: la fuente "
                "diagnóstica debe incluir 'hadm_id' o 'stay_id'."
            )

        # Indexar diagnósticos ICD-10 estrictamente por (subject_id, hadm_id) y por (subject_id, stay_id)
        idx_hadm: dict[tuple[int, int], list[dict[str, Any]]] = {}
        idx_stay: dict[tuple[int, int], list[dict[str, Any]]] = {}
        claves_icd10_usadas_hadm: set[tuple[int, int]] = set()
        claves_icd10_usadas_stay: set[tuple[int, int]] = set()

        for _, f in df_icd10.iterrows():
            subj = int(f["subject_id"])
            comp = str(f["codigo_compacto"])
            norm_cod = str(f["codigo_normalizado"])
            titulo = str(f.get("long_title") or dic.get((comp, 10), "") or "").strip()
            item = {
                "codigo_compacto": comp,
                "codigo_normalizado": norm_cod,
                "codigo_original": str(f["codigo_original"]),
                "categoria_raiz": str(f["categoria_raiz"]),
                "titulo": titulo,
            }
            if "hadm_id" in f and pd.notna(f["hadm_id"]):
                idx_hadm.setdefault((subj, int(f["hadm_id"])), []).append(item)
            elif "stay_id" in f and pd.notna(f["stay_id"]):
                idx_stay.setdefault((subj, int(f["stay_id"])), []).append(item)

        # Detectar episodios codificados solo con ICD-9 para no marcarlos falsamente como negativos ICD-10
        icd9_por_hadm: set[tuple[int, int]] = set()
        icd9_por_stay: set[tuple[int, int]] = set()
        for _, f in df_icd9.iterrows():
            if pd.isna(f.get("subject_id")):
                continue
            subj = int(f["subject_id"])
            if "hadm_id" in f and pd.notna(f["hadm_id"]):
                icd9_por_hadm.add((subj, int(f["hadm_id"])))
            elif "stay_id" in f and pd.notna(f["stay_id"]):
                icd9_por_stay.add((subj, int(f["stay_id"])))

        # Construcción 1-a-1 controlada de metadatos agregados por episodio
        coberturas: list[int] = []
        origenes: list[str] = []
        calidades: list[str] = []
        versiones_icd: list[str] = []
        cantidades_dx: list[int] = []
        codigos_episodio: list[str] = []
        descripciones_episodio: list[str] = []
        episodios_icd10_dicts: list[list[dict[str, Any]]] = []

        pacientes_coincidentes: set[int] = set()
        admisiones_coincidentes: set[tuple[int, int]] = set()
        duplicacion_hadm_base = int(
            trabajo.dropna(subset=["hadm_id"]).duplicated(subset=[col_paciente, "hadm_id"]).sum()
        )

        for _, fila in trabajo.iterrows():
            subj = int(fila[col_paciente])
            hadm_val = None if pd.isna(fila["hadm_id"]) else int(fila["hadm_id"])
            stay_val = (
                int(fila["stay_id"])
                if ("stay_id" in trabajo.columns and pd.notna(fila["stay_id"]))
                else None
            )

            lista_dx: list[dict[str, Any]] = []
            cobertura = 0
            origen = "sin_cobertura_diagnostica"
            calidad = "sin_emparejamiento"
            ver_icd_ep = "DESCONOCIDO"

            if hadm_val is not None and (subj, hadm_val) in idx_hadm:
                lista_dx = idx_hadm[(subj, hadm_val)]
                claves_icd10_usadas_hadm.add((subj, hadm_val))
                cobertura = 1
                origen = "diagnoses_icd:subject_id+hadm_id"
                calidad = "exacta_admision"
                ver_icd_ep = "10"
                pacientes_coincidentes.add(subj)
                admisiones_coincidentes.add((subj, hadm_val))
            elif stay_val is not None and (subj, stay_val) in idx_stay:
                lista_dx = idx_stay[(subj, stay_val)]
                claves_icd10_usadas_stay.add((subj, stay_val))
                cobertura = 1
                origen = "ed_diagnosis:subject_id+stay_id"
                calidad = "exacta_urgencias"
                ver_icd_ep = "10"
                pacientes_coincidentes.add(subj)
            elif hadm_val is not None and (subj, hadm_val) in icd9_por_hadm:
                cobertura = 0
                origen = "solo_icd9_en_admision"
                calidad = "solo_icd9_sin_icd10"
                ver_icd_ep = "9"
            elif stay_val is not None and (subj, stay_val) in icd9_por_stay:
                cobertura = 0
                origen = "solo_icd9_en_urgencias"
                calidad = "solo_icd9_sin_icd10"
                ver_icd_ep = "9"
            elif hadm_val is not None and (subj, hadm_val) in adm_set:
                cobertura = 1
                origen = "admissions_sin_codigos_dx"
                calidad = "admision_confirmada_sin_filas_dx"
                ver_icd_ep = "10"
                pacientes_coincidentes.add(subj)
                admisiones_coincidentes.add((subj, hadm_val))

            coberturas.append(cobertura)
            origenes.append(origen)
            calidades.append(calidad)
            versiones_icd.append(ver_icd_ep)
            cantidades_dx.append(len(lista_dx))
            codigos_episodio.append("|".join(sorted({d["codigo_normalizado"] for d in lista_dx})))
            descripciones_episodio.append(
                " | ".join(sorted({d["titulo"] for d in lista_dx if d["titulo"]}))
            )
            episodios_icd10_dicts.append(lista_dx)

        trabajo["cobertura_diagnostica"] = coberturas
        trabajo["version_dataset"] = VERSION_DATASET_V2
        trabajo["origen_etiqueta"] = origenes
        trabajo["calidad_emparejamiento"] = calidades
        trabajo["version_icd"] = versiones_icd
        trabajo["cantidad_diagnosticos_episodio"] = cantidades_dx
        trabajo["codigos_cie10_episodio"] = codigos_episodio
        trabajo["descripciones_cie10_episodio"] = descripciones_episodio

        filas_despues = int(len(trabajo))
        if filas_despues != filas_antes:
            raise ValueError(
                f"Multiplicación inesperada de filas en la integración: antes={filas_antes}, después={filas_despues}."
            )

        admisiones_base = {
            (int(f[col_paciente]), int(f["hadm_id"]))
            for _, f in trabajo.dropna(subset=["hadm_id"]).iterrows()
        }
        diagnosticos_sin_corresp = sum(
            len(v) for k, v in idx_hadm.items() if k not in claves_icd10_usadas_hadm
        ) + sum(len(v) for k, v in idx_stay.items() if k not in claves_icd10_usadas_stay)

        visitas_cubiertas = int(sum(coberturas))
        visitas_sin_dx = filas_antes - visitas_cubiertas
        total_pacientes = int(trabajo[col_paciente].nunique())

        cardinalidad = "muchos_a_uno_agregado" if any(c > 1 for c in cantidades_dx) else "uno_a_uno"

        return {
            "df_integrado": trabajo,
            "episodios_icd10": episodios_icd10_dicts,
            "resumen_join": {
                "filas_antes_join": filas_antes,
                "filas_despues_join": filas_despues,
                "cardinalidad_verificada": cardinalidad,
                "duplicacion_filas_por_join": 0,
                "admisiones_repetidas_en_visitas_base": duplicacion_hadm_base,
                "hadm_recuperados_via_edstays": hadm_recuperados_edstays,
                "pacientes_base_unicos": total_pacientes,
                "pacientes_coincidentes": len(pacientes_coincidentes),
                "admisiones_base_unicas": len(admisiones_base),
                "admisiones_coincidentes": len(admisiones_coincidentes),
                "visitas_con_cobertura_diagnostica": visitas_cubiertas,
                "visitas_sin_diagnostico_o_sin_cobertura": visitas_sin_dx,
                "diagnosticos_sin_correspondencia": int(diagnosticos_sin_corresp),
                "porcentaje_cobertura_visitas": (
                    round((visitas_cubiertas / filas_antes) * 100.0, 2) if filas_antes else 0.0
                ),
                "porcentaje_cobertura_pacientes": (
                    round((len(pacientes_coincidentes) / total_pacientes) * 100.0, 2)
                    if total_pacientes
                    else 0.0
                ),
            },
        }


class GeneradorEtiquetasRespiratorias:
    """Genera objetivos binarios tri-estado (1=Positivo, 0=Negativo cubierto, NA=Desconocido)."""

    def __init__(self, normalizador_cie: NormalizadorCodigoCIE10):
        self.normalizador_cie = normalizador_cie

    def generar_para_cohorte(
        self,
        df_integrado: pd.DataFrame,
        episodios_icd10: list[list[dict[str, Any]]],
    ) -> dict[str, Any]:
        col_paciente = detectar_columna_paciente(df_integrado)
        etiquetas_meta: dict[str, Any] = {}
        diagnosticos_encontrados: list[dict[str, Any]] = []
        hash_config = _hash_dict_canonico(self.normalizador_cie.catalogo)
        fecha_gen = datetime.now(timezone.utc).isoformat()

        conteo_por_codigo: dict[str, dict[str, Any]] = {}
        for idx, lista_dx in enumerate(episodios_icd10):
            pac = int(df_integrado.iloc[idx][col_paciente])
            for dx in lista_dx:
                cod = dx["codigo_normalizado"]
                info = conteo_por_codigo.setdefault(
                    cod,
                    {
                        "codigo_normalizado": cod,
                        "categoria_raiz": dx["categoria_raiz"],
                        "titulo": dx["titulo"],
                        "frecuencia_episodios": 0,
                        "pacientes_unicos_set": set(),
                    },
                )
                info["frecuencia_episodios"] += 1
                info["pacientes_unicos_set"].add(pac)

        for _, info in sorted(
            conteo_por_codigo.items(), key=lambda par: (-par[1]["frecuencia_episodios"], par[0])
        ):
            diagnosticos_encontrados.append(
                {
                    "codigo_normalizado": info["codigo_normalizado"],
                    "categoria_raiz": info["categoria_raiz"],
                    "titulo": info["titulo"],
                    "frecuencia_episodios": info["frecuencia_episodios"],
                    "pacientes_unicos": len(info["pacientes_unicos_set"]),
                }
            )

        df_resultado = df_integrado.copy()
        sesgos_detectados = self._evaluar_sesgos_etiquetado(df_resultado, episodios_icd10)

        for enf_id, spec in self.normalizador_cie.enfermedades.items():
            col_obj = str(spec["columna_objetivo"])
            es_existente = bool(spec.get("es_modelo_existente", False))

            if es_existente and col_obj in df_resultado.columns:
                serie = pd.to_numeric(df_resultado[col_obj], errors="coerce").astype("Int64")
                fuente = f"etiqueta_v1_preservada:{col_obj}"
                codigos_usados = spec.get("objetivo", {}).get("prefijos_admitidos", [])
                excluidos_ep = 0
                ambiguos_ep = 0
            else:
                valores: list[Any] = []
                codigos_positivos_set: set[str] = set()
                excluidos_ep = 0
                ambiguos_ep = 0

                for idx, lista_dx in enumerate(episodios_icd10):
                    cobertura = int(df_resultado.iloc[idx]["cobertura_diagnostica"])
                    if cobertura == 0:
                        valores.append(pd.NA)
                        continue

                    es_pos = False
                    tuvo_excluido = False
                    tuvo_no_conf = False
                    for dx in lista_dx:
                        eval_dx = self.normalizador_cie.evaluar_codigo_para_enfermedad(
                            codigo_compacto=dx["codigo_compacto"],
                            version_icd=10,
                            enfermedad_id=enf_id,
                        )
                        if eval_dx["coincide"]:
                            es_pos = True
                            codigos_positivos_set.add(dx["codigo_normalizado"])
                        elif eval_dx["excluido"]:
                            tuvo_excluido = True
                        elif eval_dx["motivo"] == "codigo_relacionado_no_confirmatorio":
                            tuvo_no_conf = True

                    if es_pos:
                        valores.append(1)
                    else:
                        valores.append(0)
                        if tuvo_excluido:
                            excluidos_ep += 1
                        if tuvo_no_conf:
                            ambiguos_ep += 1

                serie = pd.Series(valores, index=df_resultado.index, dtype="Int64", name=col_obj)
                df_resultado[col_obj] = serie
                fuente = "diagnoses_icd:reglas_cie10_v2"
                codigos_usados = sorted(codigos_positivos_set)

            mask_pos = serie == 1
            mask_neg = serie == 0
            mask_na = serie.isna()

            pac_pos = set(df_resultado.loc[mask_pos, col_paciente].tolist())
            pac_neg = set(df_resultado.loc[mask_neg, col_paciente].tolist()) - pac_pos
            pac_todos_conocidos = pac_pos | pac_neg
            pac_na = set(df_resultado.loc[mask_na, col_paciente].tolist()) - pac_todos_conocidos

            etiquetas_meta[enf_id] = {
                "columna_objetivo": col_obj,
                "regla_diagnostica": spec.get("objetivo", {}).get("reglas_prefijo", ""),
                "codigos_encontrados": codigos_usados,
                "codigos_confirmatorios_catalogo": spec.get("objetivo", {}).get(
                    "prefijos_admitidos", []
                ),
                "codigos_excluidos_catalogo": spec.get("objetivo", {}).get("codigos_excluidos", []),
                "fuente": fuente,
                "version_icd": "10",
                "fecha_generacion": fecha_gen,
                "registros_positivos": int(mask_pos.sum()),
                "registros_negativos": int(mask_neg.sum()),
                "registros_desconocidos": int(mask_na.sum()),
                "pacientes_positivos_unicos": len(pac_pos),
                "pacientes_negativos_unicos": len(pac_neg),
                "pacientes_desconocidos_unicos": len(pac_na),
                "diagnosticos_excluidos_episodios": excluidos_ep,
                "casos_ambiguos": ambiguos_ep,
                "hash_configuracion": hash_config,
            }

        return {
            "df_etiquetado": df_resultado,
            "etiquetas_meta": etiquetas_meta,
            "diagnosticos_cie10_encontrados": diagnosticos_encontrados,
            "sesgos_etiquetado": sesgos_detectados,
            "hash_catalogo": hash_config,
        }

    def _evaluar_sesgos_etiquetado(
        self,
        df: pd.DataFrame,
        episodios_icd10: list[list[dict[str, Any]]],
    ) -> dict[str, Any]:
        reglas: list[dict[str, Any]] = []

        sin_cobertura = int((df["cobertura_diagnostica"] == 0).sum()) if "cobertura_diagnostica" in df.columns else 0
        reglas.append(
            {
                "id_regla": "ausencia_fuente_no_es_negativo",
                "severidad": "alta",
                "descripcion": "Episodios sin cobertura diagnóstica confirmada marcados como NA (nunca convertidos a 0).",
                "filas_afectadas": sin_cobertura,
                "control_aplicado": True,
            }
        )

        solo_icd9 = int((df["version_icd"] == "9").sum()) if "version_icd" in df.columns else 0
        reglas.append(
            {
                "id_regla": "separacion_icd9_icd10",
                "severidad": "alta",
                "descripcion": "Registros con icd_version=9 separados sin conversión silenciosa a ICD-10.",
                "filas_afectadas": solo_icd9,
                "control_aplicado": True,
            }
        )

        sintomas_bloqueados = 0
        antecedentes_bloqueados = 0
        for lista_dx in episodios_icd10:
            for dx in lista_dx:
                comp = dx["codigo_compacto"]
                if comp.startswith("R") or comp in self.normalizador_cie.sintomas_globales:
                    sintomas_bloqueados += 1
                if comp.startswith("Z8"):
                    antecedentes_bloqueados += 1

        reglas.extend(
            [
                {
                    "id_regla": "exclusion_sintomas_r00_r99",
                    "severidad": "alta",
                    "descripcion": "Códigos del capítulo R00-R99 bloqueados para evitar etiquetar síntomas como diagnóstico.",
                    "filas_afectadas": sintomas_bloqueados,
                    "control_aplicado": True,
                },
                {
                    "id_regla": "separacion_antecedente_vs_actual",
                    "severidad": "alta",
                    "descripcion": "Antecedentes (ant_* y códigos Z85-Z87) excluidos como confirmación de episodio agudo actual.",
                    "filas_afectadas": antecedentes_bloqueados,
                    "control_aplicado": True,
                },
                {
                    "id_regla": "exclusion_chiefcomplaint_y_texto_libre",
                    "severidad": "alta",
                    "descripcion": "chiefcomplaint, long_title y descripciones clínicas bloqueados tanto para generar etiquetas como como predictores.",
                    "filas_afectadas": int(len(df)),
                    "control_aplicado": True,
                },
                {
                    "id_regla": "integracion_por_admision_y_episodio",
                    "severidad": "alta",
                    "descripcion": "Prohibición de join solo por subject_id cuando existe hadm_id para evitar cruce entre admisiones.",
                    "filas_afectadas": int(len(df)),
                    "control_aplicado": True,
                },
            ]
        )

        return {
            "fecha_evaluacion_utc": datetime.now(timezone.utc).isoformat(),
            "reglas_verificadas": reglas,
        }


def validar_division_preliminar_por_paciente(
    df: pd.DataFrame,
    columna_paciente: str,
    columna_objetivo: str,
    semilla: int = 42,
    n_splits: int = 5,
) -> dict[str, Any]:
    """
    Valida factibilidad de partición preliminar estratificada por paciente sin fuga entre grupos.
    """
    sub = df[df[columna_objetivo].notna()].copy()
    sub[columna_objetivo] = sub[columna_objetivo].astype(int)
    y = sub[columna_objetivo]
    grupos = sub[columna_paciente]

    pac_pos = int(sub.loc[y == 1, columna_paciente].nunique())
    pac_neg = int(sub.loc[y == 0, columna_paciente].nunique())

    if set(y.unique().tolist()) != {0, 1} or pac_pos < 2 or pac_neg < 2:
        return {
            "factible": False,
            "motivo": "Insuficientes pacientes positivos o negativos en episodios con cobertura.",
            "interseccion_pacientes": None,
            "semilla_utilizada": semilla,
        }

    estrategia = "StratifiedGroupKFold"
    splits_efectivos = min(n_splits, pac_pos, pac_neg)

    idx_train = None
    idx_test = None
    if splits_efectivos >= 2:
        sgkf = StratifiedGroupKFold(
            n_splits=splits_efectivos,
            shuffle=True,
            random_state=semilla,
        )
        for tr_i, te_i in sgkf.split(sub, y, groups=grupos):
            y_tr_s = set(y.iloc[tr_i].unique().tolist())
            y_te_s = set(y.iloc[te_i].unique().tolist())
            if y_tr_s == {0, 1} and y_te_s == {0, 1}:
                idx_train, idx_test = tr_i, te_i
                break

    if idx_train is None or idx_test is None:
        estrategia = "GroupShuffleSplit"
        for off in range(100):
            gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=semilla + off)
            tr_i, te_i = next(gss.split(sub, y, groups=grupos))
            if set(y.iloc[tr_i].unique().tolist()) == {0, 1} and set(y.iloc[te_i].unique().tolist()) == {0, 1}:
                idx_train, idx_test = tr_i, te_i
                semilla = semilla + off
                break

    if idx_train is None or idx_test is None:
        return {
            "factible": False,
            "motivo": "El conjunto de prueba preliminar quedó sin ambas clases {0, 1}.",
            "interseccion_pacientes": None,
            "semilla_utilizada": semilla,
        }

    train_df = sub.iloc[idx_train]
    test_df = sub.iloc[idx_test]

    pac_train_set = set(train_df[columna_paciente].tolist())
    pac_test_set = set(test_df[columna_paciente].tolist())
    interseccion = pac_train_set.intersection(pac_test_set)
    if interseccion:
        raise ValueError(
            f"Fuga crítica en partición preliminar por paciente: {len(interseccion)} pacientes repetidos."
        )

    pos_train_set = set(train_df.loc[train_df[columna_objetivo] == 1, columna_paciente].tolist())
    pos_test_set = set(test_df.loc[test_df[columna_objetivo] == 1, columna_paciente].tolist())
    neg_train_set = (
        set(train_df.loc[train_df[columna_objetivo] == 0, columna_paciente].tolist())
        - pos_train_set
    )
    neg_test_set = (
        set(test_df.loc[test_df[columna_objetivo] == 0, columna_paciente].tolist())
        - pos_test_set
    )
    pos_train = len(pos_train_set)
    pos_test = len(pos_test_set)
    neg_train = len(neg_train_set)
    neg_test = len(neg_test_set)

    if pos_test <= 0 or neg_test <= 0 or pos_train <= 0 or neg_train <= 0:
        return {
            "factible": False,
            "motivo": "Alguna partición preliminar quedó con cero pacientes positivos o negativos.",
            "interseccion_pacientes": len(interseccion),
            "semilla_utilizada": semilla,
        }

    prev_train = round(float(train_df[columna_objetivo].mean()) * 100.0, 2)
    prev_test = round(float(test_df[columna_objetivo].mean()) * 100.0, 2)

    return {
        "factible": True,
        "estrategia_particion": estrategia,
        "semilla_utilizada": int(semilla),
        "interseccion_pacientes": 0,
        "pacientes_positivos_train": pos_train,
        "pacientes_positivos_test": pos_test,
        "pacientes_negativos_train": neg_train,
        "pacientes_negativos_test": neg_test,
        "registros_train": int(len(train_df)),
        "registros_test": int(len(test_df)),
        "prevalencia_train_pct": prev_train,
        "prevalencia_test_pct": prev_test,
        "diferencia_prevalencia_pct": round(abs(prev_train - prev_test), 2),
    }


class VersionadorDataset:
    """Genera y versiona prosys_dataset_cie10_v2 (.csv, .xlsx) y su manifiesto de forma atómica."""

    @staticmethod
    def guardar_dataset_v2(
        df: pd.DataFrame,
        ruta_csv: Path,
        force: bool = False,
    ) -> dict[str, str]:
        ruta_xlsx = ruta_csv.with_suffix(".xlsx")
        if ruta_csv.exists() and not force:
            raise FileExistsError(
                f"El archivo de salida ya existe ({ruta_csv}). Usa --force para sobrescribir."
            )

        # Escritura CSV atómica con NA explícito (sin convertir desconocidos a 0)
        ruta_csv.parent.mkdir(parents=True, exist_ok=True)
        fd_csv, tmp_csv_str = tempfile.mkstemp(
            dir=str(ruta_csv.parent),
            prefix=f".{ruta_csv.stem}_",
            suffix=".tmp.csv",
        )
        os.close(fd_csv)
        tmp_csv = Path(tmp_csv_str)
        try:
            df.to_csv(tmp_csv, index=False, encoding="utf-8-sig", na_rep="NA")
            os.replace(tmp_csv, ruta_csv)
        except Exception:
            if tmp_csv.exists():
                tmp_csv.unlink(missing_ok=True)
            raise

        # Escritura XLSX atómica
        fd_xls, tmp_xls_str = tempfile.mkstemp(
            dir=str(ruta_xlsx.parent),
            prefix=f".{ruta_xlsx.stem}_",
            suffix=".tmp.xlsx",
        )
        os.close(fd_xls)
        tmp_xls = Path(tmp_xls_str)
        try:
            df.to_excel(tmp_xls, index=False)
            os.replace(tmp_xls, ruta_xlsx)
        except Exception:
            if tmp_xls.exists():
                tmp_xls.unlink(missing_ok=True)
            raise

        return {
            "ruta_csv": _ruta_relativa_segura(ruta_csv),
            "ruta_xlsx": _ruta_relativa_segura(ruta_xlsx),
            "sha256_csv": calcular_sha256_archivo(ruta_csv),
            "sha256_xlsx": calcular_sha256_archivo(ruta_xlsx),
        }


class GeneradorManifiestoDataset:
    """Construye el manifiesto reproducible sin incluir rutas absolutas locales."""

    @staticmethod
    def _obtener_commit_git() -> str | None:
        try:
            salida = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(RUTA_RAIZ_BACKEND),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            return salida or None
        except Exception:
            return None

    @classmethod
    def generar_y_guardar(
        cls,
        ruta_manifiesto: Path,
        df_v2: pd.DataFrame,
        salidas_v2: dict[str, str],
        metadatos_base: dict[str, Any],
        inspeccion_fuentes: dict[str, Any],
        estadisticas_carga_dx: dict[str, Any],
        resumen_join: dict[str, Any],
        etiquetas_meta: dict[str, Any],
        version_catalogo: str,
        seed: int,
        comando_usado: str,
        advertencias: list[str],
    ) -> dict[str, Any]:
        col_paciente = detectar_columna_paciente(df_v2)
        col_consulta = detectar_columna_consulta(df_v2)

        manifiesto = {
            "nombre_dataset": Path(salidas_v2["ruta_csv"]).stem,
            "version": VERSION_DATASET_V2,
            "fecha_creacion_utc": datetime.now(timezone.utc).isoformat(),
            "archivos_fuente": [
                {
                    "rol": "dataset_base_v1",
                    "ruta_relativa": metadatos_base["ruta_dataset"],
                    "sha256": metadatos_base["sha256"],
                },
                *[
                    {
                        "rol": f["rol"],
                        "ruta_relativa": f["ruta_relativa"],
                        "sha256": f["sha256"],
                    }
                    for f in inspeccion_fuentes["fuentes_encontradas"]
                ],
            ],
            "ruta_salida_csv": salidas_v2["ruta_csv"],
            "ruta_salida_xlsx": salidas_v2["ruta_xlsx"],
            "sha256_salida_csv": salidas_v2["sha256_csv"],
            "sha256_salida_xlsx": salidas_v2["sha256_xlsx"],
            "numero_filas": int(len(df_v2)),
            "numero_columnas": int(len(df_v2.columns)),
            "pacientes_unicos": int(df_v2[col_paciente].nunique()),
            "admisiones_unicas": (
                int(df_v2["hadm_id"].nunique(dropna=True)) if "hadm_id" in df_v2.columns else 0
            ),
            "visitas_unicas": (
                int(df_v2[col_consulta].nunique()) if col_consulta else int(len(df_v2))
            ),
            "cobertura_diagnostica": {
                "visitas_cubiertas": resumen_join["visitas_con_cobertura_diagnostica"],
                "porcentaje_cobertura_visitas": resumen_join["porcentaje_cobertura_visitas"],
                "pacientes_coincidentes": resumen_join["pacientes_coincidentes"],
                "porcentaje_cobertura_pacientes": resumen_join["porcentaje_cobertura_pacientes"],
            },
            "etiquetas_creadas": {
                k: {
                    "columna_objetivo": v["columna_objetivo"],
                    "positivos_unicos": v["pacientes_positivos_unicos"],
                    "negativos_unicos": v["pacientes_negativos_unicos"],
                    "desconocidos_registros": v["registros_desconocidos"],
                }
                for k, v in etiquetas_meta.items()
            },
            "reglas_aplicadas": [
                "Normalización CIE-10 estricta sin conversión silenciosa de ICD-9.",
                "Emparejamiento prioritario por (subject_id, hadm_id) con respaldo documentado por stay_id.",
                "Etiquetado tri-estado (1=Positivo, 0=Negativo cubierto, NA=Sin cobertura).",
                "Exclusión de códigos R00-R99, Z85-Z87 y menciones de chiefcomplaint como diagnóstico.",
            ],
            "filas_excluidas_ingesta": {
                "icd9_separadas": estadisticas_carga_dx["filas_icd9_separadas"],
                "invalidas_descartadas": estadisticas_carga_dx["filas_invalidas_descartadas"],
                "fuera_cohorte": estadisticas_carga_dx["filas_filtradas_fuera_cohorte"],
            },
            "duplicados_eliminados": estadisticas_carga_dx["duplicados_eliminados"],
            "version_catalogo": version_catalogo,
            "seed": seed,
            "git_commit": cls._obtener_commit_git(),
            "comando_utilizado": comando_usado,
            "entorno_ejecucion": {
                "python_version": sys.version.split()[0],
                "pandas_version": pd.__version__,
                "scikit_learn_version": sklearn.__version__,
                "pgmpy_version": pgmpy.__version__,
            },
            "advertencias": advertencias,
        }

        _escritura_atomica_json(ruta_manifiesto, manifiesto)
        return manifiesto


class AuditorCohorteRespiratoria:
    """Evalúa viabilidad real en Fase 2, selecciona hasta top_n modelos y emite reportes."""

    @staticmethod
    def clasificar_estado_capacidad(pacientes_positivos_unicos: int) -> str:
        if pacientes_positivos_unicos < 20:
            return "DATOS_INSUFICIENTES"
        if pacientes_positivos_unicos < 40:
            return "EXPLORATORIO"
        if pacientes_positivos_unicos < 100:
            return "PROTOTIPO_ACADEMICO"
        if pacientes_positivos_unicos < 200:
            return "CANDIDATO_RAZONABLE"
        return "CANDIDATO_PRIORITARIO"

    def auditar_y_preparar_seleccion(
        self,
        df_v2: pd.DataFrame,
        etiquetas_meta: dict[str, Any],
        catalogo: dict[str, Any],
        metadatos_dataset_v2: dict[str, str],
        models_dir: Path,
        min_positive_patients: int = 20,
        top_n: int = 10,
        seed: int = 42,
        force: bool = False,
    ) -> dict[str, Any]:
        col_paciente = detectar_columna_paciente(df_v2)
        col_consulta = detectar_columna_consulta(df_v2)
        calidad_v2 = auditar_calidad_variables(df_v2, col_paciente, col_consulta)
        calidad_por_col = {c["columna"]: c for c in calidad_v2["columnas"]}
        detector_fuga = DetectorFugaInformacion()
        selector_ev = SelectorEvidencias()

        evaluaciones: list[dict[str, Any]] = []
        enfermedades = catalogo.get("enfermedades", {})

        for enf_id, spec in enfermedades.items():
            meta_lbl = etiquetas_meta[enf_id]
            col_obj = meta_lbl["columna_objetivo"]
            es_existente = bool(spec.get("es_modelo_existente", False))

            serie_valid = df_v2[col_obj]
            fugas = detector_fuga.evaluar(
                df=df_v2.drop(
                    columns=[c for c in COLUMNAS_METADATOS_EPISODIO_V2 if c in df_v2.columns],
                    errors="ignore",
                ),
                enfermedad_id=enf_id,
                columna_objetivo=col_obj,
                serie_objetivo=None,
            )
            # Agregar explícitamente las columnas técnicas v2 y descripciones como excluidas por fuga/trazabilidad
            excluidas = list(fugas["variables_excluidas"])
            ya_excluidas = {e["variable"] for e in excluidas}
            for col_tec in sorted(COLUMNAS_METADATOS_EPISODIO_V2):
                if col_tec in df_v2.columns and col_tec not in ya_excluidas:
                    excluidas.append(
                        {
                            "variable": col_tec,
                            "categoria_exclusion": "trazabilidad_o_diagnostico_v2",
                            "momento_clinico": "cierre_diagnostico",
                            "motivo": "Metadato de cobertura/integración o descripción diagnóstica; excluido como predictor.",
                        }
                    )

            vars_sel = selector_ev.seleccionar(
                variables_permitidas=fugas["variables_permitidas"],
                sugeridas=spec.get("variables_evidencia_sugeridas"),
            )

            pct_falt = [
                calidad_por_col[v]["pct_faltantes_total"]
                for v in vars_sel
                if v in calidad_por_col
            ]
            falt_prom = round(sum(pct_falt) / len(pct_falt), 2) if pct_falt else 100.0

            pos_u = int(meta_lbl["pacientes_positivos_unicos"])
            neg_u = int(meta_lbl["pacientes_negativos_unicos"])
            desc_reg = int(meta_lbl["registros_desconocidos"])
            total_reg = int(len(df_v2))
            cubiertos_reg = int(meta_lbl["registros_positivos"] + meta_lbl["registros_negativos"])
            cobertura_pct = round((cubiertos_reg / total_reg) * 100.0, 2) if total_reg else 0.0
            pct_desconocidos = round((desc_reg / total_reg) * 100.0, 2) if total_reg else 0.0

            total_pac_cubiertos = pos_u + neg_u
            prevalencia_pac = (
                round((pos_u / total_pac_cubiertos) * 100.0, 2) if total_pac_cubiertos else 0.0
            )

            clasificacion = self.clasificar_estado_capacidad(pos_u)
            viabilidad, desglose = calcular_puntuacion_viabilidad(
                pacientes_positivos_unicos=pos_u,
                pacientes_negativos_unicos=neg_u,
                variables_utiles=len(vars_sel),
                pct_faltantes_promedio=falt_prom,
                fuente_etiqueta_confiable=(cubiertos_reg > 0),
            )

            # Validar división preliminar solo cuando hay >= min_positive_patients y >= 20 negativos cubiertos
            if pos_u >= min_positive_patients and neg_u >= 20:
                particion = validar_division_preliminar_por_paciente(
                    df=df_v2,
                    columna_paciente=col_paciente,
                    columna_objetivo=col_obj,
                    semilla=seed,
                )
            else:
                particion = {
                    "factible": False,
                    "motivo": (
                        f"Requiere >= {min_positive_patients} pacientes positivos ({pos_u}) "
                        f"y >= 20 negativos con cobertura ({neg_u})."
                    ),
                    "interseccion_pacientes": None,
                    "semilla_utilizada": seed,
                }

            if es_existente:
                estado_modelo = "PRESERVADO_FASE1"
            elif (
                pos_u >= min_positive_patients
                and neg_u >= 20
                and len(vars_sel) > 0
                and particion.get("factible", False)
            ):
                estado_modelo = "LISTO_PARA_ENTRENAR" if pos_u >= 40 else "EXPLORATORIO"
            else:
                estado_modelo = "DATOS_INSUFICIENTES"

            evaluaciones.append(
                {
                    "modelo_id": enf_id,
                    "nombre": spec["nombre"],
                    "es_candidata_inicial": bool(spec.get("es_candidata_inicial", False)),
                    "es_modelo_existente": es_existente,
                    "columna_objetivo": col_obj,
                    "codigos_cie10_confirmatorios": meta_lbl["codigos_encontrados"],
                    "codigos_cie10_catalogo": meta_lbl["codigos_confirmatorios_catalogo"],
                    "codigos_excluidos": meta_lbl["codigos_excluidos_catalogo"],
                    "regla_generacion_etiqueta": meta_lbl["regla_diagnostica"],
                    "fuente_diagnostico": meta_lbl["fuente"],
                    "pacientes_positivos_unicos": pos_u,
                    "pacientes_negativos_unicos": neg_u,
                    "desconocidos_registros": desc_reg,
                    "pct_desconocidos": pct_desconocidos,
                    "cobertura_diagnostica_pct": cobertura_pct,
                    "prevalencia_pct": prevalencia_pac,
                    "variables_candidatas": vars_sel,
                    "cantidad_variables_utiles": len(vars_sel),
                    "pct_faltantes_evidencias": falt_prom,
                    "variables_permitidas": fugas["variables_permitidas"],
                    "variables_excluidas": excluidas,
                    "clasificacion": clasificacion,
                    "viabilidad": viabilidad,
                    "desglose_viabilidad": desglose,
                    "estado": estado_modelo,
                    "viable_nuevo_modelo": (not es_existente)
                    and estado_modelo in {"EXPLORATORIO", "LISTO_PARA_ENTRENAR"},
                    "particion_preliminar": particion,
                    "casos_ambiguos": meta_lbl["casos_ambiguos"],
                }
            )

        # Orden por criterios de la Sección 14 (sin favorecer candidatas iniciales)
        ranking = sorted(
            evaluaciones,
            key=lambda e: (
                -int(e["pacientes_positivos_unicos"]),
                -float(e["cobertura_diagnostica_pct"]),
                -int(e["cantidad_variables_utiles"]),
                float(e["pct_faltantes_evidencias"]),
                -float(e["desglose_viabilidad"]["puntos_equilibrio_clases"]),
                0 if e["particion_preliminar"].get("factible") else 1,
                -float(e["viabilidad"]),
                str(e["modelo_id"]),
            ),
        )

        seleccionados = [e for e in ranking if e["viable_nuevo_modelo"]][:top_n]
        carpetas_creadas: list[str] = []
        for item in seleccionados:
            ruta_carp = self._crear_carpeta_configuracion_fase2(
                item=item,
                models_dir=models_dir,
                metadatos_dataset_v2=metadatos_dataset_v2,
                seed=seed,
                force=force,
            )
            carpetas_creadas.append(ruta_carp)

        return {
            "calidad_v2": calidad_v2,
            "ranking": [
                {"posicion": idx, **item} for idx, item in enumerate(ranking, start=1)
            ],
            "seleccionados": seleccionados,
            "carpetas_creadas": carpetas_creadas,
        }

    def _crear_carpeta_configuracion_fase2(
        self,
        item: dict[str, Any],
        models_dir: Path,
        metadatos_dataset_v2: dict[str, str],
        seed: int,
        force: bool,
    ) -> str:
        modelo_id = item["modelo_id"]
        if modelo_id in {"asma", "epoc", "insuficiencia_respiratoria", "neumonia"}:
            raise ValueError(f"Prohibido sobrescribir modelo existente '{modelo_id}'.")

        carpeta = models_dir / modelo_id
        if (carpeta / f"modelo_{modelo_id}_v1.pkl").exists():
            raise FileExistsError(f"Existe un .pkl previo en {carpeta}; no se modificará.")

        ruta_cfg = carpeta / "configuracion.json"
        if ruta_cfg.exists() and not force:
            return _ruta_relativa_segura(carpeta)

        carpeta.mkdir(parents=True, exist_ok=True)
        fecha_iso = datetime.now(timezone.utc).isoformat()

        cfg_base = {
            "modelo_id": modelo_id,
            "enfermedad": item["nombre"],
            "codigos_cie10_confirmatorios": item["codigos_cie10_confirmatorios"],
            "codigos_excluidos": item["codigos_excluidos"],
            "regla_generacion_etiqueta": item["regla_generacion_etiqueta"],
            "fuente_diagnostico": item["fuente_diagnostico"],
            "columna_paciente": "subject_id",
            "columna_admision": "hadm_id",
            "columna_objetivo": item["columna_objetivo"],
            "variables_candidatas": item["variables_candidatas"],
            "variables_excluidas": item["variables_excluidas"],
            "pacientes_positivos_unicos": item["pacientes_positivos_unicos"],
            "pacientes_negativos_unicos": item["pacientes_negativos_unicos"],
            "cobertura_diagnostica": item["cobertura_diagnostica_pct"],
            "prevalencia": item["prevalencia_pct"],
            "porcentaje_datos_desconocidos": item["pct_desconocidos"],
            "estado": item["estado"],
            "version_modelo": "1.0.0-fase2",
            "version_dataset": VERSION_DATASET_V2,
            "hash_sha256_dataset": metadatos_dataset_v2["sha256_csv"],
            "seed": seed,
            "estrategia_futura_particion": item["particion_preliminar"].get(
                "estrategia_particion", "StratifiedGroupKFold"
            ),
            "fecha_generacion": fecha_iso,
        }
        cfg_base["hash_configuracion"] = _hash_dict_canonico(cfg_base)

        _escritura_atomica_json(ruta_cfg, cfg_base)
        _escritura_atomica_json(
            carpeta / "auditoria_datos.json",
            {
                "modelo_id": modelo_id,
                "viabilidad": item["viabilidad"],
                "desglose_viabilidad": item["desglose_viabilidad"],
                "particion_preliminar": item["particion_preliminar"],
                "casos_ambiguos": item["casos_ambiguos"],
            },
        )
        _escritura_atomica_json(
            carpeta / "definicion_objetivo.json",
            {
                "columna_objetivo": item["columna_objetivo"],
                "codigos_cie10_confirmatorios": item["codigos_cie10_confirmatorios"],
                "codigos_cie10_catalogo": item["codigos_cie10_catalogo"],
                "codigos_excluidos": item["codigos_excluidos"],
                "regla_generacion_etiqueta": item["regla_generacion_etiqueta"],
                "valores": {"1": "Positivo confirmado", "0": "Negativo con cobertura", "NA": "Desconocido"},
            },
        )
        _escritura_atomica_json(
            carpeta / "variables_permitidas.json",
            {"variables": item["variables_permitidas"]},
        )
        _escritura_atomica_json(
            carpeta / "variables_excluidas.json",
            {"variables": item["variables_excluidas"]},
        )
        _escritura_atomica_texto(
            carpeta / "README.md",
            (
                f"# Preparación Fase 2: {item['nombre']} (`{modelo_id}`)\n\n"
                f"- **Estado:** `{item['estado']}` (sin `.pkl` ni activación automática)\n"
                f"- **Columna objetivo:** `{item['columna_objetivo']}`\n"
                f"- **Pacientes positivos únicos:** {item['pacientes_positivos_unicos']}\n"
                f"- **Pacientes negativos únicos:** {item['pacientes_negativos_unicos']}\n"
                f"- **Cobertura diagnóstica:** {item['cobertura_diagnostica_pct']}%\n"
                f"- **Semilla:** `{seed}`\n"
            ),
        )
        return _ruta_relativa_segura(carpeta)


def _escribir_informes_bloqueo_fuente(
    reports_dir: Path,
    metadatos_base: dict[str, Any],
    inspeccion: dict[str, Any],
    catalogo: dict[str, Any],
    seed: int,
    min_positive_patients: int,
    top_n: int,
) -> list[str]:
    """Genera los 12 archivos en reports/fase2/ reflejando fielmente el estado BLOQUEADO_POR_FUENTE."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    fecha_gen = datetime.now(timezone.utc).isoformat()

    integracion_json = {
        "estado_general": "BLOQUEADO_POR_FUENTE",
        "fecha_generacion_utc": fecha_gen,
        "dataset_base": metadatos_base,
        "modalidad_detectada": inspeccion["modalidad"],
        "fuentes_encontradas": inspeccion["fuentes_encontradas"],
        "fuentes_faltantes": inspeccion["fuentes_faltantes"],
        "archivos_clinicos_en_repositorio": inspeccion["archivos_encontrados_en_repo"],
        "resultado_join": None,
        "nota": "No se construyó prosys_dataset_cie10_v2.csv porque faltan las fuentes diagnósticas reales.",
    }
    _escritura_atomica_json(reports_dir / "integracion_fuentes.json", integracion_json)
    pd.DataFrame(inspeccion["fuentes_faltantes"]).to_csv(
        reports_dir / "integracion_fuentes.csv", index=False, encoding="utf-8-sig"
    )

    _escritura_atomica_json(
        reports_dir / "diagnosticos_cie10_encontrados.json",
        {
            "estado_general": "BLOQUEADO_POR_FUENTE",
            "fecha_generacion_utc": fecha_gen,
            "diagnosticos_encontrados": [],
            "total_codigos_unicos": 0,
        },
    )
    pd.DataFrame(
        columns=["codigo_normalizado", "categoria_raiz", "titulo", "frecuencia_episodios", "pacientes_unicos"]
    ).to_csv(reports_dir / "diagnosticos_cie10_encontrados.csv", index=False, encoding="utf-8-sig")

    _escritura_atomica_json(
        reports_dir / "calidad_dataset_v2.json",
        {
            "estado_general": "BLOQUEADO_POR_FUENTE",
            "fecha_generacion_utc": fecha_gen,
            "dataset_v2_construido": False,
            "motivo": "No se encontraron archivos diagnósticos CIE-10 reales en el repositorio.",
        },
    )
    pd.DataFrame(columns=["columna", "tipo_dato", "pct_faltantes_total"]).to_csv(
        reports_dir / "calidad_dataset_v2.csv", index=False, encoding="utf-8-sig"
    )

    ranking_bloqueado = []
    for idx, (enf_id, spec) in enumerate(catalogo.get("enfermedades", {}).items(), start=1):
        es_ext = bool(spec.get("es_modelo_existente", False))
        ranking_bloqueado.append(
            {
                "posicion": idx,
                "modelo_id": enf_id,
                "nombre": spec["nombre"],
                "codigos_cie10_confirmatorios": [],
                "pacientes_positivos_unicos": 0,
                "pacientes_negativos_unicos": 0,
                "desconocidos_registros": 0,
                "cobertura_diagnostica_pct": 0.0,
                "prevalencia_pct": 0.0,
                "viabilidad": 0.0,
                "estado": "PRESERVADO_FASE1" if es_ext else "BLOQUEADO_POR_FUENTE",
                "viable_nuevo_modelo": False,
            }
        )

    _escritura_atomica_json(
        reports_dir / "ranking_modelos_fase2.json",
        {
            "estado_general": "BLOQUEADO_POR_FUENTE",
            "fecha_generacion_utc": fecha_gen,
            "semilla": seed,
            "min_positive_patients": min_positive_patients,
            "top_n": top_n,
            "cantidad_seleccionados": 0,
            "ids_seleccionados": [],
            "ranking": ranking_bloqueado,
        },
    )
    pd.DataFrame(ranking_bloqueado).to_csv(
        reports_dir / "ranking_modelos_fase2.csv", index=False, encoding="utf-8-sig"
    )

    _escritura_atomica_json(
        reports_dir / "cobertura_diagnostica.json",
        {
            "estado_general": "BLOQUEADO_POR_FUENTE",
            "fecha_generacion_utc": fecha_gen,
            "cobertura_visitas_pct": 0.0,
            "cobertura_pacientes_pct": 0.0,
            "fuentes_faltantes": [f["rol"] for f in inspeccion["fuentes_faltantes"]],
        },
    )
    _escritura_atomica_json(
        reports_dir / "sesgos_etiquetado.json",
        {
            "estado_general": "BLOQUEADO_POR_FUENTE",
            "fecha_generacion_utc": fecha_gen,
            "reglas_verificadas": [
                {
                    "id_regla": "bloqueo_por_ausencia_de_fuente",
                    "severidad": "critica",
                    "descripcion": "Se impidió generar etiquetas falsas o asumir negativos sin tabla diagnóstica.",
                    "filas_afectadas": 222,
                    "control_aplicado": True,
                }
            ],
        },
    )
    _escritura_atomica_json(
        reports_dir / "inconsistencias_cie10.json",
        {
            "estado_general": "BLOQUEADO_POR_FUENTE",
            "fecha_generacion_utc": fecha_gen,
            "inconsistencias": [],
            "nota": "Sin archivo de códigos CIE-10 para auditar.",
        },
    )

    resumen_md = "\n".join(
        [
            "# Resumen de Fase 2 — Integración Diagnóstica CIE-10",
            "",
            "**ESTADO GENERAL: BLOQUEADO_POR_FUENTE**",
            "",
            f"- **Fecha (UTC):** {fecha_gen}",
            f"- **Dataset base intacto:** `{metadatos_base['ruta_dataset']}` (SHA-256: `{metadatos_base['sha256']}`)",
            "- **Dataset ampliado `prosys_dataset_cie10_v2.csv`:** No construido (no existen archivos diagnósticos CIE-10 reales en el repositorio; no se simularon datos).",
            "",
            "## 1. Fuentes clínicas faltantes obligatorias y opcionales",
            "| Rol | Ruta esperada | Columnas mínimas | Requerido |",
            "|---|---|---|---|",
            *[
                f"| `{f['rol']}` | `{f['ruta_esperada']}` | `{', '.join(f['columnas_requeridas'])}` | {'Sí' if f['obligatorio'] else 'Opcional recomendado'} |"
                for f in inspeccion["fuentes_faltantes"]
            ],
            "",
            "## 2. Tabla de estado de modelos",
            "| Ranking | Modelo | CIE-10 | Pacientes positivos | Pacientes negativos | Desconocidos | Cobertura | Prevalencia | Viabilidad | Estado |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
            *[
                f"| {r['posicion']} | {r['nombre']} | N/D | 0 | 0 | 0 | 0.00% | 0.00% | 0.00 | {r['estado']} |"
                for r in ranking_bloqueado
            ],
            "",
            "## 3. Validación de privacidad",
            "- No se copiaron archivos brutos dentro de `reports/fase2/`.",
            "- El verificador automático bloquea columnas PII (`nombre`, `dni`, `telefono`, `email`, `direccion`, `mrn`, `ssn`) y excluye `subject_id`, `hadm_id` y `stay_id` de todos los resúmenes de endpoints administrativos.",
            "",
            "## 4. Siguiente paso para desbloquear la integración",
            "Coloque los archivos autorizados de MIMIC-IV / MIMIC-IV-ED (o exportación hospitalaria compatible) en `data/mimic/hosp/` y `data/mimic/ed/` y ejecute en PowerShell:",
            "```powershell",
            ".\\venv\\Scripts\\python.exe -m app.models.build_cie10_dataset `",
            "  --base-dataset app/datasets/procesados/prosys_dataset_final_v1.csv `",
            "  --diagnoses data/mimic/hosp/diagnoses_icd.csv.gz `",
            "  --dictionary data/mimic/hosp/d_icd_diagnoses.csv.gz `",
            "  --patients data/mimic/hosp/patients.csv.gz `",
            "  --admissions data/mimic/hosp/admissions.csv.gz `",
            "  --edstays data/mimic/ed/edstays.csv.gz `",
            "  --output app/datasets/procesados/prosys_dataset_cie10_v2.csv `",
            "  --reports-dir reports/fase2 `",
            "  --catalog app/modelos_bayesianos/catalogo_enfermedades_respiratorias.json `",
            "  --min-positive-patients 20 `",
            "  --top-n 10 `",
            "  --seed 42 `",
            "  --force",
            "```",
        ]
    )
    _escritura_atomica_texto(reports_dir / "resumen_fase_2.md", resumen_md + "\n")
    return [str(_ruta_relativa_segura(reports_dir / n)) for n in (
        "integracion_fuentes.json",
        "integracion_fuentes.csv",
        "diagnosticos_cie10_encontrados.json",
        "diagnosticos_cie10_encontrados.csv",
        "calidad_dataset_v2.json",
        "calidad_dataset_v2.csv",
        "ranking_modelos_fase2.json",
        "ranking_modelos_fase2.csv",
        "cobertura_diagnostica.json",
        "sesgos_etiquetado.json",
        "inconsistencias_cie10.json",
        "resumen_fase_2.md",
    )]


def _escribir_informes_fase2_completados(
    reports_dir: Path,
    metadatos_base: dict[str, Any],
    inspeccion: dict[str, Any],
    estadisticas_dx: dict[str, Any],
    resumen_join: dict[str, Any],
    etiquetas_info: dict[str, Any],
    auditoria_info: dict[str, Any],
    salidas_v2: dict[str, str],
    manifiesto: dict[str, Any],
    pii_eliminadas: list[str],
) -> list[str]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    fecha_gen = datetime.now(timezone.utc).isoformat()
    ranking = auditoria_info["ranking"]
    seleccionados = auditoria_info["seleccionados"]

    integracion_payload = {
        "estado_general": "COMPLETADO_CON_DATOS_REALES",
        "fecha_generacion_utc": fecha_gen,
        "dataset_base": metadatos_base,
        "dataset_v2": salidas_v2,
        "modalidad_detectada": inspeccion["modalidad"],
        "fuentes_encontradas": inspeccion["fuentes_encontradas"],
        "fuentes_faltantes": inspeccion["fuentes_faltantes"],
        "estadisticas_carga_diagnosticos": {
            k: v for k, v in estadisticas_dx.items() if k != "inconsistencias"
        },
        "resultado_join": resumen_join,
    }
    _escritura_atomica_json(reports_dir / "integracion_fuentes.json", integracion_payload)
    pd.DataFrame([resumen_join]).to_csv(
        reports_dir / "integracion_fuentes.csv", index=False, encoding="utf-8-sig"
    )

    diag_lista = etiquetas_info["diagnosticos_cie10_encontrados"]
    _escritura_atomica_json(
        reports_dir / "diagnosticos_cie10_encontrados.json",
        {
            "estado_general": "COMPLETADO_CON_DATOS_REALES",
            "fecha_generacion_utc": fecha_gen,
            "total_codigos_unicos": len(diag_lista),
            "diagnosticos": diag_lista,
        },
    )
    pd.DataFrame(diag_lista).to_csv(
        reports_dir / "diagnosticos_cie10_encontrados.csv", index=False, encoding="utf-8-sig"
    )

    _escritura_atomica_json(
        reports_dir / "calidad_dataset_v2.json",
        {
            "estado_general": "COMPLETADO_CON_DATOS_REALES",
            "fecha_generacion_utc": fecha_gen,
            "privacidad_columnas_pii_eliminadas": pii_eliminadas,
            "calidad_variables": auditoria_info["calidad_v2"],
        },
    )
    pd.DataFrame(auditoria_info["calidad_v2"]["columnas"]).drop(
        columns=["muestra_valores"], errors="ignore"
    ).to_csv(reports_dir / "calidad_dataset_v2.csv", index=False, encoding="utf-8-sig")

    _escritura_atomica_json(
        reports_dir / "ranking_modelos_fase2.json",
        {
            "estado_general": "COMPLETADO_CON_DATOS_REALES",
            "fecha_generacion_utc": fecha_gen,
            "cantidad_seleccionados": len(seleccionados),
            "ids_seleccionados": [s["modelo_id"] for s in seleccionados],
            "carpetas_creadas": auditoria_info["carpetas_creadas"],
            "ranking": ranking,
        },
    )
    pd.DataFrame(
        [
            {
                "ranking": r["posicion"],
                "modelo_id": r["modelo_id"],
                "nombre": r["nombre"],
                "cie10": "|".join(r["codigos_cie10_confirmatorios"]),
                "pacientes_positivos": r["pacientes_positivos_unicos"],
                "pacientes_negativos": r["pacientes_negativos_unicos"],
                "desconocidos": r["desconocidos_registros"],
                "cobertura_pct": r["cobertura_diagnostica_pct"],
                "prevalencia_pct": r["prevalencia_pct"],
                "viabilidad": r["viabilidad"],
                "estado": r["estado"],
            }
            for r in ranking
        ]
    ).to_csv(reports_dir / "ranking_modelos_fase2.csv", index=False, encoding="utf-8-sig")

    _escritura_atomica_json(
        reports_dir / "cobertura_diagnostica.json",
        {
            "estado_general": "COMPLETADO_CON_DATOS_REALES",
            "fecha_generacion_utc": fecha_gen,
            "resumen_join": resumen_join,
            "por_modelo": {
                r["modelo_id"]: {
                    "cobertura_diagnostica_pct": r["cobertura_diagnostica_pct"],
                    "desconocidos_registros": r["desconocidos_registros"],
                    "pct_desconocidos": r["pct_desconocidos"],
                }
                for r in ranking
            },
        },
    )
    _escritura_atomica_json(
        reports_dir / "sesgos_etiquetado.json",
        {
            "estado_general": "COMPLETADO_CON_DATOS_REALES",
            **etiquetas_info["sesgos_etiquetado"],
        },
    )
    _escritura_atomica_json(
        reports_dir / "inconsistencias_cie10.json",
        {
            "estado_general": "COMPLETADO_CON_DATOS_REALES",
            "fecha_generacion_utc": fecha_gen,
            "filas_icd9_separadas": estadisticas_dx["filas_icd9_separadas"],
            "filas_invalidas_descartadas": estadisticas_dx["filas_invalidas_descartadas"],
            "inconsistencias": estadisticas_dx["inconsistencias"],
        },
    )

    lineas = [
        "# Resumen de Fase 2 — Integración Diagnóstica CIE-10",
        "",
        "**ESTADO GENERAL: COMPLETADO_CON_DATOS_REALES**",
        "",
        f"- **Fecha (UTC):** {fecha_gen}",
        f"- **Modalidad detectada:** `{inspeccion['modalidad']}`",
        f"- **Dataset v2 generado:** `{salidas_v2['ruta_csv']}` (SHA-256: `{salidas_v2['sha256_csv']}`)",
        f"- **Manifiesto:** `app/datasets/procesados/{Path(salidas_v2['ruta_csv']).stem}_manifest.json`",
        f"- **Cobertura de visitas:** {resumen_join['porcentaje_cobertura_visitas']}% ({resumen_join['visitas_con_cobertura_diagnostica']} / {resumen_join['filas_despues_join']})",
        f"- **Cobertura de pacientes:** {resumen_join['porcentaje_cobertura_pacientes']}% ({resumen_join['pacientes_coincidentes']} / {resumen_join['pacientes_base_unicos']})",
        f"- **Modelos nuevos seleccionados:** {len(seleccionados)} ({', '.join(s['modelo_id'] for s in seleccionados) or 'Ninguno'})",
        "",
        "## Ranking de modelos candidatos (Fase 2)",
        "| Ranking | Modelo | CIE-10 | Pacientes positivos | Pacientes negativos | Desconocidos | Cobertura | Prevalencia | Viabilidad | Estado |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in ranking:
        cie = ", ".join(r["codigos_cie10_confirmatorios"]) or "N/D"
        lineas.append(
            f"| {r['posicion']} | {r['nombre']} | {cie} | "
            f"{r['pacientes_positivos_unicos']} | {r['pacientes_negativos_unicos']} | "
            f"{r['desconocidos_registros']} | {r['cobertura_diagnostica_pct']:.2f}% | "
            f"{r['prevalencia_pct']:.2f}% | {r['viabilidad']:.2f} | {r['estado']} |"
        )
    lineas.extend(
        [
            "",
            "## Validación de privacidad y no activación",
            f"- Columnas PII eliminadas durante la ingesta: `{pii_eliminadas or 'Ninguna'}`.",
            "- No se generaron archivos `.pkl` ni se activó ningún modelo nuevo (`ENTRENADO`/`ACTIVO`).",
        ]
    )
    _escritura_atomica_texto(reports_dir / "resumen_fase_2.md", "\n".join(lineas) + "\n")

    return [str(_ruta_relativa_segura(reports_dir / n)) for n in (
        "integracion_fuentes.json",
        "integracion_fuentes.csv",
        "diagnosticos_cie10_encontrados.json",
        "diagnosticos_cie10_encontrados.csv",
        "calidad_dataset_v2.json",
        "calidad_dataset_v2.csv",
        "ranking_modelos_fase2.json",
        "ranking_modelos_fase2.csv",
        "cobertura_diagnostica.json",
        "sesgos_etiquetado.json",
        "inconsistencias_cie10.json",
        "resumen_fase_2.md",
    )]


def ejecutar_integracion_fase2(
    base_dataset_path: Path = RUTA_DATASET_PREDETERMINADA,
    diagnoses_path: Path | None = None,
    dictionary_path: Path | None = None,
    patients_path: Path | None = None,
    admissions_path: Path | None = None,
    edstays_path: Path | None = None,
    output_path: Path = RUTA_DATASET_V2_PREDETERMINADA,
    reports_dir: Path = RUTA_REPORTES_FASE2_PREDETERMINADA,
    catalogo_path: Path = RUTA_CATALOGO_PREDETERMINADO,
    models_dir: Path = RUTA_MODELOS_PREDETERMINADA,
    chunksize: int = 50000,
    min_positive_patients: int = 20,
    top_n: int = 10,
    seed: int = 42,
    force: bool = False,
    comando_usado: str = "python -m app.models.build_cie10_dataset",
) -> dict[str, Any]:
    """
    Orquesta el pipeline completo de Fase 2. Si faltan las fuentes diagnósticas, emite
    informes de diagnóstico en estado BLOQUEADO_POR_FUENTE sin crear datos falsos.
    """
    if output_path.resolve() == base_dataset_path.resolve():
        raise ValueError("Prohibido sobrescribir el dataset base v1.")

    df_base, meta_base = cargar_dataset_auditoria(base_dataset_path)
    df_base, pii_base = ValidadorPrivacidadClinica.detectar_y_eliminar_pii(df_base)
    with open(catalogo_path, "r", encoding="utf-8") as f:
        catalogo = json.load(f)

    detector = DetectorFuenteClinica()
    inspeccion = detector.inspeccionar_fuentes(
        {
            "diagnoses": diagnoses_path,
            "dictionary": dictionary_path,
            "patients": patients_path,
            "admissions": admissions_path,
            "edstays": edstays_path,
        }
    )

    if not inspeccion["disponible"]:
        archivos_rep = _escribir_informes_bloqueo_fuente(
            reports_dir=reports_dir,
            metadatos_base=meta_base,
            inspeccion=inspeccion,
            catalogo=catalogo,
            seed=seed,
            min_positive_patients=min_positive_patients,
            top_n=top_n,
        )
        return {
            "estado_general": "BLOQUEADO_POR_FUENTE",
            "inspeccion_fuentes": inspeccion,
            "archivos_reportes": archivos_rep,
            "dataset_v2_generado": False,
        }

    # Verificar no-sobrescritura antes de procesar
    if output_path.exists() and not force:
        raise FileExistsError(
            f"El dataset de salida '{output_path}' ya existe. Usa --force para reemplazarlo."
        )

    col_paciente = detectar_columna_paciente(df_base)
    sujetos_cohorte = set(pd.to_numeric(df_base[col_paciente], errors="coerce").dropna().astype(int).tolist())

    normalizador_cie = NormalizadorCodigoCIE10(catalogo)
    cargador_dx = CargadorDiagnosticosCIE10(normalizador_cie)
    dx_res = cargador_dx.cargar_y_normalizar(
        ruta=diagnoses_path,  # type: ignore[arg-type]
        subject_ids_objetivo=sujetos_cohorte,
        chunksize=chunksize,
    )
    diccionario_titulos = CargadorDiccionarioCIE10.cargar(dictionary_path, chunksize=chunksize)

    integrador = IntegradorDiagnosticosAdmision()
    mapeo_edstays = integrador.cargar_edstays_mapeo(edstays_path, chunksize=chunksize)
    admisiones_conf = integrador.cargar_admisiones_registradas(
        admissions_path, subject_ids_objetivo=sujetos_cohorte, chunksize=chunksize
    )

    join_res = integrador.integrar(
        df_base=df_base,
        df_icd10=dx_res["df_icd10"],
        df_icd9=dx_res["df_icd9"],
        diccionario_titulos=diccionario_titulos,
        mapeo_edstays=mapeo_edstays,
        admisiones_confirmadas=admisiones_conf,
    )

    gen_etiquetas = GeneradorEtiquetasRespiratorias(normalizador_cie)
    etiquetas_res = gen_etiquetas.generar_para_cohorte(
        df_integrado=join_res["df_integrado"],
        episodios_icd10=join_res["episodios_icd10"],
    )

    df_v2, pii_extra = ValidadorPrivacidadClinica.detectar_y_eliminar_pii(
        etiquetas_res["df_etiquetado"]
    )
    pii_totales = sorted(set(pii_base + dx_res["estadisticas"]["columnas_pii_eliminadas"] + pii_extra))

    salidas_v2 = VersionadorDataset.guardar_dataset_v2(
        df=df_v2,
        ruta_csv=output_path,
        force=force,
    )

    auditor = AuditorCohorteRespiratoria()
    auditoria_info = auditor.auditar_y_preparar_seleccion(
        df_v2=df_v2,
        etiquetas_meta=etiquetas_res["etiquetas_meta"],
        catalogo=catalogo,
        metadatos_dataset_v2=salidas_v2,
        models_dir=models_dir,
        min_positive_patients=min_positive_patients,
        top_n=top_n,
        seed=seed,
        force=force,
    )

    ruta_manifiesto = output_path.parent / f"{output_path.stem}_manifest.json"
    advertencias = [
        "Dataset generado para preparación Fase 2. Casos sin cobertura diagnóstica conservan etiqueta NA.",
        "Ningún modelo nuevo ha sido entrenado ni activado en esta fase.",
    ]
    manifiesto = GeneradorManifiestoDataset.generar_y_guardar(
        ruta_manifiesto=ruta_manifiesto,
        df_v2=df_v2,
        salidas_v2=salidas_v2,
        metadatos_base=meta_base,
        inspeccion_fuentes=inspeccion,
        estadisticas_carga_dx=dx_res["estadisticas"],
        resumen_join=join_res["resumen_join"],
        etiquetas_meta=etiquetas_res["etiquetas_meta"],
        version_catalogo=str(catalogo.get("version", "1.1.0")),
        seed=seed,
        comando_usado=comando_usado,
        advertencias=advertencias,
    )

    archivos_rep = _escribir_informes_fase2_completados(
        reports_dir=reports_dir,
        metadatos_base=meta_base,
        inspeccion=inspeccion,
        estadisticas_dx=dx_res["estadisticas"],
        resumen_join=join_res["resumen_join"],
        etiquetas_info=etiquetas_res,
        auditoria_info=auditoria_info,
        salidas_v2=salidas_v2,
        manifiesto=manifiesto,
        pii_eliminadas=pii_totales,
    )

    return {
        "estado_general": "COMPLETADO_CON_DATOS_REALES",
        "dataset_v2_generado": True,
        "salidas_v2": salidas_v2,
        "ruta_manifiesto": _ruta_relativa_segura(ruta_manifiesto),
        "manifiesto": manifiesto,
        "resumen_join": join_res["resumen_join"],
        "auditoria": auditoria_info,
        "archivos_reportes": archivos_rep,
    }
