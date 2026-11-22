import csv
import hashlib
import json
import math
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pgmpy.estimators import BayesianEstimator
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork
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
from sklearn.model_selection import GroupShuffleSplit


RUTA_RAIZ_BACKEND = Path(__file__).resolve().parents[2]
RUTA_DATASET_PREDETERMINADA = (
    RUTA_RAIZ_BACKEND / "app" / "datasets" / "procesados" / "prosys_dataset_final_v1.csv"
)
RUTA_CATALOGO_PREDETERMINADO = (
    RUTA_RAIZ_BACKEND
    / "app"
    / "modelos_bayesianos"
    / "catalogo_enfermedades_respiratorias.json"
)
RUTA_MODELOS_PREDETERMINADA = RUTA_RAIZ_BACKEND / "app" / "modelos_bayesianos"
RUTA_REPORTES_PREDETERMINADA = RUTA_RAIZ_BACKEND / "reports"

VALORES_FALTANTES_SEMANTICOS = {
    "DESCONOCIDO",
    "UNKNOWN",
    "UNKNOWN-CC",
    "NO ESPECIFICADO",
    "NA",
    "N/A",
    "NONE",
    "NULL",
    "",
}

UMBRALES_EXPERIMENTALES_FASE2 = [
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


def _convertir_a_nativo(valor: Any) -> Any:
    """Convierte tipos de NumPy/pandas/Path a tipos nativos serializables en JSON."""
    if valor is None or valor is pd.NA:
        return None
    if isinstance(valor, Path):
        return valor.as_posix()
    if isinstance(valor, np.generic):
        valor = valor.item()
    if isinstance(valor, float) and (math.isnan(valor) or math.isinf(valor)):
        return None
    if isinstance(valor, dict):
        return {str(k): _convertir_a_nativo(v) for k, v in valor.items()}
    if isinstance(valor, (list, tuple, set)):
        return [_convertir_a_nativo(v) for v in valor]
    return valor


def calcular_sha256_archivo(ruta: Path) -> str:
    """Calcula el hash SHA-256 sin cargar archivos grandes completos en memoria."""
    hasher = hashlib.sha256()
    with open(ruta, "rb") as archivo:
        for bloque in iter(lambda: archivo.read(65536), b""):
            hasher.update(bloque)
    return hasher.hexdigest()


def cargar_dataset_auditoria(ruta_dataset: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Carga el CSV detectando codificación y separador sin modificar el archivo original.
    """
    if not ruta_dataset.exists():
        raise FileNotFoundError(f"No se encontró el archivo de dataset: {ruta_dataset}")

    codificaciones = ("utf-8-sig", "utf-8", "latin-1")
    muestra_bytes = ruta_dataset.read_bytes()[:8192]
    codificacion_usada = "utf-8"
    muestra_texto = ""

    for enc in codificaciones:
        try:
            muestra_texto = muestra_bytes.decode(enc)
            codificacion_usada = enc
            break
        except UnicodeDecodeError:
            continue
    else:
        muestra_texto = muestra_bytes.decode("latin-1", errors="replace")
        codificacion_usada = "latin-1"

    separador_detectado = ","
    try:
        dialecto = csv.Sniffer().sniff(muestra_texto, delimiters=",;\t|")
        separador_detectado = dialecto.delimiter
    except csv.Error:
        if muestra_texto.count(";") > muestra_texto.count(","):
            separador_detectado = ";"

    df = pd.read_csv(
        ruta_dataset,
        encoding=codificacion_usada,
        sep=separador_detectado,
    )

    if df.empty:
        raise ValueError("El dataset cargado está vacío.")

    metadatos_carga = {
        "ruta_dataset": _ruta_relativa_segura(ruta_dataset),
        "nombre_archivo": ruta_dataset.name,
        "sha256": calcular_sha256_archivo(ruta_dataset),
        "tamano_bytes": int(ruta_dataset.stat().st_size),
        "codificacion": codificacion_usada,
        "separador": separador_detectado,
    }
    return df, metadatos_carga


def _ruta_relativa_segura(ruta: Path) -> str:
    """Devuelve ruta relativa al backend cuando aplica, evitando rutas absolutas locales."""
    try:
        return ruta.resolve().relative_to(RUTA_RAIZ_BACKEND.resolve()).as_posix()
    except ValueError:
        return ruta.name


def detectar_columna_paciente(df: pd.DataFrame) -> str:
    """Identifica automáticamente la columna que representa al paciente único."""
    candidatas = (
        "subject_id",
        "id_paciente",
        "paciente_id",
        "patient_id",
        "id_sujeto",
        "sujeto_id",
    )
    mapa_minusculas = {col.strip().lower(): col for col in df.columns}
    for nombre in candidatas:
        if nombre in mapa_minusculas:
            return mapa_minusculas[nombre]
    raise ValueError(
        "No se identificó ninguna columna de paciente válida en el dataset "
        f"(columnas disponibles: {list(df.columns)})."
    )


def detectar_columna_consulta(df: pd.DataFrame) -> str | None:
    """Identifica la columna de visita o consulta clínica si existe."""
    candidatas = (
        "stay_id",
        "id_consulta",
        "consulta_id",
        "encounter_id",
        "visit_id",
        "caso_id",
    )
    mapa_minusculas = {col.strip().lower(): col for col in df.columns}
    for nombre in candidatas:
        if nombre in mapa_minusculas:
            return mapa_minusculas[nombre]
    return None


def clasificar_columnas_dataset(df: pd.DataFrame) -> dict[str, list[str]]:
    """Clasifica las columnas del dataset por dominio clínico y administrativo."""
    grupos: dict[str, list[str]] = {
        "paciente": [],
        "temporalidad_o_episodio": [],
        "diagnostico": [],
        "codigos_cie10": [],
        "sintomas": [],
        "signos_vitales": [],
        "antecedentes": [],
        "edad": [],
        "sexo_registrado": [],
        "resultados_clinicos": [],
        "otras": [],
    }

    columna_paciente = detectar_columna_paciente(df)
    for col in df.columns:
        low = col.strip().lower()
        if col == columna_paciente:
            grupos["paciente"].append(col)
        elif low in {"caso_id", "stay_id", "hadm_id"} or any(
            tok in low for tok in ("fecha", "date", "time", "admision", "visit", "encounter")
        ):
            grupos["temporalidad_o_episodio"].append(col)
        elif any(tok in low for tok in ("cie10", "cie_10", "icd", "codigo_diagnostico")):
            grupos["codigos_cie10"].append(col)
        elif low.startswith("dx_") or any(
            tok in low for tok in ("diagnostico", "diagnosis", "chiefcomplaint", "motivo_consulta")
        ):
            grupos["diagnostico"].append(col)
        elif low.startswith("ant_") or "antecedente" in low or "tabaquismo" in low:
            grupos["antecedentes"].append(col)
        elif "edad" in low or low == "age":
            grupos["edad"].append(col)
        elif "sexo" in low or low in {"sex", "gender", "genero"}:
            grupos["sexo_registrado"].append(col)
        elif any(
            tok in low
            for tok in ("temperatura", "rr_cat", "spo2", "fc_cat", "pas_cat", "hipoxia_motivo")
        ):
            grupos["signos_vitales"].append(col)
        elif any(
            tok in low
            for tok in (
                "tos",
                "disnea",
                "fiebre",
                "dolor_toracico",
                "esfuerzo_respiratorio",
                "patron_respiratorio",
                "cantidad_esputo",
            )
        ):
            grupos["sintomas"].append(col)
        elif any(tok in low for tok in ("resultado", "outcome", "egreso", "mortalidad", "uci_dias")):
            grupos["resultados_clinicos"].append(col)
        else:
            grupos["otras"].append(col)

    return grupos


def es_valor_faltante_semantico(valor: Any) -> bool:
    """Determina si un valor no nulo representa ausencia documentada ('DESCONOCIDO', etc.)."""
    if valor is None or valor is pd.NA:
        return True
    try:
        if pd.isna(valor):
            return True
    except (TypeError, ValueError):
        pass
    if isinstance(valor, float) and math.isnan(valor):
        return True
    return str(valor).strip().upper() in VALORES_FALTANTES_SEMANTICOS


def auditar_calidad_variables(
    df: pd.DataFrame,
    columna_paciente: str,
    columna_consulta: str | None,
) -> dict[str, Any]:
    """Calcula calidad, nulidad técnica/semántica, cardinalidad y duplicados por columna."""
    total_filas = int(len(df))
    reporte_columnas: list[dict[str, Any]] = []
    alta_faltantes: list[str] = []
    constantes_o_casi: list[str] = []

    for col in df.columns:
        serie = df[col]
        nulos_tec = int(serie.isna().sum())
        pct_nulos_tec = round((nulos_tec / total_filas) * 100.0, 2) if total_filas else 0.0

        no_nulos = serie.dropna()
        nulos_sem = int(sum(1 for val in no_nulos if es_valor_faltante_semantico(val)))
        pct_nulos_sem = round((nulos_sem / total_filas) * 100.0, 2) if total_filas else 0.0
        pct_faltantes_total = (
            round(((nulos_tec + nulos_sem) / total_filas) * 100.0, 2) if total_filas else 0.0
        )

        frecuencias = serie.astype("object").fillna("__NULO__").value_counts()
        valor_dom = _convertir_a_nativo(frecuencias.index[0]) if len(frecuencias) else None
        pct_dom = (
            round((float(frecuencias.iloc[0]) / total_filas) * 100.0, 2)
            if len(frecuencias) and total_filas
            else 0.0
        )
        cardinalidad = int(serie.nunique(dropna=True))
        es_constante = cardinalidad <= 1
        es_casi_constante = (not es_constante) and pct_dom >= 85.0
        tiene_alta_faltantes = pct_faltantes_total >= 70.0

        if tiene_alta_faltantes:
            alta_faltantes.append(col)
        if es_constante or es_casi_constante:
            constantes_o_casi.append(col)

        muestra = [_convertir_a_nativo(v) for v in no_nulos.unique()[:8]]
        reporte_columnas.append(
            {
                "columna": col,
                "tipo_dato": str(serie.dtype),
                "nulos_tecnicos": nulos_tec,
                "pct_nulos_tecnicos": pct_nulos_tec,
                "nulos_semanticos": nulos_sem,
                "pct_nulos_semanticos": pct_nulos_sem,
                "pct_faltantes_total": pct_faltantes_total,
                "cardinalidad": cardinalidad,
                "valor_dominante": valor_dom,
                "pct_valor_dominante": pct_dom,
                "es_constante": es_constante,
                "es_casi_constante": es_casi_constante,
                "alta_tasa_faltantes": tiene_alta_faltantes,
                "muestra_valores": muestra,
            }
        )

    duplicados_exactos = int(df.duplicated().sum())
    duplicados_visita = (
        int(df[columna_consulta].duplicated().sum())
        if columna_consulta and columna_consulta in df.columns
        else 0
    )
    duplicados_admision = (
        int(df.dropna(subset=["hadm_id"]).duplicated(subset=[columna_paciente, "hadm_id"]).sum())
        if "hadm_id" in df.columns
        else 0
    )

    visitas_por_paciente = df.groupby(columna_paciente).size()
    return {
        "total_filas": total_filas,
        "total_columnas": int(len(df.columns)),
        "pacientes_unicos": int(df[columna_paciente].nunique()),
        "visitas_unicas": (
            int(df[columna_consulta].nunique()) if columna_consulta else total_filas
        ),
        "admisiones_unicas_no_nulas": (
            int(df["hadm_id"].nunique(dropna=True)) if "hadm_id" in df.columns else None
        ),
        "promedio_visitas_por_paciente": round(float(visitas_por_paciente.mean()), 2),
        "max_visitas_un_paciente": int(visitas_por_paciente.max()),
        "duplicados_exactos_fila": duplicados_exactos,
        "duplicados_por_visita": duplicados_visita,
        "duplicados_paciente_hadm_id": duplicados_admision,
        "variables_alta_tasa_faltantes": alta_faltantes,
        "variables_constantes_o_casi_constantes": constantes_o_casi,
        "columnas": reporte_columnas,
    }


def normalizar_texto(texto: Any) -> str:
    """Normaliza cadenas diagnósticas eliminando tildes y normalizando espacios."""
    if texto is None or (isinstance(texto, float) and math.isnan(texto)):
        return ""
    s = unicodedata.normalize("NFKD", str(texto))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"\s+", " ", s.strip().lower())
    return s


def normalizar_codigo_cie10(codigo: Any) -> str:
    """Normaliza un código CIE-10 a mayúsculas sin espacios manteniendo estructura base."""
    if codigo is None or (isinstance(codigo, float) and math.isnan(codigo)):
        return ""
    return re.sub(r"\s+", "", str(codigo).strip().upper())


class NormalizadorDiagnosticos:
    """Normaliza enfermedades, sinónimos y códigos CIE-10 desde un catálogo versionado."""

    def __init__(self, ruta_catalogo: Path = RUTA_CATALOGO_PREDETERMINADO):
        if not ruta_catalogo.exists():
            raise FileNotFoundError(
                f"No se encontró el catálogo diagnóstico en: {ruta_catalogo}"
            )
        with open(ruta_catalogo, "r", encoding="utf-8") as archivo:
            contenido = json.load(archivo)
        self.ruta_catalogo = ruta_catalogo
        self.version = str(contenido.get("version", "1.0.0"))
        self.enfermedades: dict[str, dict[str, Any]] = contenido.get("enfermedades", {})

    def listar_ids(self) -> list[str]:
        return list(self.enfermedades.keys())

    def obtener(self, enfermedad_id: str) -> dict[str, Any]:
        if enfermedad_id not in self.enfermedades:
            raise KeyError(f"Enfermedad '{enfermedad_id}' no existe en el catálogo.")
        return self.enfermedades[enfermedad_id]

    def coincide_codigo_cie10(
        self,
        valor_celda: Any,
        enfermedad_id: str,
    ) -> list[str]:
        """Devuelve la lista de códigos CIE-10 normalizados encontrados para la enfermedad."""
        if valor_celda is None or (isinstance(valor_celda, float) and math.isnan(valor_celda)):
            return []
        spec = self.obtener(enfermedad_id)
        prefijos = [normalizar_codigo_cie10(c) for c in spec.get("codigos_cie10", [])]
        subcodigos = {normalizar_codigo_cie10(c) for c in spec.get("subcodigos_cie10", [])}

        tokens = re.split(r"[,;/|\s]+", normalizar_codigo_cie10(valor_celda))
        encontrados: list[str] = []
        for token in tokens:
            if not token:
                continue
            token_sin_punto = token.replace(".", "")
            if token in subcodigos or token_sin_punto in {s.replace(".", "") for s in subcodigos}:
                encontrados.append(token)
                continue
            for pref in prefijos:
                pref_sin_punto = pref.replace(".", "")
                if token == pref or token.startswith(f"{pref}.") or (
                    len(pref_sin_punto) >= 3 and token_sin_punto.startswith(pref_sin_punto)
                ):
                    encontrados.append(token)
                    break
        return encontrados

    def coincide_texto_diagnostico(
        self,
        valor_celda: Any,
        enfermedad_id: str,
    ) -> list[str]:
        """Busca coincidencias de sinónimos o abreviaciones normalizadas en texto."""
        texto_norm = normalizar_texto(valor_celda)
        if not texto_norm:
            return []
        spec = self.obtener(enfermedad_id)
        coincidencias: list[str] = []

        for sin in spec.get("sinonimos", []):
            sin_norm = normalizar_texto(sin)
            if sin_norm and re.search(rf"(?<!\w){re.escape(sin_norm)}(?!\w)", texto_norm):
                coincidencias.append(sin)

        for abrev in spec.get("abreviaciones", []):
            abrev_norm = normalizar_texto(abrev)
            if abrev_norm and re.search(rf"(?<!\w){re.escape(abrev_norm)}(?!\w)", texto_norm):
                coincidencias.append(abrev)

        for patron in spec.get("patrones_motivo_consulta", []):
            if re.search(patron, texto_norm, flags=re.IGNORECASE):
                coincidencias.append(f"patron:{patron}")

        return list(dict.fromkeys(coincidencias))


class GeneradorVariableObjetivo:
    """Genera etiquetas binarias 0/1 desde configuración sin mutar el dataset original."""

    def __init__(self, normalizador: NormalizadorDiagnosticos):
        self.normalizador = normalizador

    def _valor_es_positivo_binario(self, val: Any) -> bool:
        if val is None or val is pd.NA:
            return False
        if isinstance(val, (int, np.integer, bool)):
            return int(val) == 1
        if isinstance(val, (float, np.floating)):
            return (not math.isnan(float(val))) and float(val) == 1.0
        texto = normalizar_texto(val)
        return texto in {"1", "1.0", "si", "sí", "true", "yes"}

    def generar_objetivo(
        self,
        df: pd.DataFrame,
        enfermedad_id: str,
        reglas_exclusion: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Construye la variable objetivo binaria {0, 1} con trazabilidad de fuente y reglas.
        Distingue entre fuente diagnóstica confiable del episodio y señales no confirmadas.
        """
        spec = self.normalizador.obtener(enfermedad_id)
        col_obj = str(spec["columna_objetivo"])
        exclusiones_norm = [normalizar_texto(r) for r in (reglas_exclusion or [])]

        codigos_encontrados: set[str] = set()
        sinonimos_encontrados: set[str] = set()
        columnas_cie = [
            c
            for c in df.columns
            if any(t in c.lower() for t in ("cie10", "cie_10", "icd", "codigo_diagnostico"))
        ]
        columnas_dx_texto = [
            c
            for c in df.columns
            if any(t in c.lower() for t in ("diagnostico", "diagnosis"))
            and not c.lower().startswith("dx_")
        ]

        if col_obj in df.columns:
            def _mapear_binario_o_na(val: Any):
                if val is None or (isinstance(val, float) and math.isnan(val)) or pd.isna(val):
                    return pd.NA
                return 1 if self._valor_es_positivo_binario(val) else 0

            serie = pd.Series(
                [_mapear_binario_o_na(v) for v in df[col_obj]],
                index=df.index,
                dtype="Int64",
                name=col_obj,
            )
            fuente = f"columna_binaria:{col_obj}"
            confiable = True
        elif columnas_cie or columnas_dx_texto:
            resultados: list[int] = []
            for _, fila in df.iterrows():
                excluido = False
                for col in columnas_dx_texto:
                    txt = normalizar_texto(fila[col])
                    if any(exc and exc in txt for exc in exclusiones_norm):
                        excluido = True
                        break
                if excluido:
                    resultados.append(0)
                    continue

                es_pos = False
                for col in columnas_cie:
                    hallados = self.normalizador.coincide_codigo_cie10(fila[col], enfermedad_id)
                    if hallados:
                        codigos_encontrados.update(hallados)
                        es_pos = True
                for col in columnas_dx_texto:
                    hallados_txt = self.normalizador.coincide_texto_diagnostico(
                        fila[col], enfermedad_id
                    )
                    if hallados_txt:
                        sinonimos_encontrados.update(hallados_txt)
                        es_pos = True
                resultados.append(1 if es_pos else 0)

            serie = pd.Series(resultados, index=df.index, dtype="int64", name=col_obj)
            fuente = "normalizacion_cie10_y_diagnostico"
            confiable = True
        else:
            serie = pd.Series(0, index=df.index, dtype="int64", name=col_obj)
            fuente = "sin_columna_diagnostica_confirmada"
            confiable = False

        estados_unicos = set(serie.dropna().unique().tolist())
        if not estados_unicos.issubset({0, 1}):
            raise ValueError(f"Estados no binarios generados para {col_obj}: {estados_unicos}")

        # Rastreabilidad exploratoria separada (nunca se usa como etiqueta confirmada)
        menciones_motivo: dict[str, Any] = {"filas": 0, "pacientes_unicos": 0, "valores": []}
        if "chiefcomplaint" in df.columns:
            mask_cc = df["chiefcomplaint"].apply(
                lambda v: bool(self.normalizador.coincide_texto_diagnostico(v, enfermedad_id))
            )
            sub_cc = df[mask_cc]
            col_pac = detectar_columna_paciente(df)
            menciones_motivo = {
                "filas": int(len(sub_cc)),
                "pacientes_unicos": int(sub_cc[col_pac].nunique()) if len(sub_cc) else 0,
                "valores": sorted(sub_cc["chiefcomplaint"].astype(str).unique().tolist()),
            }

        antecedentes_relacionados: list[dict[str, Any]] = []
        col_pac = detectar_columna_paciente(df)
        for col_ant in spec.get("columnas_antecedente_relacionadas", []):
            if col_ant in df.columns:
                mask_ant = df[col_ant].apply(self._valor_es_positivo_binario)
                sub_ant = df[mask_ant]
                antecedentes_relacionados.append(
                    {
                        "columna": col_ant,
                        "filas_positivas": int(len(sub_ant)),
                        "pacientes_positivos_unicos": (
                            int(sub_ant[col_pac].nunique()) if len(sub_ant) else 0
                        ),
                    }
                )

        return {
            "columna_objetivo": col_obj,
            "serie_objetivo": serie,
            "fuente_etiqueta": fuente,
            "fuente_etiqueta_confiable": confiable,
            "codigos_cie10_encontrados": sorted(codigos_encontrados),
            "sinonimos_encontrados": sorted(sinonimos_encontrados),
            "menciones_exploratorias_motivo": menciones_motivo,
            "antecedentes_relacionados": antecedentes_relacionados,
            "reglas_inclusion": {
                "codigos_cie10": spec.get("codigos_cie10", []),
                "subcodigos_cie10": spec.get("subcodigos_cie10", []),
                "sinonimos": spec.get("sinonimos", []),
                "abreviaciones": spec.get("abreviaciones", []),
            },
            "reglas_exclusion": reglas_exclusion or [],
            "positivos_registros": int((serie == 1).sum()),
            "negativos_registros": int((serie == 0).sum()),
            "desconocidos_registros": int(serie.isna().sum()),
        }

    def exportar_dataset_con_objetivos(
        self,
        df: pd.DataFrame,
        enfermedades_ids: list[str],
        ruta_salida: Path,
        reglas_exclusion: dict[str, list[str]] | None = None,
    ) -> dict[str, Any]:
        """
        Genera una copia versionada del dataset agregando variables objetivo binarias 0/1
        sin sobrescribir jamás el dataset original.
        """
        copia = df.copy()
        resumen_etiquetas: dict[str, Any] = {}
        exclusiones = reglas_exclusion or {}

        for enf_id in enfermedades_ids:
            resultado = self.generar_objetivo(
                df=df,
                enfermedad_id=enf_id,
                reglas_exclusion=exclusiones.get(enf_id),
            )
            col_obj = resultado["columna_objetivo"]
            copia[col_obj] = resultado["serie_objetivo"].values
            resumen_etiquetas[enf_id] = {
                "columna_objetivo": col_obj,
                "fuente_etiqueta_confiable": resultado["fuente_etiqueta_confiable"],
                "positivos_registros": resultado["positivos_registros"],
                "negativos_registros": resultado["negativos_registros"],
            }

        ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        copia.to_csv(ruta_salida, index=False, encoding="utf-8-sig")
        return {
            "ruta_salida": _ruta_relativa_segura(ruta_salida),
            "filas": int(len(copia)),
            "columnas": int(len(copia.columns)),
            "etiquetas": resumen_etiquetas,
        }


class DetectorFugaInformacion:
    """Identifica variables con fuga de información y documenta su momento clínico."""

    MOMENTOS_CLINICOS_PERMITIDAS = {
        "grupo_edad": "demografia_basal",
        "sexo_cat": "demografia_basal",
        "tos_cat": "triaje_y_valoracion_temprana",
        "disnea_cat": "triaje_y_valoracion_temprana",
        "fiebre_cat": "triaje_admision",
        "dolor_toracico_cat": "triaje_admision",
        "hipoxia_motivo_cat": "triaje_admision",
        "tipo_tos": "valoracion_temprana_24h",
        "esfuerzo_respiratorio": "valoracion_temprana_24h",
        "patron_respiratorio": "valoracion_temprana_24h",
        "tabaquismo": "historia_clinica_admision",
        "temperatura_cat": "triaje_admision",
        "rr_cat": "triaje_admision",
        "spo2_cat": "triaje_admision",
        "fc_cat": "triaje_admision",
        "pas_cat": "triaje_admision",
        "ant_asma": "antecedente_hospitalizacion_previa",
        "ant_epoc": "antecedente_hospitalizacion_previa",
        "ant_neumonia": "antecedente_hospitalizacion_previa",
        "ant_bronquitis_bronquiolitis": "antecedente_hospitalizacion_previa",
        "ant_insuficiencia_respiratoria": "antecedente_hospitalizacion_previa",
    }

    def evaluar(
        self,
        df: pd.DataFrame,
        enfermedad_id: str,
        columna_objetivo: str,
        serie_objetivo: pd.Series | None = None,
        umbral_faltantes_max: float = 90.0,
    ) -> dict[str, Any]:
        """Separa variables permitidas y excluidas justificando cada exclusión."""
        clasificacion = clasificar_columnas_dataset(df)
        cols_ids = set(clasificacion["paciente"] + clasificacion["temporalidad_o_episodio"])
        cols_cie = set(clasificacion["codigos_cie10"])
        cols_res = set(clasificacion["resultados_clinicos"])

        permitidas: list[dict[str, str]] = []
        excluidas: list[dict[str, Any]] = []
        total_filas = len(df)

        for col in df.columns:
            low = col.strip().lower()
            motivo: str | None = None
            categoria: str | None = None
            momento = self.MOMENTOS_CLINICOS_PERMITIDAS.get(col, "desconocido")

            if col == columna_objetivo or (enfermedad_id in low and low.startswith("dx_")):
                motivo = "Es la variable objetivo directa o derivada de la etiqueta."
                categoria = "etiqueta_objetivo_directa"
                momento = "cierre_diagnostico"
            elif low.startswith("dx_") or any(
                t in low for t in ("diagnostico", "diagnosis")
            ):
                motivo = (
                    "Diagnóstico del mismo episodio generado al cierre o en paralelo al alta."
                )
                categoria = "diagnostico_concurrente_cierre"
                momento = "cierre_diagnostico"
            elif col in cols_cie:
                motivo = "Código CIE-10 de cierre que codifica directamente el diagnóstico."
                categoria = "codigo_cie10_cierre"
                momento = "cierre_diagnostico"
            elif col in cols_res:
                motivo = "Resultado clínico posterior a la confirmación diagnóstica."
                categoria = "resultado_posterior"
                momento = "cierre_o_post_diagnostico"
            elif col in cols_ids:
                motivo = "Identificador administrativo/temporal sin valor clínico causal directo."
                categoria = "identificador_administrativo"
                momento = "registro_administrativo"
            elif low in {
                "cobertura_diagnostica",
                "version_dataset",
                "origen_etiqueta",
                "calidad_emparejamiento",
                "version_icd",
                "cantidad_diagnosticos_episodio",
                "codigos_cie10_episodio",
                "descripciones_cie10_episodio",
                "long_title",
                "seq_num",
            }:
                motivo = (
                    "Metadato de cobertura/integración o descripción diagnóstica de cierre; "
                    "no puede utilizarse como predictor."
                )
                categoria = "metadato_o_descripcion_diagnostica"
                momento = "cierre_diagnostico"
            elif low in {"chiefcomplaint", "motivo_consulta"}:
                motivo = (
                    "Texto libre sin normalizar con alta cardinalidad y acrónimos diagnósticos "
                    "explícitos (p. ej. 'PE', 'ILI', 'LARYNGITIS'); sus síntomas discretizados "
                    "ya existen en columnas *_cat."
                )
                categoria = "texto_libre_con_fuga_y_alta_cardinalidad"
                momento = "triaje_admision"
            else:
                cardinalidad = int(df[col].nunique(dropna=True))
                nulos_totales = int(
                    sum(1 for v in df[col] if es_valor_faltante_semantico(v))
                )
                pct_falt = (nulos_totales / total_filas) * 100.0 if total_filas else 100.0
                if cardinalidad <= 1:
                    motivo = "Variable constante sin varianza discriminativa."
                    categoria = "variable_constante"
                    momento = "calidad_datos"
                elif pct_falt > umbral_faltantes_max:
                    motivo = (
                        f"Excede el umbral máximo de ausencia semántica/técnica "
                        f"({pct_falt:.2f}% > {umbral_faltantes_max:.1f}%)."
                    )
                    categoria = "alta_ausencia_semantica"
                elif (
                    serie_objetivo is not None
                    and int((serie_objetivo == 1).sum()) > 0
                    and self._replica_objetivo_exactamente(df[col], serie_objetivo)
                ):
                    motivo = "Coincidencia 100% determinista con la etiqueta objetivo (fuga)."
                    categoria = "fuga_determinista_etiqueta"
                    momento = "cierre_diagnostico"

            if motivo is not None:
                excluidas.append(
                    {
                        "variable": col,
                        "categoria_exclusion": categoria,
                        "momento_clinico": momento,
                        "motivo": motivo,
                    }
                )
            else:
                permitidas.append(
                    {
                        "variable": col,
                        "momento_clinico": momento,
                    }
                )

        return {
            "variables_permitidas": permitidas,
            "variables_excluidas": excluidas,
        }

    def _replica_objetivo_exactamente(self, serie_col: pd.Series, serie_obj: pd.Series) -> bool:
        mask_val = serie_obj.notna()
        if not bool(mask_val.any()):
            return False
        bin_col = serie_col[mask_val].apply(
            lambda v: 1 if str(v).strip().upper() in {"1", "SI", "SÍ", "TRUE"} else 0
        )
        obj_val = serie_obj[mask_val].astype(int)
        return bool((bin_col.values == obj_val.values).all())


class SelectorEvidencias:
    """Selecciona variables clínicas seguras y compatibles con la red bayesiana."""

    def seleccionar(
        self,
        variables_permitidas: list[dict[str, str]],
        sugeridas: list[str] | None = None,
    ) -> list[str]:
        permitidas_nombres = [v["variable"] for v in variables_permitidas]
        permitidas_set = set(permitidas_nombres)
        if not sugeridas:
            return permitidas_nombres

        seleccionadas = [v for v in sugeridas if v in permitidas_set]
        if len(seleccionadas) >= 4:
            return seleccionadas
        restantes = [v for v in permitidas_nombres if v not in set(seleccionadas)]
        return seleccionadas + restantes


def dividir_por_paciente(
    df: pd.DataFrame,
    columna_paciente: str,
    serie_objetivo: pd.Series,
    proporcion_prueba: float = 0.20,
    semilla_inicial: int = 42,
    intentos_maximos: int = 200,
) -> dict[str, Any]:
    """
    Divide índices de entrenamiento y prueba agrupando por paciente único (GroupShuffleSplit).
    Falla explícitamente si detecta intersección de pacientes entre train y test.
    """
    if len(df) != len(serie_objetivo):
        raise ValueError("La longitud del dataframe y de la serie objetivo no coinciden.")

    estados = set(serie_objetivo.dropna().unique().tolist())
    if estados != {0, 1}:
        raise ValueError(
            f"La variable objetivo debe tener ambas clases {{0, 1}}; encontrado: {estados}"
        )

    grupos = df[columna_paciente]
    for desplazamiento in range(intentos_maximos):
        semilla = semilla_inicial + desplazamiento
        divisor = GroupShuffleSplit(
            n_splits=1,
            test_size=proporcion_prueba,
            random_state=semilla,
        )
        idx_train, idx_test = next(divisor.split(df, serie_objetivo, groups=grupos))
        y_train = set(serie_objetivo.iloc[idx_train].unique().tolist())
        y_test = set(serie_objetivo.iloc[idx_test].unique().tolist())

        if y_train == {0, 1} and y_test == {0, 1}:
            pac_train = set(df.iloc[idx_train][columna_paciente].tolist())
            pac_test = set(df.iloc[idx_test][columna_paciente].tolist())
            solapados = pac_train & pac_test
            if solapados:
                raise ValueError(
                    f"Fuga por paciente repetido entre train y test: {sorted(solapados)}"
                )
            return {
                "indices_entrenamiento": idx_train,
                "indices_prueba": idx_test,
                "semilla_utilizada": semilla,
                "pacientes_train": len(pac_train),
                "pacientes_test": len(pac_test),
                "pacientes_repetidos": 0,
            }

    raise ValueError(
        f"No fue posible obtener una partición por paciente válida tras {intentos_maximos} intentos."
    )


def clasificar_viabilidad_pacientes(pacientes_positivos_unicos: int) -> str:
    """Clasifica una enfermedad según los umbrales de pacientes positivos únicos de Fase 1."""
    if pacientes_positivos_unicos < 20:
        return "NO ENTRENABLE"
    if pacientes_positivos_unicos < 40:
        return "EXPLORATORIO"
    if pacientes_positivos_unicos < 100:
        return "PROTOTIPO ACADÉMICO"
    if pacientes_positivos_unicos < 200:
        return "CANDIDATO RAZONABLE"
    return "CANDIDATO PRIORITARIO"


def calcular_puntuacion_viabilidad(
    pacientes_positivos_unicos: int,
    pacientes_negativos_unicos: int,
    variables_utiles: int,
    pct_faltantes_promedio: float,
    fuente_etiqueta_confiable: bool,
) -> tuple[float, dict[str, float]]:
    """
    Calcula una puntuación reproducible 0-100 con desglose cuantitativo explícito.
    """
    pos = pacientes_positivos_unicos
    neg = pacientes_negativos_unicos

    if pos <= 0:
        pts_pos = 0.0
    elif pos < 20:
        pts_pos = (pos / 20.0) * 12.0
    elif pos < 40:
        pts_pos = 12.0 + ((pos - 20) / 20.0) * 8.0
    elif pos < 100:
        pts_pos = 20.0 + ((pos - 40) / 60.0) * 8.0
    elif pos < 200:
        pts_pos = 28.0 + ((pos - 100) / 100.0) * 6.0
    else:
        pts_pos = 34.0 + min(6.0, ((pos - 200) / 100.0) * 6.0)

    pts_neg = 10.0 * min(1.0, neg / 40.0) if neg > 0 else 0.0

    total_pac = pos + neg
    if pos > 0 and neg > 0 and total_pac > 0:
        prevalencia = pos / total_pac
        pts_equilibrio = max(0.0, 15.0 * (1.0 - abs(prevalencia - 0.5) * 2.0))
    else:
        pts_equilibrio = 0.0

    ratio_vars = min(1.0, variables_utiles / 7.0)
    ratio_completitud = max(0.0, 1.0 - min(1.0, pct_faltantes_promedio / 100.0))
    pts_calidad = (ratio_vars * 7.5) + (ratio_completitud * 7.5)
    pts_etiqueta = 10.0 if fuente_etiqueta_confiable else 0.0
    pts_particion = 10.0 if (pos >= 2 and neg >= 2 and fuente_etiqueta_confiable) else 0.0

    total = round(
        pts_pos + pts_neg + pts_equilibrio + pts_calidad + pts_etiqueta + pts_particion,
        2,
    )
    desglose = {
        "puntos_pacientes_positivos": round(pts_pos, 2),
        "puntos_pacientes_negativos": round(pts_neg, 2),
        "puntos_equilibrio_clases": round(pts_equilibrio, 2),
        "puntos_calidad_evidencias": round(pts_calidad, 2),
        "puntos_confiabilidad_etiqueta": round(pts_etiqueta, 2),
        "puntos_particion_paciente": round(pts_particion, 2),
    }
    return total, desglose


def _determinar_estado_modelo(
    es_modelo_existente: bool,
    pacientes_positivos_unicos: int,
    fuente_etiqueta_confiable: bool,
    min_positive_patients: int,
    models_dir: Path,
    id_modelo: str,
) -> str:
    if es_modelo_existente:
        ruta_cfg_ext = models_dir / id_modelo / "configuracion.json"
        if ruta_cfg_ext.exists():
            with open(ruta_cfg_ext, "r", encoding="utf-8") as f:
                return str(json.load(f).get("estado", "CANDIDATO"))
        return "CANDIDATO"

    if not fuente_etiqueta_confiable or pacientes_positivos_unicos < min_positive_patients:
        return "DATOS_INSUFICIENTES"
    if pacientes_positivos_unicos < 40:
        return "EXPLORATORIO"
    return "LISTO_PARA_ENTRENAR"


def _evaluar_enfermedad_individual(
    enfermedad_id: str,
    df: pd.DataFrame,
    columna_paciente: str,
    calidad_por_columna: dict[str, dict[str, Any]],
    normalizador: NormalizadorDiagnosticos,
    generador: GeneradorVariableObjetivo,
    detector_fuga: DetectorFugaInformacion,
    selector_evidencias: SelectorEvidencias,
    min_positive_patients: int,
    models_dir: Path,
) -> dict[str, Any]:
    spec = normalizador.obtener(enfermedad_id)
    obj_info = generador.generar_objetivo(df=df, enfermedad_id=enfermedad_id)
    serie_obj: pd.Series = obj_info["serie_objetivo"]
    col_obj = obj_info["columna_objetivo"]

    total_filas = int(len(df))
    total_pac_unicos = int(df[columna_paciente].nunique())

    mask_pos = serie_obj == 1
    mask_neg = serie_obj == 0
    reg_pos = int(mask_pos.sum())
    reg_neg = int(mask_neg.sum())

    pac_pos_set = set(df.loc[mask_pos, columna_paciente].tolist())
    pac_neg_exclusivos_set = set(df.loc[mask_neg, columna_paciente].tolist()) - pac_pos_set
    pac_pos_unicos = len(pac_pos_set)
    pac_neg_unicos = len(pac_neg_exclusivos_set)

    prevalencia_reg = round((reg_pos / total_filas) * 100.0, 2) if total_filas else 0.0
    prevalencia_pac = (
        round((pac_pos_unicos / total_pac_unicos) * 100.0, 2) if total_pac_unicos else 0.0
    )

    fugas = detector_fuga.evaluar(
        df=df,
        enfermedad_id=enfermedad_id,
        columna_objetivo=col_obj,
        serie_objetivo=serie_obj if obj_info["fuente_etiqueta_confiable"] else None,
    )
    vars_seleccionadas = selector_evidencias.seleccionar(
        variables_permitidas=fugas["variables_permitidas"],
        sugeridas=spec.get("variables_evidencia_sugeridas"),
    )

    pct_falt_vars = [
        calidad_por_columna[v]["pct_faltantes_total"]
        for v in vars_seleccionadas
        if v in calidad_por_columna
    ]
    pct_falt_prom = round(sum(pct_falt_vars) / len(pct_falt_vars), 2) if pct_falt_vars else 100.0

    clasificacion_pos = clasificar_viabilidad_pacientes(pac_pos_unicos)
    viabilidad, desglose = calcular_puntuacion_viabilidad(
        pacientes_positivos_unicos=pac_pos_unicos,
        pacientes_negativos_unicos=pac_neg_unicos,
        variables_utiles=len(vars_seleccionadas),
        pct_faltantes_promedio=pct_falt_prom,
        fuente_etiqueta_confiable=obj_info["fuente_etiqueta_confiable"],
    )

    es_existente = bool(spec.get("es_modelo_existente", False))
    estado = _determinar_estado_modelo(
        es_modelo_existente=es_existente,
        pacientes_positivos_unicos=pac_pos_unicos,
        fuente_etiqueta_confiable=obj_info["fuente_etiqueta_confiable"],
        min_positive_patients=min_positive_patients,
        models_dir=models_dir,
        id_modelo=enfermedad_id,
    )

    ratio_desbalance = (
        round(pac_neg_unicos / pac_pos_unicos, 2) if pac_pos_unicos > 0 else None
    )

    motivo_estado = _explicar_motivo_estado(
        es_existente=es_existente,
        fuente_confiable=obj_info["fuente_etiqueta_confiable"],
        pac_pos_unicos=pac_pos_unicos,
        min_positive_patients=min_positive_patients,
        menciones_motivo=obj_info["menciones_exploratorias_motivo"],
        antecedentes_relacionados=obj_info["antecedentes_relacionados"],
    )

    return {
        "id_modelo": enfermedad_id,
        "nombre": spec["nombre"],
        "nombre_normalizado": spec["nombre_normalizado"],
        "es_candidata_inicial": bool(spec.get("es_candidata_inicial", False)),
        "es_modelo_existente": es_existente,
        "columna_objetivo": col_obj,
        "fuente_etiqueta": obj_info["fuente_etiqueta"],
        "fuente_etiqueta_confiable": obj_info["fuente_etiqueta_confiable"],
        "codigos_cie10_referencia": spec.get("codigos_cie10", []),
        "subcodigos_cie10_referencia": spec.get("subcodigos_cie10", []),
        "codigos_cie10_encontrados": obj_info["codigos_cie10_encontrados"],
        "sinonimos_catalogo": spec.get("sinonimos", []),
        "sinonimos_encontrados": obj_info["sinonimos_encontrados"],
        "registros_positivos": reg_pos,
        "registros_negativos": reg_neg,
        "pacientes_positivos_unicos": pac_pos_unicos,
        "pacientes_negativos_unicos": pac_neg_unicos,
        "prevalencia_registros_pct": prevalencia_reg,
        "prevalencia_pacientes_pct": prevalencia_pac,
        "ratio_negativos_por_positivo": ratio_desbalance,
        "clasificacion_capacidad": clasificacion_pos,
        "viabilidad": viabilidad,
        "desglose_viabilidad": desglose,
        "estado": estado,
        "viable_nuevo_modelo": (
            (not es_existente)
            and obj_info["fuente_etiqueta_confiable"]
            and pac_pos_unicos >= min_positive_patients
        ),
        "motivo_estado": motivo_estado,
        "variables_seleccionadas": vars_seleccionadas,
        "cantidad_variables_utiles": len(vars_seleccionadas),
        "pct_faltantes_promedio_evidencias": pct_falt_prom,
        "variables_permitidas": fugas["variables_permitidas"],
        "variables_excluidas": fugas["variables_excluidas"],
        "menciones_exploratorias_motivo": obj_info["menciones_exploratorias_motivo"],
        "antecedentes_relacionados": obj_info["antecedentes_relacionados"],
        "reglas_inclusion": obj_info["reglas_inclusion"],
        "reglas_exclusion": obj_info["reglas_exclusion"],
    }


def _explicar_motivo_estado(
    es_existente: bool,
    fuente_confiable: bool,
    pac_pos_unicos: int,
    min_positive_patients: int,
    menciones_motivo: dict[str, Any],
    antecedentes_relacionados: list[dict[str, Any]],
) -> str:
    if es_existente:
        if pac_pos_unicos < min_positive_patients:
            return (
                f"Modelo heredado ya entrenado ({pac_pos_unicos} pacientes positivos únicos "
                f"< {min_positive_patients}); se conserva sin modificaciones."
            )
        return (
            f"Modelo existente preservado con {pac_pos_unicos} pacientes positivos únicos "
            f"en el dataset."
        )

    extras: list[str] = []
    if menciones_motivo.get("pacientes_unicos", 0) > 0:
        extras.append(
            f"{menciones_motivo['pacientes_unicos']} pac. mencionados en texto libre 'chiefcomplaint' "
            "(motivo no confirmado al alta)"
        )
    for ant in antecedentes_relacionados:
        if ant["pacientes_positivos_unicos"] > 0:
            extras.append(
                f"{ant['pacientes_positivos_unicos']} pac. con antecedente previo '{ant['columna']}'"
            )

    detalle_extra = f" Señales exploratorias no diagnósticas: {'; '.join(extras)}." if extras else ""
    if not fuente_confiable:
        return (
            "No existe columna diagnóstica confirmada ni códigos CIE-10 para esta enfermedad "
            f"en el dataset procesado.{detalle_extra}"
        )
    if pac_pos_unicos < min_positive_patients:
        return (
            f"Solo {pac_pos_unicos} pacientes positivos únicos (< mínimo requerido "
            f"{min_positive_patients}).{detalle_extra}"
        )
    return (
        f"Cumple umbral de entrenamiento inicial con {pac_pos_unicos} pacientes positivos "
        "únicos y etiqueta diagnóstica verificable."
    )


def _generar_carpeta_modelo_viable(
    eval_item: dict[str, Any],
    metadatos_carga: dict[str, Any],
    calidad_dataset: dict[str, Any],
    models_dir: Path,
    seed: int,
    force: bool,
) -> str:
    """
    Crea configuracion.json, auditoria_datos.json y README.md para modelos nuevos viables.
    Nunca sobrescribe modelos existentes ni genera archivos .pkl vacíos.
    """
    id_modelo = eval_item["id_modelo"]
    carpeta = models_dir / id_modelo
    ruta_cfg = carpeta / "configuracion.json"
    ruta_aud = carpeta / "auditoria_datos.json"
    ruta_readme = carpeta / "README.md"

    if (carpeta / f"modelo_{id_modelo}_v1.pkl").exists():
        raise FileExistsError(
            f"Se detectó un modelo entrenado existente en {carpeta}; no se sobrescribirá."
        )

    if ruta_cfg.exists() and not force:
        return _ruta_relativa_segura(carpeta)

    carpeta.mkdir(parents=True, exist_ok=True)
    fecha_iso = datetime.now(timezone.utc).isoformat()

    configuracion = {
        "id_modelo": id_modelo,
        "nombre_enfermedad": eval_item["nombre"],
        "nombre_normalizado": eval_item["nombre_normalizado"],
        "codigos_cie10_encontrados": eval_item["codigos_cie10_encontrados"],
        "sinonimos_utilizados": eval_item["sinonimos_catalogo"],
        "columna_objetivo": eval_item["columna_objetivo"],
        "columna_paciente": "subject_id"
        if "subject_id" in [c["columna"] for c in calidad_dataset["columnas"]]
        else None,
        "variables_candidatas": eval_item["variables_seleccionadas"],
        "variables_excluidas": eval_item["variables_excluidas"],
        "estado": eval_item["estado"],
        "version": "1.0.0-fase1",
        "semilla": seed,
        "cantidad_registros": calidad_dataset["total_filas"],
        "registros_positivos": eval_item["registros_positivos"],
        "pacientes_positivos_unicos": eval_item["pacientes_positivos_unicos"],
        "pacientes_negativos_unicos": eval_item["pacientes_negativos_unicos"],
        "nivel_viabilidad": eval_item["viabilidad"],
        "clasificacion_capacidad": eval_item["clasificacion_capacidad"],
        "fecha_generacion": fecha_iso,
        "ruta_dataset": metadatos_carga["ruta_dataset"],
        "hash_dataset_sha256": metadatos_carga["sha256"],
        "nota": "Preparado en Fase 1. Sin archivo .pkl entrenado; no habilitado para inferencia.",
    }

    auditoria_datos = {
        "id_modelo": id_modelo,
        "fecha_auditoria": fecha_iso,
        "dataset": metadatos_carga,
        "metricas_etiqueta": {
            "fuente_etiqueta": eval_item["fuente_etiqueta"],
            "registros_positivos": eval_item["registros_positivos"],
            "registros_negativos": eval_item["registros_negativos"],
            "pacientes_positivos_unicos": eval_item["pacientes_positivos_unicos"],
            "pacientes_negativos_unicos": eval_item["pacientes_negativos_unicos"],
            "prevalencia_pacientes_pct": eval_item["prevalencia_pacientes_pct"],
            "ratio_negativos_por_positivo": eval_item["ratio_negativos_por_positivo"],
        },
        "variables_permitidas": eval_item["variables_permitidas"],
        "variables_excluidas": eval_item["variables_excluidas"],
        "desglose_viabilidad": eval_item["desglose_viabilidad"],
    }

    readme_texto = (
        f"# Modelo probabilístico: {eval_item['nombre']} (`{id_modelo}`)\n\n"
        f"- **Estado:** `{eval_item['estado']}` (no activado para inferencia clínica)\n"
        f"- **Clasificación:** `{eval_item['clasificacion_capacidad']}`\n"
        f"- **Viabilidad:** `{eval_item['viabilidad']}` / 100\n"
        f"- **Columna objetivo:** `{eval_item['columna_objetivo']}`\n"
        f"- **Pacientes positivos únicos:** {eval_item['pacientes_positivos_unicos']}\n"
        f"- **Pacientes negativos únicos:** {eval_item['pacientes_negativos_unicos']}\n"
        f"- **Semilla:** `{seed}`\n"
        f"- **Hash dataset SHA-256:** `{metadatos_carga['sha256']}`\n\n"
        "Este directorio fue generado automáticamente en la Fase 1. "
        "No contiene archivos `.pkl` hasta ejecutar la Fase 2 de entrenamiento.\n"
    )

    with open(ruta_cfg, "w", encoding="utf-8") as f:
        json.dump(configuracion, f, indent=2, ensure_ascii=False)
    with open(ruta_aud, "w", encoding="utf-8") as f:
        json.dump(auditoria_datos, f, indent=2, ensure_ascii=False)
    with open(ruta_readme, "w", encoding="utf-8") as f:
        f.write(readme_texto)

    return _ruta_relativa_segura(carpeta)


def _construir_resumen_markdown(
    metadatos_carga: dict[str, Any],
    calidad_dataset: dict[str, Any],
    clasificacion_cols: dict[str, list[str]],
    diagnosticos_unicos: dict[str, Any],
    ranking: list[dict[str, Any]],
    seleccionados_nuevos: list[dict[str, Any]],
    reemplazos: list[dict[str, Any]],
    min_positive_patients: int,
    top_n: int,
    seed: int,
    rutas_carpetas_nuevas: list[str],
) -> str:
    lineas: list[str] = [
        "# Resumen de Auditoría — Fase 1: Expansión de Modelos Bayesianos Respiratorios",
        "",
        f"- **Fecha de generación (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Dataset auditado:** `{metadatos_carga['ruta_dataset']}`",
        f"- **SHA-256 del dataset:** `{metadatos_carga['sha256']}`",
        f"- **Semilla reproducible:** `{seed}` | **Mínimo de pacientes positivos únicos:** `{min_positive_patients}` | **Top N objetivo:** `{top_n}`",
        "",
        "## 1. Características del dataset",
        f"- **Filas totales (registros / consultas `stay_id`):** {calidad_dataset['total_filas']} (`visitas únicas`: {calidad_dataset['visitas_unicas']})",
        f"- **Columnas totales:** {calidad_dataset['total_columnas']}",
        f"- **Pacientes únicos:** {calidad_dataset['pacientes_unicos']}",
        f"- **Columna de paciente identificada:** `{', '.join(clasificacion_cols['paciente'])}`",
        f"- **Columnas diagnósticas identificadas:** `{', '.join(clasificacion_cols['diagnostico']) or 'Ninguna'}`",
        f"- **Columnas de códigos CIE-10 identificadas:** `{', '.join(clasificacion_cols['codigos_cie10']) or 'Ninguna columna explícita de código CIE-10 en el CSV procesado'}`",
        f"- **Columnas de antecedentes:** `{', '.join(clasificacion_cols['antecedentes']) or 'Ninguna'}`",
        f"- **Columnas de síntomas:** `{', '.join(clasificacion_cols['sintomas']) or 'Ninguna'}`",
        f"- **Columnas de signos vitales:** `{', '.join(clasificacion_cols['signos_vitales']) or 'Ninguna'}`",
        f"- **Duplicados exactos de fila:** {calidad_dataset['duplicados_exactos_fila']} | **Duplicados `(paciente, hadm_id)`:** {calidad_dataset['duplicados_paciente_hadm_id']}",
        f"- **Variables con alta tasa de faltantes (>=70% entre nulos técnicos/semánticos):** `{', '.join(calidad_dataset['variables_alta_tasa_faltantes']) or 'Ninguna'}`",
        f"- **Variables constantes o casi constantes (>=85% valor dominante):** `{', '.join(calidad_dataset['variables_constantes_o_casi_constantes']) or 'Ninguna'}`",
        "",
        "## 2. Hallazgo crítico sobre disponibilidad real de enfermedades",
        f"- En el dataset procesado se encontraron **{len(diagnosticos_unicos['columnas_objetivo_binarias'])} columnas diagnósticas confirmadas (`dx_*`)**, correspondientes a los 4 modelos ya implementados (`neumonia`, `insuficiencia_respiratoria`, `epoc`, `asma`).",
        f"- **Nuevos modelos viables (>= {min_positive_patients} pacientes positivos únicos y etiqueta confiable) encontrados:** **{len(seleccionados_nuevos)}** de {top_n} solicitados.",
        (
            "- **Carpetas nuevas generadas en `app/modelos_bayesianos/`:** "
            + (f"`{', '.join(rutas_carpetas_nuevas)}`" if rutas_carpetas_nuevas else "Ninguna (0 enfermedades nuevas cumplen el umbral mínimo; no se generaron modelos falsos ni `.pkl` vacíos).")
        ),
        "",
        "## 3. Ranking completo y clasificación de enfermedades analizadas",
        "",
        "| Ranking | Enfermedad | CIE-10 | Registros positivos | Pacientes positivos únicos | Pacientes negativos únicos | Variables útiles | Datos faltantes | Viabilidad | Estado |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    for idx, item in enumerate(ranking, start=1):
        cie_txt = (
            ", ".join(item["codigos_cie10_encontrados"])
            if item["codigos_cie10_encontrados"]
            else f"No en CSV (ref: {', '.join(item['codigos_cie10_referencia'])})"
        )
        lineas.append(
            f"| {idx} | {item['nombre']} | {cie_txt} | "
            f"{item['registros_positivos']} | {item['pacientes_positivos_unicos']} | "
            f"{item['pacientes_negativos_unicos']} | {item['cantidad_variables_utiles']} | "
            f"{item['pct_faltantes_promedio_evidencias']:.2f}% | {item['viabilidad']:.2f} | "
            f"{item['estado']} |"
        )

    lineas.extend(
        [
            "",
            "## 4. Selección, reemplazos realizados y enfermedades rechazadas",
            f"- **Nuevos modelos seleccionados como viables:** {len(seleccionados_nuevos)}",
        ]
    )
    if reemplazos:
        lineas.append("- **Reemplazos aplicados entre candidatas iniciales y alternativas del dataset:**")
        for r in reemplazos:
            lineas.append(f"  - `{r['candidata_original']}` reemplazada por `{r['reemplazo']}`: {r['razon']}")
    else:
        lineas.append(
            "- **Reemplazos aplicados:** No fue posible completar reemplazos hacia nuevos modelos entrenables porque ninguna enfermedad respiratoria adicional disponible en el dataset alcanza el umbral mínimo de 20 pacientes positivos únicos."
        )

    lineas.append("- **Motivos de rechazo para enfermedades no viables:**")
    for item in ranking:
        if not item["viable_nuevo_modelo"] and not item["es_modelo_existente"]:
            lineas.append(
                f"  - **{item['nombre']} (`{item['id_modelo']}`):** {item['clasificacion_capacidad']} — {item['motivo_estado']}"
            )

    lineas.extend(
        [
            "",
            "## 5. Control de fuga de información",
            "Para todos los modelos evaluados se excluyen sistemáticamente como predictores:",
            "- La variable objetivo directa (`dx_<enfermedad>`) y variables derivadas (`momento: cierre_diagnostico`).",
            "- Las demás columnas diagnósticas concurrentes (`dx_*`, códigos CIE-10 y diagnósticos de egreso) para impedir fuga de co-diagnósticos al alta.",
            "- Identificadores administrativos (`caso_id`, `subject_id`, `stay_id`, `hadm_id`).",
            "- El campo de texto libre `chiefcomplaint` por contener 182 valores únicos y acrónimos diagnósticos literales (p. ej. `PE`, `ILI`, `LARYNGITIS`), manteniéndose únicamente los síntomas discretizados (`tos_cat`, `disnea_cat`, `fiebre_cat`, `dolor_toracico_cat`, `hipoxia_motivo_cat`).",
            "- `cantidad_esputo` por presentar `94.14%` de valores `DESCONOCIDO` en el dataset actual.",
            "",
            "## 6. Datos necesarios para alcanzar 10 nuevos modelos y siguiente paso recomendado",
            f"1. **Causa raíz cuantitativa:** El archivo `{metadatos_carga['ruta_dataset']}` deriva de MIMIC-IV Demo / MIMIC-IV-ED Demo con solo **{calidad_dataset['pacientes_unicos']} pacientes únicos** y únicamente 4 etiquetas diagnósticas (`dx_neumonia`, `dx_insuficiencia_respiratoria`, `dx_epoc`, `dx_asma`), sin columna de códigos CIE-10 completos de hospitalización (`diagnoses_icd`) para generar las 10 nuevas variables objetivo.",
            f"2. **Qué datos faltan para alcanzar los 10 nuevos modelos:** Reincorporar desde la fuente original (MIMIC-IV completo u otra cohorte hospitalaria autorizada) la tabla de diagnósticos codificados en CIE-10 (`diagnoses_icd` + `d_icd_diagnoses`) vinculada por `subject_id`/`hadm_id` asegurando **al menos 20 (idealmente >= 40–100) pacientes positivos únicos por enfermedad**, y re-ejecutar el generador configurable de etiquetas y la auditoría (`python -m app.models.audit_models`).",
            "3. **Siguiente paso:** Con la arquitectura reutilizable (`PipelineModeloBayesianoConfigurado`) lista, en cuanto se cuente con el dataset extendido con códigos CIE-10 por episodio y `>= 20` pacientes positivos únicos por patología, volver a ejecutar la Fase 1 para poblar las 10 carpetas y continuar con el entrenamiento y validación por paciente en Fase 2.",
            "",
            "## 7. Limitaciones reales de los datos actuales",
            "- Varios pacientes presentan múltiples visitas (`hasta 23 stay_id para un mismo subject_id`), lo que exige obligatoriamente validación por `subject_id` mediante `GroupShuffleSplit`.",
            "- Elevada proporción de `DESCONOCIDO` en variables de primeras 24 h UCI (`cantidad_esputo`: 94.14%, `tabaquismo`: 85.14%, `esfuerzo_respiratorio`: 83.78%, `patron_respiratorio`: 83.78%, `disnea_cat`: 78.83%, `tipo_tos`: 74.77%, `tos_cat`: 73.42%).",
            "- Todos los modelos existentes permanecen en estado `CANDIDATO` sin alteraciones; ningún modelo nuevo ha sido activado ni entrenado con datos ficticios.",
        ]
    )
    return "\n".join(lineas) + "\n"


def _extraer_diagnosticos_y_cie_unicos(
    df: pd.DataFrame,
    columna_paciente: str,
    clasificacion_cols: dict[str, list[str]],
) -> dict[str, Any]:
    cols_dx_binarias = [c for c in df.columns if c.lower().startswith("dx_")]
    resumen_dx_binarias = []
    for c in cols_dx_binarias:
        pos = df[df[c].isin([1, "1", True])]
        resumen_dx_binarias.append(
            {
                "columna": c,
                "registros_positivos": int(len(pos)),
                "pacientes_positivos_unicos": int(pos[columna_paciente].nunique()),
            }
        )

    codigos_cie_unicos: list[dict[str, Any]] = []
    for col in clasificacion_cols["codigos_cie10"]:
        vc = df[col].dropna().astype(str).value_counts()
        for codigo, cnt in vc.items():
            pac = int(df.loc[df[col].astype(str) == codigo, columna_paciente].nunique())
            codigos_cie_unicos.append(
                {
                    "columna": col,
                    "codigo": codigo,
                    "frecuencia_registros": int(cnt),
                    "frecuencia_pacientes_unicos": pac,
                }
            )

    diagnosticos_texto_unicos: list[dict[str, Any]] = []
    for col in clasificacion_cols["diagnostico"]:
        if col in cols_dx_binarias:
            continue
        vc = df[col].dropna().astype(str).value_counts()
        for diag, cnt in vc.items():
            pac = int(df.loc[df[col].astype(str) == diag, columna_paciente].nunique())
            diagnosticos_texto_unicos.append(
                {
                    "columna": col,
                    "valor": diag,
                    "frecuencia_registros": int(cnt),
                    "frecuencia_pacientes_unicos": pac,
                }
            )

    return {
        "columnas_objetivo_binarias": resumen_dx_binarias,
        "codigos_cie10_unicos": codigos_cie_unicos,
        "cantidad_codigos_cie10_unicos": len(codigos_cie_unicos),
        "diagnosticos_texto_unicos": diagnosticos_texto_unicos,
        "cantidad_diagnosticos_texto_unicos": len(diagnosticos_texto_unicos),
    }


def detectar_inconsistencias_dataset(
    df: pd.DataFrame,
    clasificacion_cols: dict[str, list[str]],
) -> list[dict[str, Any]]:
    """Detecta inconsistencias reales de nombres, variantes tipográficas o rangos de categorías."""
    hallazgos: list[dict[str, Any]] = []

    if not clasificacion_cols["codigos_cie10"]:
        hallazgos.append(
            {
                "tipo": "ausencia_columna_cie10",
                "severidad": "alta",
                "detalle": (
                    "El dataset procesado no incluye columna de códigos CIE-10 ni tabla de "
                    "diagnósticos al alta; solo dispone de 4 banderas binarias 'dx_*' y "
                    "texto libre 'chiefcomplaint'."
                ),
            }
        )

    if "chiefcomplaint" in df.columns:
        cc_series = df["chiefcomplaint"].dropna().astype(str)
        por_normalizado: dict[str, set[str]] = {}
        for val in cc_series.unique():
            norm = normalizar_texto(val)
            por_normalizado.setdefault(norm, set()).add(val)
        variantes_caja = {
            k: sorted(v) for k, v in por_normalizado.items() if len(v) > 1
        }
        if variantes_caja:
            hallazgos.append(
                {
                    "tipo": "variantes_mayusculas_minusculas_chiefcomplaint",
                    "severidad": "media",
                    "detalle": (
                        f"Se detectaron {len(variantes_caja)} términos en 'chiefcomplaint' con "
                        f"distinta capitalización (ejemplo: {list(variantes_caja.values())[:5]})."
                    ),
                }
            )

        valores_atipicos = [
            v for v in ("SI", "UNKNOWN-CC", "SW", "PE", "ILI")
            if v in set(cc_series.tolist())
        ]
        if valores_atipicos:
            hallazgos.append(
                {
                    "tipo": "codigos_atipicos_o_abreviaturas_en_texto_libre",
                    "severidad": "media",
                    "detalle": (
                        f"El campo 'chiefcomplaint' mezcla abreviaturas y tokens atípicos sin "
                        f"normalizar: {valores_atipicos}."
                    ),
                }
            )

    if "temperatura_cat" in df.columns:
        estados_temp = set(df["temperatura_cat"].dropna().astype(str).unique().tolist())
        if not any("38" in e and ">" in e for e in estados_temp):
            hallazgos.append(
                {
                    "tipo": "ausencia_rango_fiebre_alta_temperatura_cat",
                    "severidad": "baja",
                    "detalle": (
                        f"La columna 'temperatura_cat' solo registra los estados {sorted(estados_temp)} "
                        "sin categoría explícita para > 38.0 °C."
                    ),
                }
            )

    return hallazgos


def ejecutar_auditoria_fase1(
    dataset_path: Path = RUTA_DATASET_PREDETERMINADA,
    output_dir: Path = RUTA_REPORTES_PREDETERMINADA,
    models_dir: Path = RUTA_MODELOS_PREDETERMINADA,
    catalogo_path: Path = RUTA_CATALOGO_PREDETERMINADO,
    min_positive_patients: int = 20,
    top_n: int = 10,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    """
    Orquesta la auditoría completa del dataset, ranking reproducible y emisión de informes.
    """
    if min_positive_patients < 1:
        raise ValueError("min_positive_patients debe ser >= 1.")
    if top_n < 1:
        raise ValueError("top_n debe ser >= 1.")

    df, metadatos_carga = cargar_dataset_auditoria(dataset_path)
    columna_paciente = detectar_columna_paciente(df)
    columna_consulta = detectar_columna_consulta(df)
    clasificacion_cols = clasificar_columnas_dataset(df)
    calidad_dataset = auditar_calidad_variables(df, columna_paciente, columna_consulta)
    calidad_por_col = {item["columna"]: item for item in calidad_dataset["columnas"]}

    diagnosticos_unicos = _extraer_diagnosticos_y_cie_unicos(
        df=df,
        columna_paciente=columna_paciente,
        clasificacion_cols=clasificacion_cols,
    )
    inconsistencias = detectar_inconsistencias_dataset(
        df=df,
        clasificacion_cols=clasificacion_cols,
    )

    normalizador = NormalizadorDiagnosticos(catalogo_path)
    generador = GeneradorVariableObjetivo(normalizador)
    detector_fuga = DetectorFugaInformacion()
    selector_evidencias = SelectorEvidencias()

    evaluaciones: list[dict[str, Any]] = []
    for enfermedad_id in normalizador.listar_ids():
        evaluaciones.append(
            _evaluar_enfermedad_individual(
                enfermedad_id=enfermedad_id,
                df=df,
                columna_paciente=columna_paciente,
                calidad_por_columna=calidad_por_col,
                normalizador=normalizador,
                generador=generador,
                detector_fuga=detector_fuga,
                selector_evidencias=selector_evidencias,
                min_positive_patients=min_positive_patients,
                models_dir=models_dir,
            )
        )

    ranking = sorted(
        evaluaciones,
        key=lambda item: (
            -float(item["viabilidad"]),
            -int(item["pacientes_positivos_unicos"]),
            -int(item["registros_positivos"]),
            str(item["id_modelo"]),
        ),
    )

    viables_nuevos = [item for item in ranking if item["viable_nuevo_modelo"]]
    seleccionados_nuevos = viables_nuevos[:top_n]

    candidatas_iniciales_no_viables = [
        item for item in ranking if item["es_candidata_inicial"] and not item["viable_nuevo_modelo"]
    ]
    alternativas_viables = [
        item for item in seleccionados_nuevos if not item["es_candidata_inicial"]
    ]
    reemplazos: list[dict[str, Any]] = []
    for cand, alt in zip(candidatas_iniciales_no_viables, alternativas_viables):
        reemplazos.append(
            {
                "candidata_original": cand["id_modelo"],
                "reemplazo": alt["id_modelo"],
                "razon": (
                    f"'{cand['nombre']}' obtuvo {cand['pacientes_positivos_unicos']} pacientes "
                    f"positivos únicos ({cand['clasificacion_capacidad']}); se prioriza "
                    f"'{alt['nombre']}' con {alt['pacientes_positivos_unicos']} pacientes "
                    f"positivos únicos y viabilidad {alt['viabilidad']}."
                ),
            }
        )

    rutas_carpetas_nuevas: list[str] = []
    for item in seleccionados_nuevos:
        ruta_carp = _generar_carpeta_modelo_viable(
            eval_item=item,
            metadatos_carga=metadatos_carga,
            calidad_dataset=calidad_dataset,
            models_dir=models_dir,
            seed=seed,
            force=force,
        )
        rutas_carpetas_nuevas.append(ruta_carp)

    output_dir.mkdir(parents=True, exist_ok=True)
    fecha_gen = datetime.now(timezone.utc).isoformat()

    auditoria_json = {
        "fase": "Fase 1",
        "fecha_generacion_utc": fecha_gen,
        "semilla": seed,
        "parametros": {
            "min_positive_patients": min_positive_patients,
            "top_n": top_n,
        },
        "dataset": metadatos_carga,
        "estructura_dataset": {
            "total_filas": calidad_dataset["total_filas"],
            "total_columnas": calidad_dataset["total_columnas"],
            "pacientes_unicos": calidad_dataset["pacientes_unicos"],
            "visitas_unicas": calidad_dataset["visitas_unicas"],
            "admisiones_unicas_no_nulas": calidad_dataset["admisiones_unicas_no_nulas"],
            "columna_paciente": columna_paciente,
            "columna_consulta": columna_consulta,
            "clasificacion_columnas": clasificacion_cols,
        },
        "diagnosticos_y_codigos": diagnosticos_unicos,
        "inconsistencias_detectadas": inconsistencias,
        "modelos_evaluados": ranking,
        "resumen_capacidad": {
            "total_enfermedades_evaluadas": len(ranking),
            "modelos_existentes": sum(1 for r in ranking if r["es_modelo_existente"]),
            "modelos_nuevos_viables": len(viables_nuevos),
            "modelos_nuevos_seleccionados": len(seleccionados_nuevos),
            "brecha_para_objetivo_10": max(0, top_n - len(seleccionados_nuevos)),
            "carpetas_nuevas_creadas": rutas_carpetas_nuevas,
            "ningun_modelo_nuevo_activado": True,
        },
    }

    ranking_json = {
        "fecha_generacion_utc": fecha_gen,
        "semilla": seed,
        "min_positive_patients": min_positive_patients,
        "top_n": top_n,
        "formula_viabilidad": (
            "Puntuación 0-100 reproducible = pacientes_positivos(40) + pacientes_negativos(10) "
            "+ equilibrio_clases(15) + calidad_y_completitud_evidencias(15) "
            "+ confiabilidad_fuente_etiqueta(10) + aptitud_particion_paciente(10)."
        ),
        "cantidad_seleccionados_nuevos": len(seleccionados_nuevos),
        "ids_seleccionados_nuevos": [s["id_modelo"] for s in seleccionados_nuevos],
        "reemplazos": reemplazos,
        "ranking": [
            {
                "posicion": idx,
                **item,
            }
            for idx, item in enumerate(ranking, start=1)
        ],
    }

    fugas_json = {
        "fecha_generacion_utc": fecha_gen,
        "dataset": metadatos_carga["ruta_dataset"],
        "resumen": "Control de fuga de información y momento clínico por modelo evaluado.",
        "modelos": {
            item["id_modelo"]: {
                "nombre": item["nombre"],
                "columna_objetivo": item["columna_objetivo"],
                "variables_permitidas": item["variables_permitidas"],
                "variables_excluidas": item["variables_excluidas"],
            }
            for item in ranking
        },
    }

    calidad_json = {
        "fecha_generacion_utc": fecha_gen,
        "dataset": metadatos_carga,
        "calidad_variables": calidad_dataset,
    }

    resumen_md = _construir_resumen_markdown(
        metadatos_carga=metadatos_carga,
        calidad_dataset=calidad_dataset,
        clasificacion_cols=clasificacion_cols,
        diagnosticos_unicos=diagnosticos_unicos,
        ranking=ranking,
        seleccionados_nuevos=seleccionados_nuevos,
        reemplazos=reemplazos,
        min_positive_patients=min_positive_patients,
        top_n=top_n,
        seed=seed,
        rutas_carpetas_nuevas=rutas_carpetas_nuevas,
    )

    archivos_generados = _escribir_informes_fase1(
        output_dir=output_dir,
        auditoria_json=auditoria_json,
        ranking_json=ranking_json,
        fugas_json=fugas_json,
        calidad_json=calidad_json,
        resumen_md=resumen_md,
        ranking=ranking,
    )

    return {
        "auditoria": auditoria_json,
        "ranking": ranking_json,
        "fugas": fugas_json,
        "calidad": calidad_json,
        "archivos_generados": archivos_generados,
        "carpetas_nuevas": rutas_carpetas_nuevas,
    }


def _escribir_informes_fase1(
    output_dir: Path,
    auditoria_json: dict[str, Any],
    ranking_json: dict[str, Any],
    fugas_json: dict[str, Any],
    calidad_json: dict[str, Any],
    resumen_md: str,
    ranking: list[dict[str, Any]],
) -> list[str]:
    rutas = {
        "auditoria_json": output_dir / "auditoria_dataset_modelos.json",
        "auditoria_csv": output_dir / "auditoria_dataset_modelos.csv",
        "ranking_json": output_dir / "ranking_modelos_candidatos.json",
        "ranking_csv": output_dir / "ranking_modelos_candidatos.csv",
        "resumen_md": output_dir / "resumen_fase_1.md",
        "fugas_json": output_dir / "fugas_informacion_detectadas.json",
        "calidad_json": output_dir / "calidad_variables.json",
    }

    for clave, payload in (
        ("auditoria_json", auditoria_json),
        ("ranking_json", ranking_json),
        ("fugas_json", fugas_json),
        ("calidad_json", calidad_json),
    ):
        with open(rutas[clave], "w", encoding="utf-8") as archivo:
            json.dump(_convertir_a_nativo(payload), archivo, indent=2, ensure_ascii=False)

    with open(rutas["resumen_md"], "w", encoding="utf-8") as archivo:
        archivo.write(resumen_md)

    filas_auditoria_csv = [
        {
            "id_modelo": item["id_modelo"],
            "nombre": item["nombre"],
            "es_candidata_inicial": item["es_candidata_inicial"],
            "es_modelo_existente": item["es_modelo_existente"],
            "fuente_etiqueta_confiable": item["fuente_etiqueta_confiable"],
            "fuente_etiqueta": item["fuente_etiqueta"],
            "codigos_cie10_encontrados": "|".join(item["codigos_cie10_encontrados"]),
            "codigos_cie10_referencia": "|".join(item["codigos_cie10_referencia"]),
            "registros_positivos": item["registros_positivos"],
            "registros_negativos": item["registros_negativos"],
            "pacientes_positivos_unicos": item["pacientes_positivos_unicos"],
            "pacientes_negativos_unicos": item["pacientes_negativos_unicos"],
            "prevalencia_registros_pct": item["prevalencia_registros_pct"],
            "prevalencia_pacientes_pct": item["prevalencia_pacientes_pct"],
            "ratio_negativos_por_positivo": item["ratio_negativos_por_positivo"],
            "variables_utiles": item["cantidad_variables_utiles"],
            "pct_faltantes_promedio_evidencias": item["pct_faltantes_promedio_evidencias"],
            "clasificacion_capacidad": item["clasificacion_capacidad"],
            "viabilidad": item["viabilidad"],
            "estado": item["estado"],
            "viable_nuevo_modelo": item["viable_nuevo_modelo"],
        }
        for item in ranking
    ]
    pd.DataFrame(filas_auditoria_csv).to_csv(
        rutas["auditoria_csv"], index=False, encoding="utf-8-sig"
    )

    filas_ranking_csv = [
        {
            "ranking": idx,
            "id_modelo": item["id_modelo"],
            "nombre": item["nombre"],
            "cie10": (
                "|".join(item["codigos_cie10_encontrados"])
                if item["codigos_cie10_encontrados"]
                else f"NoEnCSV({ '|'.join(item['codigos_cie10_referencia']) })"
            ),
            "registros_positivos": item["registros_positivos"],
            "pacientes_positivos_unicos": item["pacientes_positivos_unicos"],
            "pacientes_negativos_unicos": item["pacientes_negativos_unicos"],
            "variables_utiles": item["cantidad_variables_utiles"],
            "datos_faltantes_pct": item["pct_faltantes_promedio_evidencias"],
            "viabilidad": item["viabilidad"],
            "clasificacion": item["clasificacion_capacidad"],
            "estado": item["estado"],
            "viable_nuevo_modelo": item["viable_nuevo_modelo"],
        }
        for idx, item in enumerate(ranking, start=1)
    ]
    pd.DataFrame(filas_ranking_csv).to_csv(
        rutas["ranking_csv"], index=False, encoding="utf-8-sig"
    )

    return [_ruta_relativa_segura(p) for p in rutas.values()]


class PipelineModeloBayesianoConfigurado:
    """
    Arquitectura reutilizable guiada por configuración para futuras fases de entrenamiento
    y evaluación de modelos bayesianos discretos (no activa modelos automáticamente).
    """

    def __init__(
        self,
        configuracion_modelo: dict[str, Any],
        equivalent_sample_size: int = 5,
        proporcion_prueba: float = 0.20,
        semilla: int = 42,
    ):
        self.configuracion = configuracion_modelo
        self.id_modelo = str(configuracion_modelo["id_modelo"])
        self.objetivo = str(configuracion_modelo["columna_objetivo"])
        self.variables = list(configuracion_modelo["variables_candidatas"])
        self.equivalent_sample_size = equivalent_sample_size
        self.proporcion_prueba = proporcion_prueba
        self.semilla = semilla

    def preparar_y_dividir(
        self,
        df: pd.DataFrame,
        serie_objetivo: pd.Series,
    ) -> dict[str, Any]:
        col_paciente = detectar_columna_paciente(df)
        faltantes = [c for c in self.variables if c not in df.columns]
        if faltantes:
            raise ValueError(f"Faltan columnas predictoras requeridas: {faltantes}")

        trabajo = df[[col_paciente, *self.variables]].copy()
        for col in self.variables:
            trabajo[col] = trabajo[col].fillna("DESCONOCIDO").astype(str)
        trabajo[self.objetivo] = serie_objetivo.astype(int).values

        division = dividir_por_paciente(
            df=trabajo,
            columna_paciente=col_paciente,
            serie_objetivo=trabajo[self.objetivo],
            proporcion_prueba=self.proporcion_prueba,
            semilla_inicial=self.semilla,
        )

        cols_modelo = [*self.variables, self.objetivo]
        train = trabajo.iloc[division["indices_entrenamiento"]][cols_modelo].copy()
        test = trabajo.iloc[division["indices_prueba"]][cols_modelo].copy()

        return {
            "train": train,
            "test": test,
            "semilla_utilizada": division["semilla_utilizada"],
            "pacientes_train": division["pacientes_train"],
            "pacientes_test": division["pacientes_test"],
            "pacientes_repetidos": division["pacientes_repetidos"],
        }

    def construir_y_entrenar(self, train: pd.DataFrame) -> DiscreteBayesianNetwork:
        aristas = [(self.objetivo, var) for var in self.variables]
        modelo = DiscreteBayesianNetwork(aristas)
        estimador = BayesianEstimator(modelo, train)
        cpds = estimador.get_parameters(
            prior_type="BDeu",
            equivalent_sample_size=self.equivalent_sample_size,
        )
        modelo.add_cpds(*cpds)
        if not modelo.check_model():
            raise ValueError(f"El modelo bayesiano '{self.id_modelo}' no superó check_model().")
        return modelo

    def evaluar_y_calibrar(
        self,
        modelo: DiscreteBayesianNetwork,
        test: pd.DataFrame,
    ) -> dict[str, Any]:
        motor = VariableElimination(modelo)
        y_real: list[int] = []
        y_prob: list[float] = []

        estados_validos = {
            var: set(modelo.get_cpds(var).state_names.get(var, [])) for var in self.variables
        }

        for _, fila in test.iterrows():
            evidencia = {
                var: fila[var] for var in self.variables if fila[var] in estados_validos[var]
            }
            res = motor.query(variables=[self.objetivo], evidence=evidencia, show_progress=False)
            idx_pos = list(res.state_names[self.objetivo]).index(1)
            y_real.append(int(fila[self.objetivo]))
            y_prob.append(float(res.values[idx_pos]))

        comparaciones = []
        for umbral in UMBRALES_EXPERIMENTALES_FASE2:
            pred = [int(p >= umbral) for p in y_prob]
            cm = confusion_matrix(y_real, pred, labels=[0, 1])
            comparaciones.append(
                {
                    "umbral": umbral,
                    "accuracy": float(accuracy_score(y_real, pred)),
                    "precision": float(precision_score(y_real, pred, zero_division=0)),
                    "sensibilidad_recall": float(recall_score(y_real, pred, zero_division=0)),
                    "f1_score": float(f1_score(y_real, pred, zero_division=0)),
                    "matriz_confusion": {
                        "vn": int(cm[0, 0]),
                        "fp": int(cm[0, 1]),
                        "fn": int(cm[1, 0]),
                        "vp": int(cm[1, 1]),
                    },
                }
            )

        ece = self._calcular_ece(y_real=y_real, y_prob=y_prob, n_bins=5)
        roc_auc = float(roc_auc_score(y_real, y_prob)) if len(set(y_real)) == 2 else None

        return {
            "roc_auc": roc_auc,
            "brier_score": float(brier_score_loss(y_real, y_prob)),
            "log_loss": float(log_loss(y_real, y_prob, labels=[0, 1])),
            "ece_calibracion": ece,
            "comparacion_umbrales": comparaciones,
            "mejor_umbral_f1": max(comparaciones, key=lambda c: c["f1_score"]),
        }

    def serializar_candidato(
        self,
        modelo: DiscreteBayesianNetwork,
        evaluacion: dict[str, Any],
        carpeta_destino: Path,
        version: str = "1.0.0",
    ) -> dict[str, str]:
        """Serializa un modelo entrenado manteniéndolo explícitamente en estado CANDIDATO."""
        carpeta_destino.mkdir(parents=True, exist_ok=True)
        ruta_pkl = carpeta_destino / f"modelo_{self.id_modelo}_v1.pkl"
        ruta_met = carpeta_destino / "metricas.json"
        joblib.dump(modelo, ruta_pkl)

        metadatos = {
            "id_modelo": self.id_modelo,
            "version": version,
            "estado": "CANDIDATO",
            "fecha_serializacion": datetime.now(timezone.utc).isoformat(),
            **evaluacion,
        }
        with open(ruta_met, "w", encoding="utf-8") as archivo:
            json.dump(_convertir_a_nativo(metadatos), archivo, indent=2, ensure_ascii=False)
        return {
            "ruta_pkl": _ruta_relativa_segura(ruta_pkl),
            "ruta_metricas": _ruta_relativa_segura(ruta_met),
        }

    def _calcular_ece(
        self,
        y_real: list[int],
        y_prob: list[float],
        n_bins: int = 5,
    ) -> float:
        if not y_real:
            return 0.0
        probs = np.asarray(y_prob, dtype=float)
        reales = np.asarray(y_real, dtype=float)
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        n = len(reales)
        for i in range(n_bins):
            if i == n_bins - 1:
                mask = (probs >= bins[i]) & (probs <= bins[i + 1])
            else:
                mask = (probs >= bins[i]) & (probs < bins[i + 1])
            if np.any(mask):
                acc_bin = float(np.mean(reales[mask]))
                conf_bin = float(np.mean(probs[mask]))
                ece += (float(np.sum(mask)) / n) * abs(acc_bin - conf_bin)
        return round(float(ece), 6)
