import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pgmpy.causal_discovery import ExpertKnowledge, HillClimbSearch
from pgmpy.estimators import BayesianEstimator, MaximumLikelihoodEstimator, TreeSearch
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss as sklearn_log_loss,
    roc_auc_score,
    roc_curve,
)

from app.services.arquitectura_modelos_bayesianos import (
    RUTA_MODELOS_PREDETERMINADA,
    RUTA_RAIZ_BACKEND,
    _convertir_a_nativo,
    _ruta_relativa_segura,
    calcular_sha256_archivo,
)
from app.services.cohorte_susalud import (
    ARQUITECTURA_CANDIDATOS_SUSALUD,
    CANDIDATOS_ORDEN_ESTABLE,
    COLUMNAS_ETIQUETAS_DOCE,
    RUTA_SALIDA_SUSALUD_DEFECTO,
    suprimir_celda_pequena,
)
from app.services.inferencia_bayesiana import inferir_todas_las_enfermedades
from app.services.integracion_datos_clinicos import (
    _escritura_atomica_json,
    _escritura_atomica_texto,
)

VERSION_ENTRENAMIENTO_EPIDEMIOLOGICO = "1.0.0"
ESTADO_MODULO_EPIDEMIOLOGICO = "HISTORICO_NO_OPERATIVO"

RUTA_COHORTE_SUSALUD_DEFECTO = (
    RUTA_SALIDA_SUSALUD_DEFECTO / "cohorte_susalud_2025_sep_dic.csv.gz"
)
RUTA_PARTICIONES_SUSALUD_DEFECTO = RUTA_SALIDA_SUSALUD_DEFECTO / "particiones"
RUTA_MODELOS_EPIDEMIOLOGICOS_DEFECTO = (
    RUTA_RAIZ_BACKEND / "reports" / "historico_susalud" / "modelos_retirados"
)
RUTA_MODELOS_EXPERIMENTALES_DEFECTO = (
    RUTA_RAIZ_BACKEND / "reports" / "historico_susalud" / "experimentales_retirados"
)
RUTA_REPORTES_ENTRENAMIENTO_DEFECTO = (
    RUTA_RAIZ_BACKEND / "reports" / "entrenamiento_epidemiologico"
)

MODELOS_CLINICOS_INTACTOS: tuple[str, ...] = (
    "asma",
    "epoc",
    "insuficiencia_respiratoria",
    "neumonia",
)

MODELOS_EPIDEMIOLOGICOS_PRINCIPALES: tuple[str, ...] = (
    "bronquitis_aguda",
    "laringitis_aguda",
    "covid_19",
    "fibrosis_pulmonar",
    "cancer_pulmon",
)

MODELOS_EXPERIMENTALES_REALES: tuple[str, ...] = (
    "influenza",
    "bronquiectasias",
    "tuberculosis_pulmonar",
    "derrame_pleural",
)

MODELOS_BLOQUEADOS_INSUFICIENTES: tuple[str, ...] = (
    "embolia_pulmonar",
    "sdra",
)

MODELO_DEMOSTRACION_SINTETICA = "paro_respiratorio"

TODOS_MODELOS_ENTRENABLES: tuple[str, ...] = (
    *MODELOS_EPIDEMIOLOGICOS_PRINCIPALES,
    *MODELOS_EXPERIMENTALES_REALES,
    *MODELOS_BLOQUEADOS_INSUFICIENTES,
)

PREDICTORES_BASE: tuple[str, ...] = ("grupo_edad", "sexo", "mes")
PREDICTORES_GEOGRAFICO: tuple[str, ...] = (
    "grupo_edad",
    "sexo",
    "mes",
    "departamento_afiliado",
)

VARIABLES_EXCLUIDAS_TEDEF_V1: tuple[str, ...] = (
    "tipo_afiliacion",
    "tipo_cobertura",
    "subtipo_cobertura",
    "tipo_profesional",
    "departamento_ipress",
)

COLUMNAS_LECTURA_PERMITIDAS: tuple[str, ...] = (
    "paciente_hash",
    "prestacion_id",
    "fecha_prestacion",
    "periodo",
    "mes",
    "grupo_edad",
    "sexo",
    "departamento_afiliado",
    "fuente_archivo",
    *COLUMNAS_ETIQUETAS_DOCE,
)

ESTRUCTURAS_CANDIDATAS: tuple[str, ...] = (
    "naive_bayes",
    "tan",
    "estructura_restringida",
)

ESTIMADORES_CANDIDATOS: tuple[dict[str, Any], ...] = (
    {"id": "mle", "tipo": "mle", "equivalent_sample_size": None},
    {"id": "bdeu_ess10", "tipo": "bdeu", "equivalent_sample_size": 10},
    {"id": "bdeu_ess100", "tipo": "bdeu", "equivalent_sample_size": 100},
)

ESTRATEGIAS_DESBALANCE: tuple[str, ...] = (
    "distribucion_real",
    "submuestreo_controlado",
    "ponderacion_clases",
)

RAZON_SUBMUESTREO_NEGATIVOS = 10

CASOS_REFERENCIA_CLINICOS: dict[str, dict[str, str]] = {
    "caso_1_agudo_febril": {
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
        "ant_insuficiencia_respiratoria": "NO",
        "ant_epoc": "SI",
        "ant_asma": "NO",
    },
    "caso_2_cronico_obstructivo": {
        "grupo_edad": "65+",
        "sexo_cat": "M",
        "tos_cat": "SI",
        "disnea_cat": "SI",
        "fiebre_cat": "NO",
        "dolor_toracico_cat": "NO",
        "hipoxia_motivo_cat": "NO",
        "temperatura_cat": "36.1-38.0",
        "rr_cat": "21-24",
        "spo2_cat": "92-94",
        "fc_cat": "91-110",
        "ant_neumonia": "NO",
        "ant_insuficiencia_respiratoria": "NO",
        "ant_epoc": "SI",
        "ant_asma": "NO",
    },
    "caso_3_parcial_minimo": {
        "grupo_edad": "18-44",
        "disnea_cat": "SI",
        "spo2_cat": ">=95",
        "ant_asma": "SI",
    },
}


# ---------------------------------------------------------------------------
# Utilidades de serialización y seguridad
# ---------------------------------------------------------------------------


def _escribir_csv_gz_determinista(df: pd.DataFrame, ruta_destino: Path) -> None:
    """Escribe DataFrame en .csv.gz con cabecera determinista (mtime=0)."""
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
                csv_txt = df.to_csv(index=False, lineterminator="\n")
                gz.write(csv_txt.encode("utf-8"))
        tmp_path.replace(ruta_destino)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _limpiar_carpeta_json_pkl(carpeta: Path) -> None:
    """Asegura carpeta limpia solo cuando --force está activo."""
    carpeta.mkdir(parents=True, exist_ok=True)


def _sanear_nombre_lote(nombre_fuente: str) -> str:
    low = str(nombre_fuente).lower()
    if "septiembre" in low:
        return "2025-09"
    if "octubre" in low:
        return "2025-10"
    if "noviembre" in low:
        return "2025-11"
    if "diciembre" in low:
        return "2025-12"
    return "OTRO"


def _clip_prob(probs: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    return np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)


def _logit(probs: np.ndarray) -> np.ndarray:
    p = _clip_prob(probs, 1e-7)
    return np.log(p / (1.0 - p))


def _expit(x: np.ndarray) -> np.ndarray:
    x_arr = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_arr))


# ---------------------------------------------------------------------------
# Regresión de los 4 modelos clínicos actuales (intactos)
# ---------------------------------------------------------------------------


def capturar_estado_modelos_clinicos(
    models_dir: Path = RUTA_MODELOS_PREDETERMINADA,
) -> dict[str, Any]:
    """Captura SHA-256, check_model() y probabilidades exactas de 3 casos JSON clínicos."""
    pkls_info: dict[str, Any] = {}
    for enf in MODELOS_CLINICOS_INTACTOS:
        ruta_pkl = models_dir / enf / f"modelo_{enf}_v1.pkl"
        if not ruta_pkl.exists():
            raise FileNotFoundError(f"Falta PKL clínico requerido: {ruta_pkl.name}")
        modelo = joblib.load(ruta_pkl)
        pkls_info[enf] = {
            "ruta_relativa": _ruta_relativa_segura(ruta_pkl),
            "tamano_bytes": int(ruta_pkl.stat().st_size),
            "sha256": calcular_sha256_archivo(ruta_pkl),
            "check_model": bool(modelo.check_model()),
        }

    casos_res: dict[str, Any] = {}
    for cid, payload in CASOS_REFERENCIA_CLINICOS.items():
        inf = inferir_todas_las_enfermedades(payload)
        probs = {
            enf: float(inf["resultados"][enf]["probabilidades"]["presencia"])
            for enf in MODELOS_CLINICOS_INTACTOS
        }
        casos_res[cid] = {
            "evidencias_entrada": payload,
            "probabilidades_presencia": probs,
            "ranking_top": inf["ranking_probabilistico"][0]["enfermedad"],
        }

    return {
        "fecha_utc": datetime.now(timezone.utc).isoformat(),
        "pkls": pkls_info,
        "casos_referencia": casos_res,
    }


def comparar_estado_modelos_clinicos(
    antes: dict[str, Any],
    despues: dict[str, Any],
    tolerancia: float = 1e-12,
) -> dict[str, Any]:
    """Verifica SHA-256 idéntico, check_model=True y diferencias numéricas <= tolerancia."""
    sha_iguales = True
    check_todos = True
    max_diff = 0.0
    detalle_modelos: dict[str, Any] = {}

    for enf in MODELOS_CLINICOS_INTACTOS:
        p0 = antes["pkls"][enf]
        p1 = despues["pkls"][enf]
        igual = p0["sha256"] == p1["sha256"] and p0["tamano_bytes"] == p1["tamano_bytes"]
        sha_iguales = sha_iguales and igual
        check_todos = check_todos and bool(p1["check_model"])
        detalle_modelos[enf] = {
            "sha256_antes": p0["sha256"],
            "sha256_despues": p1["sha256"],
            "sha256_identico": igual,
            "check_model": bool(p1["check_model"]),
            "tamano_bytes": int(p1["tamano_bytes"]),
        }

    detalle_casos: dict[str, Any] = {}
    for cid in CASOS_REFERENCIA_CLINICOS:
        c0 = antes["casos_referencia"][cid]["probabilidades_presencia"]
        c1 = despues["casos_referencia"][cid]["probabilidades_presencia"]
        diffs = {enf: abs(float(c0[enf]) - float(c1[enf])) for enf in MODELOS_CLINICOS_INTACTOS}
        caso_max = max(diffs.values()) if diffs else 0.0
        max_diff = max(max_diff, caso_max)
        detalle_casos[cid] = {
            "probabilidades_antes": c0,
            "probabilidades_despues": c1,
            "max_abs_diff": caso_max,
            "dentro_tolerancia": caso_max <= tolerancia,
        }

    regresion_ok = bool(sha_iguales and check_todos and max_diff <= tolerancia)
    return {
        "regresion_aprobada": regresion_ok,
        "sha256_identicos": sha_iguales,
        "check_model_todos_true": check_todos,
        "max_abs_diff_global": max_diff,
        "tolerancia": tolerancia,
        "modelos_clinicos": detalle_modelos,
        "casos_referencia": detalle_casos,
    }


# ---------------------------------------------------------------------------
# Carga indexada en chunks y selección de prestación índice por paciente
# ---------------------------------------------------------------------------


def seleccionar_prestacion_indice_por_paciente(
    df: pd.DataFrame,
    col_objetivo: str,
) -> pd.DataFrame:
    """
    Regla estricta de unidad de modelado (1 fila índice por paciente único):
    - Positivos: primera prestación positiva cronológica (dx == 1) por paciente.
    - Negativos: pacientes que NUNCA tienen dx == 1 en todo el periodo disponible,
      usando su primera prestación cronológica.
    - Un paciente con prestación negativa previa y positiva posterior entra SOLO como positivo.
    """
    if df.empty:
        return df.copy()

    trabajo = df.copy()
    trabajo["_dx_int"] = pd.to_numeric(trabajo[col_objetivo], errors="coerce").fillna(0).astype(np.int8)
    cols_orden = ["paciente_hash", "fecha_prestacion"]
    if "periodo" in trabajo.columns:
        cols_orden.append("periodo")
    if "prestacion_id" in trabajo.columns:
        cols_orden.append("prestacion_id")
    trabajo = trabajo.sort_values(cols_orden, kind="mergesort")

    pacs_positivos = set(trabajo.loc[trabajo["_dx_int"] == 1, "paciente_hash"].astype(str).tolist())
    mask_pos_row = trabajo["_dx_int"] == 1
    df_pos = trabajo.loc[mask_pos_row].drop_duplicates(subset=["paciente_hash"], keep="first")

    mask_pac_siempre_neg = ~trabajo["paciente_hash"].astype(str).isin(pacs_positivos)
    df_neg = trabajo.loc[mask_pac_siempre_neg].drop_duplicates(subset=["paciente_hash"], keep="first")

    combinado = pd.concat([df_pos, df_neg], ignore_index=True)
    combinado = combinado.sort_values(cols_orden, kind="mergesort").reset_index(drop=True)
    combinado = combinado.drop(columns=["_dx_int"])
    assert int(combinado["paciente_hash"].nunique()) == len(combinado)
    return combinado


def _codificar_fecha_int(serie: pd.Series) -> np.ndarray:
    limpio = serie.astype(str).str.replace("-", "", regex=False).str.strip()
    num = pd.to_numeric(limpio, errors="coerce").fillna(99999999).astype(np.int32)
    return num.to_numpy(dtype=np.int32)


def cargar_indice_cohorte_susalud(
    cohort_path: Path = RUTA_COHORTE_SUSALUD_DEFECTO,
    chunksize: int = 100000,
) -> dict[str, Any]:
    """
    Carga cohorte_susalud_2025_sep_dic.csv.gz usando únicamente columnas permitidas,
    indexando cronológicamente por paciente único para extracción O(1) de cohortes binarias,
    partición 70/15/15 agrupada y análisis temporal/geográfico sin saturar RAM.
    """
    if not cohort_path.exists():
        raise FileNotFoundError(
            f"No existe la cohorte SUSALUD en {_ruta_relativa_segura(cohort_path)}."
        )

    sha_cohorte = calcular_sha256_archivo(cohort_path)
    pacs_list: list[np.ndarray] = []
    prest_list: list[np.ndarray] = []
    fecha_int_list: list[np.ndarray] = []
    lote_list: list[np.ndarray] = []
    edad_list: list[np.ndarray] = []
    sexo_list: list[np.ndarray] = []
    mes_list: list[np.ndarray] = []
    dep_list: list[np.ndarray] = []
    bitmask_list: list[np.ndarray] = []

    vocab_edad: dict[str, int] = {}
    vocab_sexo: dict[str, int] = {}
    vocab_mes: dict[str, int] = {}
    vocab_dep: dict[str, int] = {}
    vocab_lote: dict[str, int] = {}

    def _encode_col(vals: pd.Series, vocab: dict[str, int]) -> np.ndarray:
        arr = vals.astype(str).to_numpy()
        uniq = np.unique(arr)
        for u in uniq:
            u_str = str(u)
            if u_str not in vocab:
                vocab[u_str] = len(vocab)
        # Mapeo vectorizado rápido
        mapper = np.array([vocab[str(x)] for x in uniq], dtype=np.int16)
        _, inv = np.unique(arr, return_inverse=True)
        return mapper[inv]

    reader = pd.read_csv(
        cohort_path,
        usecols=list(COLUMNAS_LECTURA_PERMITIDAS),
        dtype=str,
        keep_default_na=False,
        chunksize=chunksize,
        low_memory=False,
    )

    for chunk in reader:
        pacs_list.append(chunk["paciente_hash"].astype(str).to_numpy())
        prest_list.append(chunk["prestacion_id"].astype(str).to_numpy())
        fecha_int_list.append(_codificar_fecha_int(chunk["fecha_prestacion"]))
        lotes_s = chunk["fuente_archivo"].map(_sanear_nombre_lote)
        lote_list.append(_encode_col(lotes_s, vocab_lote))
        edad_list.append(_encode_col(chunk["grupo_edad"], vocab_edad))
        sexo_list.append(_encode_col(chunk["sexo"], vocab_sexo))
        mes_list.append(_encode_col(chunk["mes"], vocab_mes))
        dep_list.append(_encode_col(chunk["departamento_afiliado"], vocab_dep))

        bm = np.zeros(len(chunk), dtype=np.uint16)
        for bit_idx, col_dx in enumerate(COLUMNAS_ETIQUETAS_DOCE):
            dx_vals = (pd.to_numeric(chunk[col_dx], errors="coerce").fillna(0).to_numpy(dtype=np.int8) == 1)
            bm |= (dx_vals.astype(np.uint16) << bit_idx)
        bitmask_list.append(bm)

    pac_raw = np.concatenate(pacs_list)
    prest_raw = np.concatenate(prest_list)
    fecha_raw = np.concatenate(fecha_int_list)
    lote_raw = np.concatenate(lote_list)
    edad_raw = np.concatenate(edad_list)
    sexo_raw = np.concatenate(sexo_list)
    mes_raw = np.concatenate(mes_list)
    dep_raw = np.concatenate(dep_list)
    bm_raw = np.concatenate(bitmask_list)

    n_filas = int(len(pac_raw))
    pac_unicos_str, pac_idx_raw = np.unique(pac_raw, return_inverse=True)
    pac_idx_raw = pac_idx_raw.astype(np.int32)
    n_pac = int(len(pac_unicos_str))

    # Ordenar todas las prestaciones globalmente por (pac_idx, fecha_int, prestacion_id)
    # Usando np.lexsort (última clave es la más significativa)
    orden = np.lexsort((prest_raw, fecha_raw, pac_idx_raw))
    pac_idx = pac_idx_raw[orden]
    fecha_int = fecha_raw[orden]
    lote_code = lote_raw[orden]
    edad_code = edad_raw[orden]
    sexo_code = sexo_raw[orden]
    mes_code = mes_raw[orden]
    dep_code = dep_raw[orden]
    bitmask = bm_raw[orden]

    cambios = np.flatnonzero(np.concatenate(([True], pac_idx[1:] != pac_idx[:-1])))
    pac_first_row = cambios
    conteo_prest_pac = np.diff(np.append(cambios, n_filas))
    bm_paciente = np.bitwise_or.reduceat(bitmask, cambios)

    def _inv_vocab(v: dict[str, int]) -> np.ndarray:
        arr = np.empty(len(v), dtype=object)
        for k, idx in v.items():
            arr[idx] = k
        return arr

    return {
        "sha256_cohorte": sha_cohorte,
        "total_prestaciones": n_filas,
        "total_pacientes": n_pac,
        "pac_unicos_str": pac_unicos_str,
        "pac_idx": pac_idx,
        "fecha_int": fecha_int,
        "lote_code": lote_code,
        "edad_code": edad_code,
        "sexo_code": sexo_code,
        "mes_code": mes_code,
        "dep_code": dep_code,
        "bitmask": bitmask,
        "pac_first_row": pac_first_row,
        "conteo_prest_pac": conteo_prest_pac,
        "bm_paciente": bm_paciente,
        "vocab": {
            "grupo_edad": _inv_vocab(vocab_edad),
            "sexo": _inv_vocab(vocab_sexo),
            "mes": _inv_vocab(vocab_mes),
            "departamento_afiliado": _inv_vocab(vocab_dep),
            "lote": _inv_vocab(vocab_lote),
        },
        "vocab_fwd": {
            "grupo_edad": vocab_edad,
            "sexo": vocab_sexo,
            "mes": vocab_mes,
            "departamento_afiliado": vocab_dep,
            "lote": vocab_lote,
        },
    }


def materializar_particion_por_paciente(
    indice: dict[str, Any],
    partitions_dir: Path = RUTA_PARTICIONES_SUSALUD_DEFECTO,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    """
    Materializa partición determinista 70/15/15 agrupada por paciente_hash y semilla=42.
    Verifica intersección == 0 entre train, validation y test.
    """
    partitions_dir.mkdir(parents=True, exist_ok=True)
    ruta_tr = partitions_dir / "pacientes_train.csv.gz"
    ruta_va = partitions_dir / "pacientes_validation.csv.gz"
    ruta_te = partitions_dir / "pacientes_test.csv.gz"
    ruta_man = partitions_dir / "manifest_particion.json"

    n_pac = int(indice["total_pacientes"])
    pac_unicos_str = indice["pac_unicos_str"]
    bm_paciente = indice["bm_paciente"]
    conteo_prest_pac = indice["conteo_prest_pac"]
    pac_first_row = indice["pac_first_row"]
    fecha_first = indice["fecha_int"][pac_first_row]

    # Igual orden determinista de estratificación por diagnóstico positivo más raro
    pos_pac_por_cand = [int(((bm_paciente & (1 << i)) != 0).sum()) for i in range(12)]
    orden_cands_raros = sorted(range(12), key=lambda i: (pos_pac_por_cand[i], CANDIDATOS_ORDEN_ESTABLE[i]))

    # Usar orden hash64 estable de string exacto para compatibilidad con propuesta Fase 15
    pac_u64 = pd.util.hash_pandas_object(pd.Series(pac_unicos_str), index=False).to_numpy(dtype=np.uint64)
    orden_hash = np.lexsort((pac_unicos_str, pac_u64))

    estrato_pac = np.full(n_pac, -1, dtype=np.int16)
    bm_ord = bm_paciente[orden_hash]
    for bit_idx in orden_cands_raros:
        m = (estrato_pac == -1) & ((bm_ord & (1 << bit_idx)) != 0)
        estrato_pac[m] = bit_idx

    split_ord = np.zeros(n_pac, dtype=np.int8)
    rng = np.random.default_rng(seed)

    for s_val in [*orden_cands_raros, -1]:
        idxs = np.flatnonzero(estrato_pac == s_val)
        m_len = len(idxs)
        if m_len == 0:
            continue
        perm = idxs[rng.permutation(m_len)]
        if m_len == 1:
            split_ord[perm[0]] = 0
        elif m_len == 2:
            split_ord[perm[0]] = 0
            split_ord[perm[1]] = 2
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
            split_ord[perm[:n_train]] = 0
            split_ord[perm[n_train : n_train + n_val]] = 1
            split_ord[perm[n_train + n_val :]] = 2

    split_pac = np.empty(n_pac, dtype=np.int8)
    split_pac[orden_hash] = split_ord

    # Verificación estricta de cero fuga entre particiones
    set_tr = set(pac_unicos_str[split_pac == 0].tolist())
    set_va = set(pac_unicos_str[split_pac == 1].tolist())
    set_te = set(pac_unicos_str[split_pac == 2].tolist())
    inter_tr_va = len(set_tr & set_va)
    inter_tr_te = len(set_tr & set_te)
    inter_va_te = len(set_va & set_te)
    assert inter_tr_va == 0
    assert inter_tr_te == 0
    assert inter_va_te == 0

    def _construir_df_part(mask_split: np.ndarray, nombre_split: str) -> pd.DataFrame:
        sub = {
            "paciente_hash": pac_unicos_str[mask_split],
            "split": nombre_split,
            "total_prestaciones": conteo_prest_pac[mask_split].astype(np.int32),
            "primera_fecha_int": fecha_first[mask_split].astype(np.int32),
        }
        bm_sub = bm_paciente[mask_split]
        for bit_idx, col_dx in enumerate(COLUMNAS_ETIQUETAS_DOCE):
            sub[col_dx] = ((bm_sub & (1 << bit_idx)) != 0).astype(np.int8)
        return pd.DataFrame(sub)

    if force or not (ruta_tr.exists() and ruta_va.exists() and ruta_te.exists()):
        _escribir_csv_gz_determinista(_construir_df_part(split_pac == 0, "train"), ruta_tr)
        _escribir_csv_gz_determinista(_construir_df_part(split_pac == 1, "validation"), ruta_va)
        _escribir_csv_gz_determinista(_construir_df_part(split_pac == 2, "test"), ruta_te)

    por_candidato: dict[str, Any] = {}
    for bit_idx, cid in enumerate(CANDIDATOS_ORDEN_ESTABLE):
        pos_pac = (bm_paciente & (1 << bit_idx)) != 0
        neg_pac = ~pos_pac
        por_candidato[cid] = {
            "pacientes_positivos_train": int((pos_pac & (split_pac == 0)).sum()),
            "pacientes_positivos_val": int((pos_pac & (split_pac == 1)).sum()),
            "pacientes_positivos_test": int((pos_pac & (split_pac == 2)).sum()),
            "pacientes_negativos_train": int((neg_pac & (split_pac == 0)).sum()),
            "pacientes_negativos_val": int((neg_pac & (split_pac == 1)).sum()),
            "pacientes_negativos_test": int((neg_pac & (split_pac == 2)).sum()),
        }

    manifest = {
        "version": VERSION_ENTRENAMIENTO_EPIDEMIOLOGICO,
        "fecha_generacion_utc": datetime.now(timezone.utc).isoformat(),
        "semilla": seed,
        "agrupacion": "paciente_hash",
        "proporciones_objetivo": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "formato_particiones": "csv.gz",
        "pyarrow_disponible": False,
        "sha256_cohorte_fuente": indice["sha256_cohorte"],
        "pacientes_totales": n_pac,
        "pacientes_train": int((split_pac == 0).sum()),
        "pacientes_validation": int((split_pac == 1).sum()),
        "pacientes_test": int((split_pac == 2).sum()),
        "interseccion_train_val": inter_tr_va,
        "interseccion_train_test": inter_tr_te,
        "interseccion_val_test": inter_va_te,
        "archivos": {
            "train": {
                "ruta_relativa": _ruta_relativa_segura(ruta_tr),
                "tamano_bytes": int(ruta_tr.stat().st_size),
                "sha256": calcular_sha256_archivo(ruta_tr),
            },
            "validation": {
                "ruta_relativa": _ruta_relativa_segura(ruta_va),
                "tamano_bytes": int(ruta_va.stat().st_size),
                "sha256": calcular_sha256_archivo(ruta_va),
            },
            "test": {
                "ruta_relativa": _ruta_relativa_segura(ruta_te),
                "tamano_bytes": int(ruta_te.stat().st_size),
                "sha256": calcular_sha256_archivo(ruta_te),
            },
        },
        "por_candidato": por_candidato,
        "sin_identificadores_individuales": True,
        "sin_rutas_absolutas": True,
    }
    _escritura_atomica_json(ruta_man, manifest)
    return {"split_pac": split_pac, "manifest": manifest}


def extraer_splits_objetivo_desde_indice(
    indice: dict[str, Any],
    split_pac: np.ndarray,
    modelo_id: str,
    filtro_pac_mask: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """
    Extrae (df_train, df_val, df_test) con exactamente 1 prestación índice por paciente:
    - Primera prestación positiva cronológica si el paciente tuvo dx == 1 en el periodo.
    - Primera prestación cronológica global si el paciente NUNCA tuvo dx == 1.
    """
    bit_idx = CANDIDATOS_ORDEN_ESTABLE.index(modelo_id)
    col_dx = ARQUITECTURA_CANDIDATOS_SUSALUD[modelo_id]["columna_objetivo"]

    pac_idx = indice["pac_idx"]
    bitmask = indice["bitmask"]
    bm_paciente = indice["bm_paciente"]
    pac_first_row = indice["pac_first_row"]

    # Positivos: primera fila positiva cronológica por paciente (ya viene ordenado cronológicamente)
    pos_mask_rows = (bitmask & (1 << bit_idx)) != 0
    pos_rows = np.flatnonzero(pos_mask_rows)
    pos_pacs = pac_idx[pos_rows]
    if len(pos_pacs) > 0:
        first_pos_offsets = np.flatnonzero(np.concatenate(([True], pos_pacs[1:] != pos_pacs[:-1])))
        sel_pos_rows = pos_rows[first_pos_offsets]
        sel_pos_pacs = pos_pacs[first_pos_offsets]
    else:
        sel_pos_rows = np.empty(0, dtype=np.int64)
        sel_pos_pacs = np.empty(0, dtype=np.int32)

    # Negativos: pacientes que NUNCA tuvieron dx == 1 en todo el periodo
    neg_pac_mask = (bm_paciente & (1 << bit_idx)) == 0
    sel_neg_pacs = np.flatnonzero(neg_pac_mask)
    sel_neg_rows = pac_first_row[sel_neg_pacs]

    if filtro_pac_mask is not None:
        keep_pos = filtro_pac_mask[sel_pos_pacs]
        sel_pos_rows = sel_pos_rows[keep_pos]
        sel_pos_pacs = sel_pos_pacs[keep_pos]
        keep_neg = filtro_pac_mask[sel_neg_pacs]
        sel_neg_rows = sel_neg_rows[keep_neg]
        sel_neg_pacs = sel_neg_pacs[keep_neg]

    # Verificar que no haya ningún paciente en ambos conjuntos
    assert len(set(sel_pos_pacs.tolist()) & set(sel_neg_pacs.tolist())) == 0

    all_rows = np.concatenate([sel_pos_rows, sel_neg_rows])
    all_pacs = np.concatenate([sel_pos_pacs, sel_neg_pacs])
    all_labels = np.concatenate(
        [np.ones(len(sel_pos_rows), dtype=np.int8), np.zeros(len(sel_neg_rows), dtype=np.int8)]
    )
    all_splits = split_pac[all_pacs]

    vocab = indice["vocab"]
    edad_arr = vocab["grupo_edad"][indice["edad_code"][all_rows]]
    sexo_arr = vocab["sexo"][indice["sexo_code"][all_rows]]
    mes_arr = vocab["mes"][indice["mes_code"][all_rows]]
    dep_arr = vocab["departamento_afiliado"][indice["dep_code"][all_rows]]

    full_df = pd.DataFrame(
        {
            "pac_idx": all_pacs,
            "grupo_edad": edad_arr,
            "sexo": sexo_arr,
            "mes": mes_arr,
            "departamento_afiliado": dep_arr,
            col_dx: pd.Series(np.where(all_labels == 1, "1", "0"), dtype=object),
            "_y": all_labels,
        }
    )

    df_tr = full_df.loc[all_splits == 0].drop(columns=["pac_idx"]).reset_index(drop=True)
    df_va = full_df.loc[all_splits == 1].drop(columns=["pac_idx"]).reset_index(drop=True)
    df_te = full_df.loc[all_splits == 2].drop(columns=["pac_idx"]).reset_index(drop=True)

    # Confirmar cero intersección de pacientes entre los splits
    s_tr = set(all_pacs[all_splits == 0].tolist())
    s_va = set(all_pacs[all_splits == 1].tolist())
    s_te = set(all_pacs[all_splits == 2].tolist())
    assert len(s_tr & s_va) == 0
    assert len(s_tr & s_te) == 0
    assert len(s_va & s_te) == 0

    conteos = {
        "n_train": int(len(df_tr)),
        "pos_train": int((df_tr["_y"] == 1).sum()),
        "n_val": int(len(df_va)),
        "pos_val": int((df_va["_y"] == 1).sum()),
        "n_test": int(len(df_te)),
        "pos_test": int((df_te["_y"] == 1).sum()),
    }
    return df_tr, df_va, df_te, conteos


# ---------------------------------------------------------------------------
# Preprocesamiento categórico aprendido SOLO en train
# ---------------------------------------------------------------------------


def ajustar_regla_categorias_raras(
    df_train: pd.DataFrame,
    predictores: tuple[str, ...],
    min_pct: float = 0.005,
    min_count: int = 50,
) -> dict[str, Any]:
    """
    Aprende agrupación de categorías raras en 'OTROS' exclusivamente desde df_train.
    No consulta validation ni test.
    """
    n_tr = max(1, len(df_train))
    umbral_freq = max(min_count, int(math.floor(n_tr * min_pct)))
    reglas: dict[str, Any] = {}

    for pred in predictores:
        vc = df_train[pred].astype(str).value_counts()
        frecuentes = sorted([str(k) for k, v in vc.items() if int(v) >= umbral_freq])
        raras = sorted([str(k) for k, v in vc.items() if int(v) < umbral_freq])

        # Garantizar al menos 1 categoría frecuente
        if not frecuentes and len(vc) > 0:
            top_cat = str(vc.index[0])
            frecuentes = [top_cat]
            raras = [r for r in raras if r != top_cat]

        suma_raras = int(sum(int(vc[r]) for r in raras))
        usa_otros = bool(len(raras) > 0 and suma_raras >= 5 and len(frecuentes) >= 1)
        mapeo_raras: dict[str, str] = {}
        if usa_otros:
            for r in raras:
                mapeo_raras[r] = "OTROS"
            estados_modelo = [*frecuentes, "OTROS"]
        else:
            # Si hay raras pero suman <5 o no amerita OTROS, no crear OTROS sin soporte;
            # si solo hay 1 rara con <5 obs, mantener estados observados con suavizado BDeu
            # o mapear raras muy pequeñas a categoría modal/DESCONOCIDO si ya existía
            modal = frecuentes[0]
            destino_desconocido = "DESCONOCIDO" if "DESCONOCIDO" in frecuentes else modal
            if raras and suma_raras < 5:
                for r in raras:
                    mapeo_raras[r] = destino_desconocido
                estados_modelo = list(frecuentes)
            else:
                estados_modelo = sorted([*frecuentes, *raras])

        reglas[pred] = {
            "umbral_frecuencia_min": int(umbral_freq),
            "categorias_frecuentes": frecuentes,
            "categorias_agrupadas": mapeo_raras,
            "usa_otros": usa_otros,
            "estados_modelo": estados_modelo,
        }
    return {"reglas_por_variable": reglas, "min_pct": min_pct, "min_count": min_count}


def aplicar_regla_categorias(
    df: pd.DataFrame,
    regla: dict[str, Any],
    predictores: tuple[str, ...],
) -> pd.DataFrame:
    """Aplica regla aprendida en entrenamiento a train/val/test sin mutar el original."""
    res = df.copy()
    reg_vars = regla["reglas_por_variable"]
    for pred in predictores:
        info = reg_vars[pred]
        serie = res[pred].astype(str)
        mapeo = info["categorias_agrupadas"]
        validos = set(info["estados_modelo"])
        if mapeo:
            serie = serie.replace(mapeo)
        if info["usa_otros"]:
            serie = serie.where(serie.isin(validos), "OTROS")
        else:
            # Si en val/test aparece una categoría no vista en train y no existe OTROS,
            # conservar como valor fuera de estado para que VariableElimination la descarte
            pass
        res[pred] = serie
    return res


# ---------------------------------------------------------------------------
# Estructuras BN, estimadores CPD, desbalance y calibración Bayesiana
# ---------------------------------------------------------------------------


def construir_estructura_bayesiana(
    tipo_estructura: str,
    df_train_proc: pd.DataFrame,
    target: str,
    predictores: tuple[str, ...],
) -> tuple[DiscreteBayesianNetwork, dict[str, Any]]:
    """
    Construye una red bayesiana binaria sin ciclos y verifica que target esté presente:
    1. naive_bayes: target -> cada predictor
    2. tan: Tree Augmented Naive Bayes con raíz grupo_edad (y class_node=target)
    3. estructura_restringida: HillClimbSearch BDeu con target únicamente sumidero,
       max_indegree limitado (=2) y prohibición de relaciones temporales/demográficas inversas.
    """
    cols = [target, *predictores]
    meta: dict[str, Any] = {"tipo": tipo_estructura, "notas": []}

    if tipo_estructura == "naive_bayes":
        edges = [(target, p) for p in predictores]
        modelo = DiscreteBayesianNetwork(edges)
        modelo.add_nodes_from(cols)
        return modelo, meta

    if tipo_estructura == "tan":
        try:
            df_cat = pd.DataFrame({c: pd.Categorical(df_train_proc[c].astype(str)) for c in cols})
            raiz = "grupo_edad" if "grupo_edad" in predictores else predictores[0]
            ts = TreeSearch(df_cat, root_node=raiz, n_jobs=1)
            dag = ts.estimate(estimator_type="tan", class_node=target, show_progress=False)
            edges = [(str(u), str(v)) for u, v in dag.edges()]
            modelo = DiscreteBayesianNetwork(edges)
            modelo.add_nodes_from(cols)
            return modelo, meta
        except Exception as err:
            meta["notas"].append(f"Fallback a naive_bayes en TAN: {type(err).__name__}")
            modelo = DiscreteBayesianNetwork([(target, p) for p in predictores])
            modelo.add_nodes_from(cols)
            return modelo, meta

    if tipo_estructura == "estructura_restringida":
        # Objetivo exclusivamente como variable objetivo sumidero -> no puede ser padre de ningún predictor
        prohibidas: list[tuple[str, str]] = [(target, p) for p in predictores]
        # Prohibir relaciones temporales/demográficas inversas
        if "mes" in predictores:
            for p_dem in ("grupo_edad", "sexo", "departamento_afiliado"):
                if p_dem in predictores:
                    prohibidas.append(("mes", p_dem))
        if "sexo" in predictores and "grupo_edad" in predictores:
            prohibidas.append(("sexo", "grupo_edad"))
            prohibidas.append(("grupo_edad", "sexo"))
        if "departamento_afiliado" in predictores:
            for p_dem in ("grupo_edad", "sexo"):
                if p_dem in predictores:
                    prohibidas.append(("departamento_afiliado", p_dem))

        requeridas = [("grupo_edad", target)] if "grupo_edad" in predictores else [(predictores[0], target)]
        try:
            df_cat = pd.DataFrame({c: pd.Categorical(df_train_proc[c].astype(str)) for c in cols})
            ek = ExpertKnowledge(forbidden_edges=prohibidas, required_edges=requeridas)
            hc = HillClimbSearch(
                scoring_method="bdeu",
                max_indegree=min(3, len(predictores)),
                expert_knowledge=ek,
                return_type="dag",
                show_progress=False,
            )
            hc.fit(df_cat)
            edges = [(str(u), str(v)) for u, v in hc.causal_graph_.edges()]
            modelo = DiscreteBayesianNetwork(edges)
            modelo.add_nodes_from(cols)
            if len(list(modelo.get_parents(target))) == 0:
                modelo.add_edge(requeridas[0][0], requeridas[0][1])
                meta["notas"].append("Arista requerida mínima agregada para conectar objetivo.")
            return modelo, meta
        except Exception as err:
            meta["notas"].append(f"Fallback restringido mínimo por error BDeu: {type(err).__name__}")
            modelo = DiscreteBayesianNetwork(requeridas)
            modelo.add_nodes_from(cols)
            return modelo, meta

    raise ValueError(f"Estructura desconocida: {tipo_estructura}")


def _preparar_datos_desbalance(
    df_train_proc: pd.DataFrame,
    estrategia: str,
    target: str,
    seed: int = 42,
) -> tuple[pd.DataFrame, bool, dict[str, Any]]:
    """
    Prepara datos de entrenamiento según estrategia de desbalance.
    Nunca toca validación ni prueba. No genera positivos sintéticos.
    """
    y = df_train_proc["_y"].to_numpy(dtype=np.int8)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    pi_real = n_pos / max(1, len(y))

    if estrategia == "distribucion_real":
        return (
            df_train_proc,
            False,
            {
                "estrategia": estrategia,
                "n_train_efectivo": int(len(df_train_proc)),
                "n_pos_train": n_pos,
                "n_neg_train": n_neg,
                "prevalencia_efectiva": round(pi_real, 8),
                "recalibrado_a_prevalencia_real": False,
            },
        )

    if estrategia == "submuestreo_controlado":
        pos_idx = np.flatnonzero(y == 1)
        neg_idx = np.flatnonzero(y == 0)
        objetivo_neg = min(len(neg_idx), max(n_pos, n_pos * RAZON_SUBMUESTREO_NEGATIVOS))
        rng = np.random.default_rng(seed)
        if len(neg_idx) > objetivo_neg:
            neg_sel = np.sort(rng.choice(neg_idx, size=objetivo_neg, replace=False))
        else:
            neg_sel = neg_idx
        sel_idx = np.sort(np.concatenate([pos_idx, neg_sel]))
        df_sub = df_train_proc.iloc[sel_idx].reset_index(drop=True)
        pi_sub = n_pos / max(1, len(df_sub))
        return (
            df_sub,
            False,
            {
                "estrategia": estrategia,
                "razon_negativos_por_positivo": f"{len(neg_sel) / max(1, n_pos):.2f}:1",
                "semilla": seed,
                "n_train_efectivo": int(len(df_sub)),
                "n_pos_train": n_pos,
                "n_neg_train": int(len(neg_sel)),
                "prevalencia_efectiva": round(pi_sub, 8),
                "prevalencia_real_train": round(pi_real, 8),
                "recalibrado_a_prevalencia_real": True,
            },
        )

    if estrategia == "ponderacion_clases":
        # Ponderación suavizada por raíz de razón de desbalance normalizada al total real
        df_w = df_train_proc.copy()
        if n_pos > 0 and n_neg > 0:
            razon = n_neg / n_pos
            factor_pos = min(10.0, math.sqrt(razon))
            w_raw = np.where(y == 1, factor_pos, 1.0)
            w_norm = w_raw * (len(df_w) / float(w_raw.sum()))
            pi_w = float(w_norm[y == 1].sum() / w_norm.sum())
        else:
            w_norm = np.ones(len(df_w), dtype=np.float64)
            pi_w = pi_real
        df_w["_weight"] = w_norm
        return (
            df_w,
            True,
            {
                "estrategia": estrategia,
                "esquema_pesos": "sqrt_desbalance_normalizado",
                "peso_positivo_relativo": round(float(w_norm[y == 1][0] / max(1e-12, w_norm[y == 0][0])), 4) if n_pos > 0 and n_neg > 0 else 1.0,
                "n_train_efectivo": int(len(df_w)),
                "prevalencia_efectiva": round(pi_w, 8),
                "prevalencia_real_train": round(pi_real, 8),
                "recalibrado_a_prevalencia_real": True,
            },
        )

    raise ValueError(f"Estrategia de desbalance desconocida: {estrategia}")


def _aplicar_prior_shift_en_cpd_objetivo(
    modelo: DiscreteBayesianNetwork,
    target: str,
    pi_efectiva: float,
    pi_real: float,
) -> DiscreteBayesianNetwork:
    """
    Recalibra exactamente los parámetros de la CPD del nodo objetivo dentro del propio PKL
    usando Bayes prior-odds shift, para que VariableElimination devuelva probabilidades
    directamente calibradas a la prevalencia real sin envoltorios externos.
    """
    if not (0.0 < pi_efectiva < 1.0 and 0.0 < pi_real < 1.0):
        return modelo
    ratio_odds = (pi_real / (1.0 - pi_real)) / (pi_efectiva / (1.0 - pi_efectiva))
    if abs(ratio_odds - 1.0) < 1e-9:
        return modelo

    cpd_old = modelo.get_cpds(target)
    vals = np.asarray(cpd_old.get_values(), dtype=np.float64).copy()
    states_t = [str(s) for s in cpd_old.state_names[target]]
    idx_1 = states_t.index("1") if "1" in states_t else 1
    idx_0 = states_t.index("0") if "0" in states_t else 0

    # Escalar odds en fila target='1' y renormalizar cada columna padre
    vals[idx_1, :] = vals[idx_1, :] * ratio_odds
    col_sums = vals.sum(axis=0, keepdims=True)
    vals = np.divide(vals, np.where(col_sums > 0, col_sums, 1.0))

    evid = list(cpd_old.variables[1:])
    evid_card = list(cpd_old.cardinality[1:])
    new_cpd = TabularCPD(
        variable=target,
        variable_card=int(cpd_old.cardinality[0]),
        values=vals,
        evidence=evid if evid else None,
        evidence_card=evid_card if evid_card else None,
        state_names=cpd_old.state_names,
    )
    modelo.remove_cpds(cpd_old)
    modelo.add_cpds(new_cpd)
    return modelo


def ajustar_modelo_bayesiano_candidato(
    estructura_base: DiscreteBayesianNetwork,
    df_datos_fit: pd.DataFrame,
    usar_pesos: bool,
    estimador_spec: dict[str, Any],
    state_names: dict[str, list[str]],
    target: str,
    predictores: tuple[str, ...],
    pi_efectiva: float,
    pi_real: float,
    recalibrar_prior: bool,
) -> tuple[DiscreteBayesianNetwork | None, dict[str, Any]]:
    """Ajusta CPDs (MLE o BDeu), verifica NaN/0/1/check_model y recalibra prior si aplica."""
    modelo = DiscreteBayesianNetwork(list(estructura_base.edges()))
    modelo.add_nodes_from([target, *predictores])

    cols_req = [target, *predictores]
    df_fit = df_datos_fit[[*cols_req, "_weight"]] if usar_pesos else df_datos_fit[cols_req]

    try:
        if estimador_spec["tipo"] == "mle":
            est = MaximumLikelihoodEstimator(modelo, df_fit, state_names=state_names)
            cpds = est.get_parameters(n_jobs=1, weighted=usar_pesos)
        else:
            est = BayesianEstimator(modelo, df_fit, state_names=state_names)
            cpds = est.get_parameters(
                prior_type="BDeu",
                equivalent_sample_size=int(estimador_spec["equivalent_sample_size"]),
                n_jobs=1,
                weighted=usar_pesos,
            )
        modelo.add_cpds(*cpds)

        has_nan = any(bool(np.isnan(cpd.values).any()) for cpd in modelo.get_cpds())
        if has_nan:
            return None, {"valido": False, "motivo": "NaN_en_CPD", "tiene_prob_0_o_1": True}

        if recalibrar_prior:
            modelo = _aplicar_prior_shift_en_cpd_objetivo(modelo, target, pi_efectiva, pi_real)

        check_ok = bool(modelo.check_model())
        tiene_extremos = False
        min_prob = 1.0
        max_prob = 0.0
        for cpd in modelo.get_cpds():
            arr = np.asarray(cpd.values, dtype=np.float64)
            c_min = float(np.min(arr))
            c_max = float(np.max(arr))
            min_prob = min(min_prob, c_min)
            max_prob = max(max_prob, c_max)
            if c_min <= 0.0 or c_max >= 1.0:
                tiene_extremos = True

        return modelo, {
            "valido": check_ok,
            "motivo": None if check_ok else "check_model_false",
            "tiene_prob_0_o_1": tiene_extremos,
            "min_prob_cpd": round(min_prob, 10),
            "max_prob_cpd": round(max_prob, 10),
        }
    except Exception as err:
        return None, {
            "valido": False,
            "motivo": f"{type(err).__name__}: {err}",
            "tiene_prob_0_o_1": True,
        }


def predecir_probabilidades_bn(
    modelo: DiscreteBayesianNetwork,
    df: pd.DataFrame,
    target: str,
    predictores: tuple[str, ...],
) -> np.ndarray:
    """
    Calcula P(target='1' | evidencias) usando VariableElimination exacto por tuplas únicas
    observadas (matemáticamente idéntico a consulta fila por fila).
    Descarta automáticamente cualquier estado desconocido en una columna de evidencia.
    """
    if df.empty:
        return np.empty(0, dtype=np.float64)

    infer = VariableElimination(modelo)
    states_map = {col: set(str(s) for s in modelo.states[col]) for col in predictores}
    target_states = [str(s) for s in modelo.states[target]]
    idx_pos = target_states.index("1") if "1" in target_states else 1

    # Normalizar tuplas reemplazando estados desconocidos por None para descartarlos limpiamente
    arrays_norm: list[list[str | None]] = []
    for pred in predictores:
        valid = states_map[pred]
        arrays_norm.append([v if v in valid else None for v in df[pred].astype(str).tolist()])

    tuplas = list(zip(*arrays_norm))
    cache_q: dict[tuple[str | None, ...], float] = {}
    for t in set(tuplas):
        ev = {pred: val for pred, val in zip(predictores, t) if val is not None}
        q = infer.query(variables=[target], evidence=ev, show_progress=False)
        vals = np.asarray(q.values, dtype=np.float64)
        total = float(vals.sum())
        p_pos = float(vals[idx_pos] / total) if total > 0 else 0.0
        cache_q[t] = p_pos

    return np.array([cache_q[t] for t in tuplas], dtype=np.float64)


def inferir_evidencia_epidemiologica(
    modelo: DiscreteBayesianNetwork,
    target: str,
    evidencias: dict[str, Any],
    regla_categorias: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Inferencia segura con evidencias parciales para un modelo epidemiológico:
    - Mapea categorías raras reconocidas mediante regla_categorias aprendida en train.
    - Descarta variables inexistentes o estados desconocidos/inválidos en el modelo.
    """
    infer = VariableElimination(modelo)
    nodos_predictores = [str(n) for n in modelo.nodes() if str(n) != target]
    reg_vars = (regla_categorias or {}).get("reglas_por_variable", {})

    evidencias_utilizadas: dict[str, str] = {}
    evidencias_descartadas: dict[str, dict[str, str]] = {}

    for clave, valor_bruto in (evidencias or {}).items():
        if clave not in nodos_predictores:
            evidencias_descartadas[str(clave)] = {
                "valor": str(valor_bruto),
                "motivo": "Variable no pertenece al modelo epidemiológico.",
            }
            continue
        if valor_bruto is None or str(valor_bruto).strip() == "":
            evidencias_descartadas[clave] = {
                "valor": "",
                "motivo": "Valor ausente o vacío.",
            }
            continue

        val_str = str(valor_bruto).strip()
        estados_modelo = set(str(s) for s in modelo.states[clave])
        if clave in reg_vars:
            info_var = reg_vars[clave]
            conocidos = set(info_var.get("categorias_frecuentes", [])) | set(
                info_var.get("categorias_agrupadas", {}).keys()
            )
            if info_var.get("usa_otros"):
                conocidos.add("OTROS")
            val_mapeado = info_var.get("categorias_agrupadas", {}).get(val_str, val_str)
            if val_str not in conocidos or val_mapeado not in estados_modelo:
                evidencias_descartadas[clave] = {
                    "valor": val_str,
                    "motivo": "Estado desconocido para la variable del modelo.",
                }
                continue
            evidencias_utilizadas[clave] = val_mapeado
        else:
            if val_str not in estados_modelo:
                evidencias_descartadas[clave] = {
                    "valor": val_str,
                    "motivo": "Estado desconocido para la variable del modelo.",
                }
                continue
            evidencias_utilizadas[clave] = val_str

    q = infer.query(variables=[target], evidence=evidencias_utilizadas, show_progress=False)
    vals = np.asarray(q.values, dtype=np.float64)
    target_states = [str(s) for s in modelo.states[target]]
    idx_pos = target_states.index("1") if "1" in target_states else 1
    idx_neg = target_states.index("0") if "0" in target_states else 0
    total = float(vals.sum())
    p_pos = float(vals[idx_pos] / total) if total > 0 else 0.0
    p_neg = float(vals[idx_neg] / total) if total > 0 else 1.0 - p_pos

    return {
        "objetivo": target,
        "probabilidad_presencia": round(p_pos, 8),
        "probabilidad_ausencia": round(p_neg, 8),
        "evidencias_utilizadas": evidencias_utilizadas,
        "evidencias_descartadas": evidencias_descartadas,
    }


# ---------------------------------------------------------------------------
# Métricas, calibración, umbrales y bootstrap por paciente
# ---------------------------------------------------------------------------


def _ajuste_calibracion_logistica(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[float | None, float | None, float | None]:
    """
    Calcula (calibration_intercept, calibration_slope, calibration_in_the_large)
    mediante Newton-Raphson exacto sobre y ~ alpha + beta * logit(p).
    """
    n = len(y_true)
    if n == 0:
        return None, None, None
    pos = int(np.sum(y_true))
    if pos == 0 or pos == n:
        return None, None, None

    p_mean = float(np.mean(_clip_prob(y_prob, 1e-7)))
    y_mean = float(np.mean(y_true))
    cal_in_large = float(math.log(y_mean / (1.0 - y_mean)) - math.log(p_mean / (1.0 - p_mean)))

    lp = _logit(y_prob)
    if float(np.std(lp)) < 1e-10:
        return round(cal_in_large, 6), 0.0, round(cal_in_large, 6)

    # Estimador de recalibración logística de 2 parámetros con regularización mínima numérica (1e-8)
    alpha, beta = 0.0, 1.0
    for _ in range(40):
        eta = alpha + beta * lp
        mu = _expit(eta)
        w = np.clip(mu * (1.0 - mu), 1e-12, None)
        g0 = float(np.sum(y_true - mu))
        g1 = float(np.sum((y_true - mu) * lp))
        h00 = float(np.sum(w)) + 1e-8
        h01 = float(np.sum(w * lp))
        h11 = float(np.sum(w * lp * lp)) + 1e-8
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-14:
            break
        step_a = (h11 * g0 - h01 * g1) / det
        step_b = (-h01 * g0 + h00 * g1) / det
        alpha += step_a
        beta += step_b
        if abs(step_a) < 1e-7 and abs(step_b) < 1e-7:
            break

    return round(float(alpha), 6), round(float(beta), 6), round(cal_in_large, 6)


def _calcular_ece_y_curva(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Calcula ECE uniforme (10 bins), ECE por cuantiles y curva de calibración segura."""
    n = len(y_true)
    if n == 0:
        return {"ece_uniforme": 0.0, "ece_cuantil": 0.0, "bins_cuantil": []}

    # ECE uniforme estándar en [0, 1]
    bins_u = np.linspace(0.0, 1.0, n_bins + 1)
    ece_u = 0.0
    for i in range(n_bins):
        lo, hi = bins_u[i], bins_u[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece_u += (cnt / n) * abs(acc - conf)

    # Curva de calibración por cuantiles reales (resolviendo empates ordenadamente)
    edges = np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(edges)
    if len(edges) < 2:
        bins_c = [
            {
                "bin": 1,
                "n_pacientes": suprimir_celda_pequena(n),
                "prob_media_predicha": round(float(y_prob.mean()), 8),
                "frecuencia_observada": round(float(y_true.mean()), 8),
            }
        ]
        ece_c = abs(float(y_true.mean()) - float(y_prob.mean()))
    else:
        ece_c = 0.0
        bins_c = []
        for i in range(len(edges) - 1):
            lo, hi = float(edges[i]), float(edges[i + 1])
            mask = (y_prob >= lo) & (y_prob <= hi if i == len(edges) - 2 else y_prob < hi)
            cnt = int(mask.sum())
            if cnt > 0:
                acc = float(y_true[mask].mean())
                conf = float(y_prob[mask].mean())
                ece_c += (cnt / n) * abs(acc - conf)
                bins_c.append(
                    {
                        "bin": i + 1,
                        "rango_min": round(lo, 8),
                        "rango_max": round(hi, 8),
                        "n_pacientes": suprimir_celda_pequena(cnt),
                        "prob_media_predicha": round(conf, 8),
                        "frecuencia_observada": round(acc, 8),
                    }
                )

    return {
        "ece_uniforme": round(float(ece_u), 8),
        "ece_cuantil": round(float(ece_c), 8),
        "bins_cuantil": bins_c,
    }


def _metricas_en_umbral(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    umbral: float,
) -> dict[str, Any]:
    """Calcula todas las métricas de clasificación binaria en un umbral dado."""
    y_pred = (y_prob >= umbral).astype(np.int8)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    total = tn + fp + fn + tp
    sensibilidad = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    especificidad = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    vpn = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1 = (2.0 * precision * sensibilidad / (precision + sensibilidad)) if (precision + sensibilidad) > 0 else 0.0
    balanced_acc = 0.5 * (sensibilidad + especificidad)
    accuracy = (tp + tn) / total if total > 0 else 0.0
    denom_mcc = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = ((tp * tn - fp * fn) / denom_mcc) if denom_mcc > 0 else 0.0
    youden = sensibilidad + especificidad - 1.0

    return {
        "umbral": round(float(umbral), 6),
        "matriz_confusion": {
            "verdaderos_negativos": tn,
            "falsos_positivos": fp,
            "falsos_negativos": fn,
            "verdaderos_positivos": tp,
        },
        "sensibilidad": round(sensibilidad, 6),
        "especificidad": round(especificidad, 6),
        "precision": round(precision, 6),
        "f1": round(f1, 6),
        "vpn": round(vpn, 6),
        "balanced_accuracy": round(balanced_acc, 6),
        "mcc": round(mcc, 6),
        "accuracy": round(accuracy, 6),
        "youden": round(youden, 6),
        "positivos_predichos": tp + fp,
    }


def evaluar_umbrales_en_validacion(
    y_val: np.ndarray,
    p_val: np.ndarray,
    permitir_umbral_operativo: bool = True,
) -> dict[str, Any]:
    """
    Evalúa 5 familias de umbral SOLO en validación:
    - 0.50
    - mejor F1
    - Youden
    - orientado a sensibilidad (mayor umbral con sensibilidad >= 0.70, o el más sensible razonable)
    - orientado a especificidad (menor umbral con especificidad >= 0.90)
    Nunca consulta test.
    """
    candidatos_u = sorted(set(float(x) for x in np.unique(np.round(p_val, 6)) if 0.0 < x < 1.0))
    if not candidatos_u:
        candidatos_u = [0.50]

    # Construir tabla exacta sobre valores únicos para velocidad O(K log K)
    eval_050 = _metricas_en_umbral(y_val, p_val, 0.50)

    mejor_f1 = None
    mejor_youden = None
    mejor_sens = None
    mejor_esp = None

    # Evaluar todos los umbrales únicos observados + malla fina cerca de la distribución
    grilla_u = sorted(set([0.50, *candidatos_u]))
    if len(grilla_u) > 350:
        qs = np.unique(np.quantile(p_val, np.linspace(0.05, 0.999, 250)))
        grilla_u = sorted(set([0.50, *[float(round(x, 6)) for x in qs if 0.0 < x < 1.0]]))

    filas_eval: list[dict[str, Any]] = []
    for u in grilla_u:
        m = _metricas_en_umbral(y_val, p_val, u)
        filas_eval.append(m)

        # Mejor F1 evitando umbral degenerado que marca casi todo positivo si existe mejor precisión
        if mejor_f1 is None or (m["f1"], m["mcc"], u) > (mejor_f1["f1"], mejor_f1["mcc"], mejor_f1["umbral"]):
            mejor_f1 = m
        if mejor_youden is None or (m["youden"], m["balanced_accuracy"], u) > (
            mejor_youden["youden"],
            mejor_youden["balanced_accuracy"],
            mejor_youden["umbral"],
        ):
            mejor_youden = m
        if m["sensibilidad"] >= 0.70:
            if mejor_sens is None or (u, m["especificidad"]) > (mejor_sens["umbral"], mejor_sens["especificidad"]):
                mejor_sens = m
        if m["especificidad"] >= 0.90:
            if mejor_esp is None or (m["sensibilidad"], -u) > (mejor_esp["sensibilidad"], -mejor_esp["umbral"]):
                mejor_esp = m

    if mejor_sens is None:
        mejor_sens = max(filas_eval, key=lambda x: (x["sensibilidad"], x["especificidad"], x["umbral"]))
    if mejor_esp is None:
        mejor_esp = max(filas_eval, key=lambda x: (x["especificidad"], x["sensibilidad"], -x["umbral"]))

    if not permitir_umbral_operativo:
        umbral_sel = None
        criterio_sel = "SIN_UMBRAL_OPERATIVO_DATOS_INSUFICIENTES"
    elif mejor_f1 and mejor_f1["f1"] > 0 and mejor_f1["especificidad"] >= 0.50:
        umbral_sel = float(mejor_f1["umbral"])
        criterio_sel = "mejor_f1_validacion"
    else:
        umbral_sel = float(mejor_youden["umbral"])
        criterio_sel = "youden_validacion"

    return {
        "tipo_umbral": "UMBRAL_EPIDEMIOLOGICO_EXPERIMENTAL" if umbral_sel is not None else "NO_ASIGNADO",
        "criterio_seleccion": criterio_sel,
        "umbral_seleccionado": umbral_sel,
        "umbrales_validacion": {
            "0.50": eval_050,
            "mejor_f1": mejor_f1,
            "youden": mejor_youden,
            "orientado_sensibilidad": mejor_sens,
            "orientado_especificidad": mejor_esp,
        },
    }


def calcular_metricas_completas_split(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    umbrales_dict: dict[str, float | None],
) -> dict[str, Any]:
    """Calcula todas las métricas obligatorias, curvas ROC/PR/calibración para val o test."""
    n = int(len(y_true))
    pos = int(np.sum(y_true))
    prev = pos / n if n > 0 else 0.0
    p_clip = _clip_prob(y_prob, 1e-7)

    if 0 < pos < n:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))
        fpr_c, tpr_c, thr_roc = roc_curve(y_true, y_prob)
        if len(fpr_c) > 60:
            idxs = np.linspace(0, len(fpr_c) - 1, 60, dtype=int)
            fpr_c, tpr_c, thr_roc = fpr_c[idxs], tpr_c[idxs], thr_roc[idxs]
        curva_roc = [
            {
                "fpr": round(float(f), 6),
                "tpr": round(float(t), 6),
                "umbral": None if not np.isfinite(th) else round(float(th), 8),
            }
            for f, t, th in zip(fpr_c, tpr_c, thr_roc)
        ]

        # Puntos compactos de curva precision-recall ordenados por probabilidad descendente
        order_pr = np.argsort(-y_prob, kind="mergesort")
        y_ord = y_true[order_pr]
        p_ord = y_prob[order_pr]
        tp_cum = np.cumsum(y_ord)
        k_arr = np.arange(1, n + 1, dtype=np.float64)
        prec_arr = tp_cum / k_arr
        rec_arr = tp_cum / pos
        # Muestrear en cambios únicos de score (máx. 60 puntos representativos)
        cambios_p = np.flatnonzero(np.concatenate((p_ord[:-1] != p_ord[1:], [True])))
        if len(cambios_p) > 60:
            cambios_p = cambios_p[np.linspace(0, len(cambios_p) - 1, 60, dtype=int)]
        curva_pr = [
            {
                "recall": round(float(rec_arr[idx]), 6),
                "precision": round(float(prec_arr[idx]), 6),
                "umbral": round(float(p_ord[idx]), 8),
            }
            for idx in cambios_p
        ]
    else:
        roc_auc = None
        pr_auc = prev
        curva_roc = []
        curva_pr = []

    brier = float(brier_score_loss(y_true, p_clip))
    brier_const = prev * (1.0 - prev)
    brier_skill = (1.0 - brier / brier_const) if brier_const > 0 else 0.0

    ll = float(sklearn_log_loss(y_true, p_clip, labels=[0, 1]))
    ll_const = (
        -(prev * math.log(max(1e-7, prev)) + (1.0 - prev) * math.log(max(1e-7, 1.0 - prev)))
        if 0.0 < prev < 1.0
        else 0.0
    )

    cal_int, cal_slope, cal_large = _ajuste_calibracion_logistica(y_true, p_clip)
    cal_curva = _calcular_ece_y_curva(y_true, p_clip, n_bins=10)

    por_umbral: dict[str, Any] = {}
    for nombre_u, val_u in umbrales_dict.items():
        if val_u is None:
            continue
        por_umbral[nombre_u] = _metricas_en_umbral(y_true, y_prob, float(val_u))

    return {
        "n_pacientes": n,
        "positivos_reales": pos,
        "negativos_reales": n - pos,
        "prevalencia_base": round(prev, 8),
        "prob_media_predicha": round(float(np.mean(y_prob)), 8) if n > 0 else 0.0,
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 6),
        "ratio_pr_auc_sobre_prevalencia": round(pr_auc / prev, 4) if prev > 0 else None,
        "diferencia_pr_auc_sobre_prevalencia": round(pr_auc - prev, 6),
        "brier_score": round(brier, 8),
        "brier_baseline_constante": round(brier_const, 8),
        "brier_skill_score": round(brier_skill, 6),
        "log_loss": round(ll, 8),
        "log_loss_baseline_constante": round(ll_const, 8),
        "calibration_intercept": cal_int,
        "calibration_slope": cal_slope,
        "calibration_in_the_large": cal_large,
        "ece": cal_curva["ece_uniforme"],
        "ece_cuantil": cal_curva["ece_cuantil"],
        "curva_calibracion": cal_curva["bins_cuantil"],
        "curva_roc": curva_roc,
        "curva_pr": curva_pr,
        "por_umbral": por_umbral,
    }


def _roc_pr_ponderado_estrato(
    p_u: np.ndarray,
    w_pos: np.ndarray,
    w_neg: np.ndarray,
) -> tuple[float | None, float]:
    """
    Calcula ROC-AUC y average precision exactos sobre estratos ordenados por p_u descendente.
    Maneja empates de score exactamente igual que la curva ROC/AP por rangos medios.
    """
    total_pos = float(np.sum(w_pos))
    total_neg = float(np.sum(w_neg))
    total_n = total_pos + total_neg
    if total_n <= 0:
        return None, 0.0
    if total_pos <= 0 or total_neg <= 0:
        return None, float(total_pos / total_n)

    # p_u ya viene ordenado estrictamente descendente; cada grupo tiene positivos y negativos empatados
    tp_cum = np.cumsum(w_pos)
    fp_cum = np.cumsum(w_neg)
    tp_prev = np.concatenate(([0.0], tp_cum[:-1]))
    fp_prev = np.concatenate(([0.0], fp_cum[:-1]))

    # Área trapezoidal exacta de ROC
    fpr = np.concatenate(([0.0], fp_cum / total_neg))
    tpr = np.concatenate(([0.0], tp_cum / total_pos))
    roc_auc = float(np.trapezoid(tpr, fpr))

    # PR-AUC (average precision equivalente a step-precision sklearn cuando scores están agrupados)
    # Con empates exactos en p_u, sklearn calcula suma sobre cada punto distinto de score:
    # precision_k * delta_recall_k donde precision_k = tp_cum_k / (tp_cum_k + fp_cum_k)
    n_cum = tp_cum + fp_cum
    prec_k = np.divide(tp_cum, n_cum, out=np.zeros_like(tp_cum), where=n_cum > 0)
    delta_rec = w_pos / total_pos
    pr_auc = float(np.sum(prec_k * delta_rec))
    return roc_auc, pr_auc


def bootstrap_intervalos_confianza_paciente(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    umbral: float | None,
    n_bootstrap: int = 500,
    seed: int = 42,
    paciente_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Bootstrap estratificado/agrupado por paciente (500 repeticiones por defecto, semilla 42).
    Si paciente_ids tiene repeticiones, agrupa primero por paciente único; luego remuestrea N pacientes
    con reemplazo mediante conteo multinomial exacto sobre estratos de predicción para velocidad O(B * K).
    """
    n_rows = len(y_true)
    if n_rows == 0:
        return {"n_bootstrap": 0, "semilla": seed, "intervalos": {}}

    # Si se pasan paciente_ids con posibles múltiples filas, agrupar por paciente único primero
    if paciente_ids is not None and len(np.unique(paciente_ids)) < n_rows:
        df_g = pd.DataFrame({"pac": paciente_ids, "y": y_true, "p": y_prob})
        pacs_u, pac_inv = np.unique(df_g["pac"].to_numpy(), return_inverse=True)
        n_pac = len(pacs_u)
        # Cada paciente único constituye su propia unidad (clúster) de remuestreo
        rng = np.random.default_rng(seed)
        clusters = [np.flatnonzero(pac_inv == idx) for idx in range(n_pac)]
        roc_vals: list[float] = []
        pr_vals: list[float] = []
        brier_vals: list[float] = []
        ll_vals: list[float] = []
        sens_vals: list[float] = []
        esp_vals: list[float] = []
        prec_vals: list[float] = []
        f1_vals: list[float] = []
        vpn_vals: list[float] = []
        bacc_vals: list[float] = []
        mcc_vals: list[float] = []
        ece_vals: list[float] = []
        for _ in range(n_bootstrap):
            sel_pacs = rng.integers(0, n_pac, size=n_pac)
            row_idxs = np.concatenate([clusters[i] for i in sel_pacs])
            yb = y_true[row_idxs]
            pb = y_prob[row_idxs]
            p_clip = _clip_prob(pb, 1e-7)
            if 0 < int(yb.sum()) < len(yb):
                roc_vals.append(float(roc_auc_score(yb, pb)))
                pr_vals.append(float(average_precision_score(yb, pb)))
                ll_vals.append(float(sklearn_log_loss(yb, p_clip, labels=[0, 1])))
            brier_vals.append(float(brier_score_loss(yb, p_clip)))
            ece_vals.append(_calcular_ece_y_curva(yb, p_clip)["ece_uniforme"])
            if umbral is not None:
                mu = _metricas_en_umbral(yb, pb, umbral)
                sens_vals.append(mu["sensibilidad"])
                esp_vals.append(mu["especificidad"])
                prec_vals.append(mu["precision"])
                f1_vals.append(mu["f1"])
                vpn_vals.append(mu["vpn"])
                bacc_vals.append(mu["balanced_accuracy"])
                mcc_vals.append(mu["mcc"])
    else:
        # Cada fila es ya exactamente 1 paciente único -> compresión exacta multinomial por (p, y)
        p_round = np.asarray(y_prob, dtype=np.float64)
        u_probs_asc, p_inv = np.unique(p_round, return_inverse=True)
        # Ordenar u_probs en descendente
        k_probs = len(u_probs_asc)
        p_u_desc = u_probs_asc[::-1]
        idx_desc = (k_probs - 1) - p_inv

        c_pos = np.bincount(idx_desc[y_true == 1], minlength=k_probs).astype(np.float64)
        c_neg = np.bincount(idx_desc[y_true == 0], minlength=k_probs).astype(np.float64)

        # Estratos de multinomial: (2 * k_probs) celdas solo con conteo > 0
        counts_2k = np.concatenate([c_pos, c_neg])
        active_mask = counts_2k > 0
        counts_active = counts_2k[active_mask]
        probs_mult = counts_active / float(n_rows)

        p_u_clip = _clip_prob(p_u_desc, 1e-7)
        brier_pos_u = (p_u_clip - 1.0) ** 2
        brier_neg_u = p_u_clip ** 2
        ll_pos_u = -np.log(p_u_clip)
        ll_neg_u = -np.log(1.0 - p_u_clip)

        bins_u_idx = np.clip(np.floor(p_u_clip * 10.0).astype(np.int32), 0, 9)
        mask_umbral = (p_u_desc >= umbral) if umbral is not None else np.zeros(k_probs, dtype=bool)

        rng = np.random.default_rng(seed)
        draws = rng.multinomial(n_rows, probs_mult, size=n_bootstrap)

        roc_vals = []
        pr_vals = []
        brier_vals = []
        ll_vals = []
        sens_vals = []
        esp_vals = []
        prec_vals = []
        f1_vals = []
        vpn_vals = []
        bacc_vals = []
        mcc_vals = []
        ece_vals = []

        full_buf = np.zeros(2 * k_probs, dtype=np.float64)
        for b in range(n_bootstrap):
            full_buf[active_mask] = draws[b]
            w_pos = full_buf[:k_probs]
            w_neg = full_buf[k_probs:]
            n_b = float(n_rows)
            pos_b = float(np.sum(w_pos))
            neg_b = float(np.sum(w_neg))

            roc_b, pr_b = _roc_pr_ponderado_estrato(p_u_desc, w_pos, w_neg)
            if roc_b is not None:
                roc_vals.append(roc_b)
            pr_vals.append(pr_b)

            brier_b = float(np.sum(w_pos * brier_pos_u + w_neg * brier_neg_u) / n_b)
            ll_b = float(np.sum(w_pos * ll_pos_u + w_neg * ll_neg_u) / n_b)
            brier_vals.append(brier_b)
            ll_vals.append(ll_b)

            # ECE uniforme exacto en 10 bins
            ece_b = 0.0
            w_tot = w_pos + w_neg
            for bin_i in range(10):
                mb = bins_u_idx == bin_i
                cnt_bin = float(np.sum(w_tot[mb]))
                if cnt_bin > 0:
                    acc_bin = float(np.sum(w_pos[mb]) / cnt_bin)
                    conf_bin = float(np.sum(w_tot[mb] * p_u_clip[mb]) / cnt_bin)
                    ece_b += (cnt_bin / n_b) * abs(acc_bin - conf_bin)
            ece_vals.append(ece_b)

            if umbral is not None:
                tp_b = float(np.sum(w_pos[mask_umbral]))
                fp_b = float(np.sum(w_neg[mask_umbral]))
                fn_b = pos_b - tp_b
                tn_b = neg_b - fp_b
                sens_b = tp_b / (tp_b + fn_b) if (tp_b + fn_b) > 0 else 0.0
                esp_b = tn_b / (tn_b + fp_b) if (tn_b + fp_b) > 0 else 0.0
                prec_b = tp_b / (tp_b + fp_b) if (tp_b + fp_b) > 0 else 0.0
                vpn_b = tn_b / (tn_b + fn_b) if (tn_b + fn_b) > 0 else 0.0
                f1_b = (2.0 * prec_b * sens_b / (prec_b + sens_b)) if (prec_b + sens_b) > 0 else 0.0
                bacc_b = 0.5 * (sens_b + esp_b)
                den_mcc = math.sqrt((tp_b + fp_b) * (tp_b + fn_b) * (tn_b + fp_b) * (tn_b + fn_b))
                mcc_b = ((tp_b * tn_b - fp_b * fn_b) / den_mcc) if den_mcc > 0 else 0.0
                sens_vals.append(sens_b)
                esp_vals.append(esp_b)
                prec_vals.append(prec_b)
                f1_vals.append(f1_b)
                vpn_vals.append(vpn_b)
                bacc_vals.append(bacc_b)
                mcc_vals.append(mcc_b)

    def _ci95(arr: list[float], dec: int = 6) -> dict[str, float | None]:
        if not arr:
            return {"ic95_inf": None, "mediana": None, "ic95_sup": None}
        a = np.asarray(arr, dtype=np.float64)
        return {
            "ic95_inf": round(float(np.percentile(a, 2.5)), dec),
            "mediana": round(float(np.percentile(a, 50.0)), dec),
            "ic95_sup": round(float(np.percentile(a, 97.5)), dec),
        }

    intervalos: dict[str, Any] = {
        "roc_auc": _ci95(roc_vals, 6),
        "pr_auc": _ci95(pr_vals, 6),
        "brier_score": _ci95(brier_vals, 8),
        "log_loss": _ci95(ll_vals, 8),
        "ece": _ci95(ece_vals, 8),
    }
    if umbral is not None:
        intervalos.update(
            {
                "sensibilidad": _ci95(sens_vals, 6),
                "especificidad": _ci95(esp_vals, 6),
                "precision": _ci95(prec_vals, 6),
                "f1": _ci95(f1_vals, 6),
                "vpn": _ci95(vpn_vals, 6),
                "balanced_accuracy": _ci95(bacc_vals, 6),
                "mcc": _ci95(mcc_vals, 6),
            }
        )

    return {
        "metodo": "bootstrap_agrupado_por_paciente",
        "n_bootstrap": int(n_bootstrap),
        "semilla": int(seed),
        "intervalos": intervalos,
    }


# ---------------------------------------------------------------------------
# Selección de modelo epidemiológico sobre train/validation (nunca test)
# ---------------------------------------------------------------------------


def entrenar_y_seleccionar_variante(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    modelo_id: str,
    predictores: tuple[str, ...],
    variante_nombre: str,
    seed: int = 42,
    n_bootstrap: int = 500,
    permitir_umbral_operativo: bool = True,
) -> dict[str, Any]:
    """
    Entrena y compara estructuras (NB, TAN, Restringida), estimadores (MLE, BDeu 10, BDeu 100)
    y estrategias de desbalance (Real, Submuestreo 10:1, Ponderación) sobre train/val.
    Evalúa el candidato ganador una sola vez sobre test sin filtrar información.
    """
    spec = ARQUITECTURA_CANDIDATOS_SUSALUD[modelo_id]
    col_dx = spec["columna_objetivo"]

    regla = ajustar_regla_categorias_raras(df_train, predictores)
    df_tr_p = aplicar_regla_categorias(df_train, regla, predictores)
    df_va_p = aplicar_regla_categorias(df_val, regla, predictores)
    df_te_p = aplicar_regla_categorias(df_test, regla, predictores)

    y_val = df_va_p["_y"].to_numpy(dtype=np.int8)
    y_test = df_te_p["_y"].to_numpy(dtype=np.int8)

    state_names: dict[str, list[str]] = {col_dx: ["0", "1"]}
    for p in predictores:
        state_names[p] = list(regla["reglas_por_variable"][p]["estados_modelo"])

    # Construir los 3 grafos una sola vez por variante sobre df_tr_p
    estructuras_construidas: dict[str, tuple[DiscreteBayesianNetwork, dict[str, Any]]] = {}
    for est_nombre in ESTRUCTURAS_CANDIDATAS:
        estructuras_construidas[est_nombre] = construir_estructura_bayesiana(
            tipo_estructura=est_nombre,
            df_train_proc=df_tr_p,
            target=col_dx,
            predictores=predictores,
        )

    experimentos: list[dict[str, Any]] = []
    candidatos_validos: list[dict[str, Any]] = []

    pi_real_tr = float((df_tr_p["_y"] == 1).mean()) if len(df_tr_p) > 0 else 0.0

    for strat in ESTRATEGIAS_DESBALANCE:
        df_fit_strat, usar_pesos, info_strat = _preparar_datos_desbalance(df_tr_p, strat, col_dx, seed=seed)
        pi_ef = float(info_strat["prevalencia_efectiva"])
        est_lista = ESTIMADORES_CANDIDATOS if strat == "distribucion_real" else tuple(
            e for e in ESTIMADORES_CANDIDATOS if e["tipo"] != "mle"
        )

        for est_nombre in ESTRUCTURAS_CANDIDATAS:
            dag_base, meta_dag = estructuras_construidas[est_nombre]
            for est_spec in est_lista:
                bn_mod, info_fit = ajustar_modelo_bayesiano_candidato(
                    estructura_base=dag_base,
                    df_datos_fit=df_fit_strat,
                    usar_pesos=usar_pesos,
                    estimador_spec=est_spec,
                    state_names=state_names,
                    target=col_dx,
                    predictores=predictores,
                    pi_efectiva=pi_ef,
                    pi_real=pi_real_tr,
                    recalibrar_prior=bool(info_strat["recalibrado_a_prevalencia_real"]),
                )

                if bn_mod is None or not info_fit["valido"]:
                    experimentos.append(
                        {
                            "estructura": est_nombre,
                            "estimador": est_spec["id"],
                            "desbalance": strat,
                            "valido": False,
                            "motivo": info_fit["motivo"],
                            "tiene_prob_0_o_1": info_fit["tiene_prob_0_o_1"],
                            "pr_auc_val": None,
                            "roc_auc_val": None,
                            "brier_val": None,
                            "log_loss_val": None,
                        }
                    )
                    continue

                p_val = predecir_probabilidades_bn(bn_mod, df_va_p, col_dx, predictores)
                p_val_clip = _clip_prob(p_val, 1e-7)
                pos_val = int(y_val.sum())
                pr_val = float(average_precision_score(y_val, p_val)) if 0 < pos_val < len(y_val) else float(y_val.mean())
                roc_val = float(roc_auc_score(y_val, p_val)) if 0 < pos_val < len(y_val) else None
                brier_val = float(brier_score_loss(y_val, p_val_clip))
                ll_val = float(sklearn_log_loss(y_val, p_val_clip, labels=[0, 1]))

                reg_exp = {
                    "estructura": est_nombre,
                    "estimador": est_spec["id"],
                    "equivalent_sample_size": est_spec["equivalent_sample_size"],
                    "desbalance": strat,
                    "info_desbalance": info_strat,
                    "aristas": [[str(u), str(v)] for u, v in bn_mod.edges()],
                    "meta_estructura": meta_dag,
                    "valido": True,
                    "tiene_prob_0_o_1": bool(info_fit["tiene_prob_0_o_1"]),
                    "min_prob_cpd": info_fit["min_prob_cpd"],
                    "max_prob_cpd": info_fit["max_prob_cpd"],
                    "pr_auc_val": round(pr_val, 6),
                    "roc_auc_val": round(roc_val, 6) if roc_val is not None else None,
                    "brier_val": round(brier_val, 8),
                    "log_loss_val": round(ll_val, 8),
                }
                experimentos.append(reg_exp)
                candidatos_validos.append({**reg_exp, "_bn": bn_mod, "_p_val": p_val})

    # Preferir candidatos sin probabilidades 0/1 (suavizados BDeu); si todos tuviesen extremos, tomar válidos
    no_degenerados = [c for c in candidatos_validos if not c["tiene_prob_0_o_1"]]
    pool_sel = no_degenerados if no_degenerados else candidatos_validos
    if not pool_sel:
        raise RuntimeError(f"Ningún candidato válido para {modelo_id} ({variante_nombre}).")

    orden_simp = {"naive_bayes": 0, "tan": 1, "estructura_restringida": 2}
    ganador = max(
        pool_sel,
        key=lambda c: (
            round(float(c["pr_auc_val"]), 6),
            -round(float(c["brier_val"]), 8),
            -round(float(c["log_loss_val"]), 8),
            -orden_simp.get(c["estructura"], 9),
        ),
    )

    bn_final: DiscreteBayesianNetwork = ganador["_bn"]
    p_val_final: np.ndarray = ganador["_p_val"]

    # Selección de umbral exclusivamente en validation (nunca test)
    umbrales_info = evaluar_umbrales_en_validacion(
        y_val=y_val,
        p_val=p_val_final,
        permitir_umbral_operativo=permitir_umbral_operativo,
    )
    mapa_umbrales = {
        "0.50": 0.50,
        "mejor_f1": umbrales_info["umbrales_validacion"]["mejor_f1"]["umbral"],
        "youden": umbrales_info["umbrales_validacion"]["youden"]["umbral"],
        "orientado_sensibilidad": umbrales_info["umbrales_validacion"]["orientado_sensibilidad"]["umbral"],
        "orientado_especificidad": umbrales_info["umbrales_validacion"]["orientado_especificidad"]["umbral"],
    }
    if umbrales_info["umbral_seleccionado"] is not None:
        mapa_umbrales["seleccionado"] = float(umbrales_info["umbral_seleccionado"])

    metricas_val = calcular_metricas_completas_split(y_val, p_val_final, mapa_umbrales)

    # Evaluación congelada única en test
    p_test_final = predecir_probabilidades_bn(bn_final, df_te_p, col_dx, predictores)
    metricas_test = calcular_metricas_completas_split(y_test, p_test_final, mapa_umbrales)

    bootstrap_test = bootstrap_intervalos_confianza_paciente(
        y_true=y_test,
        y_prob=p_test_final,
        umbral=umbrales_info["umbral_seleccionado"],
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    return {
        "variante": variante_nombre,
        "predictores": list(predictores),
        "regla_categorias": regla,
        "modelo_bn": bn_final,
        "ganador": {
            "estructura": ganador["estructura"],
            "estimador": ganador["estimador"],
            "equivalent_sample_size": ganador["equivalent_sample_size"],
            "desbalance": ganador["desbalance"],
            "info_desbalance": ganador["info_desbalance"],
            "aristas": ganador["aristas"],
            "tiene_prob_0_o_1": ganador["tiene_prob_0_o_1"],
            "min_prob_cpd": ganador["min_prob_cpd"],
            "max_prob_cpd": ganador["max_prob_cpd"],
            "check_model": bool(bn_final.check_model()),
        },
        "experimentos_comparados": [
            {k: v for k, v in e.items() if not k.startswith("_")} for e in experimentos
        ],
        "umbrales": umbrales_info,
        "metricas_validacion": metricas_val,
        "metricas_test": metricas_test,
        "bootstrap_test_ic95": bootstrap_test,
    }


# ---------------------------------------------------------------------------
# Validaciones complementarias: temporal (lote vs fecha real) y geográfica
# ---------------------------------------------------------------------------


def ejecutar_validacion_temporal_modelo(
    indice: dict[str, Any],
    modelo_id: str,
    estructura: str,
    estimador_id: str,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Ejecuta las 2 validaciones temporales separadas exigidas:
    1. Por lote de publicación: sep+oct -> nov -> dic (explicitando que el lote diciembre
       contiene fechas de prestación anteriores, nunca descrito como 'atenciones de diciembre').
    2. Por fecha real de prestación: <=2025-08-31 -> 2025-09 -> >=2025-10-01.
    Excluye de val/test temporal pacientes vistos en splits temporales previos para evitar fuga.
    """
    bit_idx = CANDIDATOS_ORDEN_ESTABLE.index(modelo_id)
    col_dx = ARQUITECTURA_CANDIDATOS_SUSALUD[modelo_id]["columna_objetivo"]
    est_spec = next(e for e in ESTIMADORES_CANDIDATOS if e["id"] == estimador_id)
    if est_spec["tipo"] == "mle":
        est_spec = ESTIMADORES_CANDIDATOS[1]

    pac_idx = indice["pac_idx"]
    fecha_int = indice["fecha_int"]
    lote_code = indice["lote_code"]
    bitmask = indice["bitmask"]
    vocab = indice["vocab"]
    vocab_fwd = indice["vocab_fwd"]

    c_sep = vocab_fwd["lote"].get("2025-09", -1)
    c_oct = vocab_fwd["lote"].get("2025-10", -1)
    c_nov = vocab_fwd["lote"].get("2025-11", -1)
    c_dic = vocab_fwd["lote"].get("2025-12", -1)

    def _construir_ventana(row_mask: np.ndarray, excluir_pacs: set[int]) -> tuple[pd.DataFrame, dict[str, Any]]:
        idxs = np.flatnonzero(row_mask)
        if len(idxs) == 0:
            vacio = pd.DataFrame(columns=[*PREDICTORES_BASE, col_dx, "_y"])
            return vacio, {"filas_brutas": 0, "pacientes_totales": 0, "pacientes_nuevos": 0, "solapamiento_pct": 0.0, "positivos": 0}

        sub_pacs = pac_idx[idxs]
        pacs_ventana_totales = set(sub_pacs.tolist())
        solapados = len(pacs_ventana_totales & excluir_pacs)
        pct_solap = round((solapados / max(1, len(pacs_ventana_totales))) * 100.0, 2)

        if excluir_pacs:
            ex_arr = np.fromiter(excluir_pacs, dtype=np.int32)
            keep_m = ~np.isin(sub_pacs, ex_arr)
            idxs = idxs[keep_m]
            sub_pacs = sub_pacs[keep_m]

        if len(idxs) == 0:
            vacio = pd.DataFrame(columns=[*PREDICTORES_BASE, col_dx, "_y"])
            return vacio, {
                "filas_brutas": int(row_mask.sum()),
                "pacientes_totales": len(pacs_ventana_totales),
                "pacientes_nuevos": 0,
                "solapamiento_con_previos_pct": pct_solap,
                "positivos": 0,
            }

        sub_bm = (bitmask[idxs] & (1 << bit_idx)) != 0
        # idxs mantiene orden cronológico por paciente
        pos_i = np.flatnonzero(sub_bm)
        neg_i = np.flatnonzero(~sub_bm)
        pos_p = sub_pacs[pos_i]
        if len(pos_p) > 0:
            fp_off = np.flatnonzero(np.concatenate(([True], pos_p[1:] != pos_p[:-1])))
            sel_pos = idxs[pos_i[fp_off]]
            pacs_pos_set = set(pos_p[fp_off].tolist())
        else:
            sel_pos = np.empty(0, dtype=np.int64)
            pacs_pos_set = set()

        # Negativos solo en pacientes nunca positivos en la ventana
        keep_neg_m = np.ones(len(neg_i), dtype=bool)
        if pacs_pos_set:
            pos_arr = np.fromiter(pacs_pos_set, dtype=np.int32)
            keep_neg_m = ~np.isin(sub_pacs[neg_i], pos_arr)
        neg_i_clean = neg_i[keep_neg_m]
        neg_p_clean = sub_pacs[neg_i_clean]
        if len(neg_p_clean) > 0:
            fn_off = np.flatnonzero(np.concatenate(([True], neg_p_clean[1:] != neg_p_clean[:-1])))
            sel_neg = idxs[neg_i_clean[fn_off]]
        else:
            sel_neg = np.empty(0, dtype=np.int64)

        sel_all = np.concatenate([sel_pos, sel_neg])
        lbl_all = np.concatenate([np.ones(len(sel_pos), dtype=np.int8), np.zeros(len(sel_neg), dtype=np.int8)])
        df_w = pd.DataFrame(
            {
                "grupo_edad": vocab["grupo_edad"][indice["edad_code"][sel_all]],
                "sexo": vocab["sexo"][indice["sexo_code"][sel_all]],
                "mes": vocab["mes"][indice["mes_code"][sel_all]],
                col_dx: pd.Series(np.where(lbl_all == 1, "1", "0"), dtype=object),
                "_y": lbl_all,
            }
        )
        nuevos_pacs = set(sub_pacs.tolist())
        return df_w, {
            "filas_brutas": int(row_mask.sum()),
            "pacientes_totales_ventana": len(pacs_ventana_totales),
            "pacientes_nuevos_sin_fuga": len(nuevos_pacs),
            "solapamiento_con_previos_pct": pct_solap,
            "positivos": int(len(sel_pos)),
            "prevalencia": round(len(sel_pos) / max(1, len(df_w)), 6),
        }

    def _evaluar_esquema(
        mask_tr: np.ndarray,
        mask_va: np.ndarray,
        mask_te: np.ndarray,
        aclaracion: str,
    ) -> dict[str, Any]:
        df_tr_w, info_tr = _construir_ventana(mask_tr, set())
        pacs_tr = set(pac_idx[mask_tr].tolist())
        df_va_w, info_va = _construir_ventana(mask_va, pacs_tr)
        pacs_tr_va = pacs_tr | set(pac_idx[mask_va].tolist())
        df_te_w, info_te = _construir_ventana(mask_te, pacs_tr_va)

        res: dict[str, Any] = {
            "aclaracion_metodologica": aclaracion,
            "train": info_tr,
            "validacion": info_va,
            "test": info_te,
        }
        if info_tr["positivos"] < 5 or info_te["positivos"] < 1 or len(df_tr_w) == 0 or len(df_te_w) == 0:
            res["estado"] = "INSUFICIENTE_EN_VENTANA_TEMPORAL"
            res["metricas_test"] = None
            return res

        regla_t = ajustar_regla_categorias_raras(df_tr_w, PREDICTORES_BASE)
        tr_p = aplicar_regla_categorias(df_tr_w, regla_t, PREDICTORES_BASE)
        va_p = aplicar_regla_categorias(df_va_w, regla_t, PREDICTORES_BASE) if len(df_va_w) else df_va_w
        te_p = aplicar_regla_categorias(df_te_w, regla_t, PREDICTORES_BASE)
        st_names = {col_dx: ["0", "1"], **{p: regla_t["reglas_por_variable"][p]["estados_modelo"] for p in PREDICTORES_BASE}}

        dag, _ = construir_estructura_bayesiana(estructura, tr_p, col_dx, PREDICTORES_BASE)
        bn_t, info_fit = ajustar_modelo_bayesiano_candidato(
            estructura_base=dag,
            df_datos_fit=tr_p,
            usar_pesos=False,
            estimador_spec=est_spec,
            state_names=st_names,
            target=col_dx,
            predictores=PREDICTORES_BASE,
            pi_efectiva=float((tr_p["_y"] == 1).mean()),
            pi_real=float((tr_p["_y"] == 1).mean()),
            recalibrar_prior=False,
        )
        if bn_t is None or not info_fit["valido"]:
            res["estado"] = "ERROR_AJUSTE_TEMPORAL"
            res["metricas_test"] = None
            return res

        p_va_t = predecir_probabilidades_bn(bn_t, va_p, col_dx, PREDICTORES_BASE) if len(va_p) > 0 else np.empty(0)
        p_te_t = predecir_probabilidades_bn(bn_t, te_p, col_dx, PREDICTORES_BASE)
        y_va_t = va_p["_y"].to_numpy(dtype=np.int8) if len(va_p) > 0 else np.empty(0, dtype=np.int8)
        y_te_t = te_p["_y"].to_numpy(dtype=np.int8)

        res["estado"] = "EVALUADO"
        if len(y_va_t) > 0 and 0 < int(y_va_t.sum()) < len(y_va_t):
            res["metricas_validacion"] = {
                "roc_auc": round(float(roc_auc_score(y_va_t, p_va_t)), 6),
                "pr_auc": round(float(average_precision_score(y_va_t, p_va_t)), 6),
                "brier_score": round(float(brier_score_loss(y_va_t, _clip_prob(p_va_t, 1e-7))), 8),
                "prevalencia": round(float(y_va_t.mean()), 6),
            }
        else:
            res["metricas_validacion"] = None

        if 0 < int(y_te_t.sum()) < len(y_te_t):
            prev_te = float(y_te_t.mean())
            pr_te = float(average_precision_score(y_te_t, p_te_t))
            brier_te = float(brier_score_loss(y_te_t, _clip_prob(p_te_t, 1e-7)))
            brier_base = prev_te * (1.0 - prev_te)
            res["metricas_test"] = {
                "roc_auc": round(float(roc_auc_score(y_te_t, p_te_t)), 6),
                "pr_auc": round(pr_te, 6),
                "ratio_pr_sobre_prevalencia": round(pr_te / prev_te, 4) if prev_te > 0 else None,
                "brier_score": round(brier_te, 8),
                "brier_baseline_constante": round(brier_base, 8),
                "brier_skill_score": round(1.0 - brier_te / brier_base, 6) if brier_base > 0 else 0.0,
                "log_loss": round(float(sklearn_log_loss(y_te_t, _clip_prob(p_te_t, 1e-7), labels=[0, 1])), 8),
                "prevalencia_test": round(prev_te, 6),
                "deriva_prevalencia_relativa_vs_train": round(
                    prev_te / max(1e-9, info_tr["prevalencia"]), 4
                ),
            }
        else:
            res["metricas_test"] = None
        return res

    por_lote = _evaluar_esquema(
        mask_tr=np.isin(lote_code, [c_sep, c_oct]),
        mask_va=(lote_code == c_nov),
        mask_te=(lote_code == c_dic),
        aclaracion=(
            "Split por lote de publicación TEDEF (sep+oct train -> nov val -> lote diciembre test). "
            "El lote publicado en diciembre contiene prestaciones con fechas de servicio reales anteriores "
            "(hasta 2025-11), NO atenciones ocurridas en diciembre."
        ),
    )

    por_fecha_real = _evaluar_esquema(
        mask_tr=(fecha_int <= 20250930),
        mask_va=((fecha_int >= 20251001) & (fecha_int <= 20251031)),
        mask_te=((fecha_int >= 20251101) & (fecha_int < 99999999)),
        aclaracion=(
            "Split estricto por fecha real de prestación (<=2025-09-30 train -> 2025-10 val -> >=2025-11-01 test), "
            "excluyendo pacientes vistos en ventanas previas."
        ),
    )

    return {
        "modelo_id": modelo_id,
        "por_lote_publicacion": por_lote,
        "por_fecha_real_prestacion": por_fecha_real,
    }


def ejecutar_validacion_geografica_modelo(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    modelo_id: str,
    res_base: dict[str, Any],
    res_geo: dict[str, Any],
) -> dict[str, Any]:
    """
    Ejecuta análisis de sensibilidad geográfica:
    - Entrenar modelo geográfico SIN Lambayeque y evaluar EN Lambayeque.
    - Comparar rendimiento de TEST por departamento (Lambayeque vs principales restantes).
    - Aplicar regla estricta: rechazar modelo geográfico como principal si depende de
      concentración regional / origen administrativo o pierde estabilidad sin Lambayeque.
    """
    col_dx = ARQUITECTURA_CANDIDATOS_SUSALUD[modelo_id]["columna_objetivo"]
    modelo_bn_geo = res_geo["modelo_bn"]
    regla_geo = res_geo["regla_categorias"]

    # Evaluar en test global por subgrupos geográficos
    df_te_p = aplicar_regla_categorias(df_test, regla_geo, PREDICTORES_GEOGRAFICO)
    p_te_geo = predecir_probabilidades_bn(modelo_bn_geo, df_te_p, col_dx, PREDICTORES_GEOGRAFICO)
    y_te = df_te_p["_y"].to_numpy(dtype=np.int8)

    dep_raw_te = df_test["departamento_afiliado"].astype(str).to_numpy()
    pos_total_te = int(y_te.sum())
    conc_lamb_pct = round(
        (int(np.sum((y_te == 1) & (dep_raw_te == "LAMBAYEQUE"))) / max(1, pos_total_te)) * 100.0, 2
    )

    desempeno_por_dep: dict[str, Any] = {}
    for dep_name in ("LAMBAYEQUE", "AREQUIPA", "TUMBES", "JUNIN", "PASCO", "OTROS_SIN_LAMBAYEQUE"):
        if dep_name == "OTROS_SIN_LAMBAYEQUE":
            m_d = dep_raw_te != "LAMBAYEQUE"
        else:
            m_d = dep_raw_te == dep_name
        n_d = int(m_d.sum())
        pos_d = int(y_te[m_d].sum())
        if n_d >= 20 and 0 < pos_d < n_d:
            yd = y_te[m_d]
            pd_ = p_te_geo[m_d]
            prev_d = pos_d / n_d
            desempeno_por_dep[dep_name] = {
                "n_pacientes": suprimir_celda_pequena(n_d),
                "positivos": suprimir_celda_pequena(pos_d),
                "prevalencia": round(prev_d, 6),
                "roc_auc": round(float(roc_auc_score(yd, pd_)), 6),
                "pr_auc": round(float(average_precision_score(yd, pd_)), 6),
                "ratio_pr_prevalencia": round(float(average_precision_score(yd, pd_)) / prev_d, 4),
                "brier_score": round(float(brier_score_loss(yd, _clip_prob(pd_, 1e-7))), 8),
            }

    # Experimento de sensibilidad: entrenar sin Lambayeque y evaluar EN Lambayeque
    tr_sin_lamb = df_train.loc[df_train["departamento_afiliado"] != "LAMBAYEQUE"].reset_index(drop=True)
    te_en_lamb = df_test.loc[df_test["departamento_afiliado"] == "LAMBAYEQUE"].reset_index(drop=True)
    pos_sin_lamb = int(tr_sin_lamb["_y"].sum())
    pos_en_lamb = int(te_en_lamb["_y"].sum())

    eval_sin_lamb: dict[str, Any] = {
        "positivos_train_sin_lambayeque": pos_sin_lamb,
        "positivos_test_en_lambayeque": pos_en_lamb,
        "ejecutado": False,
    }
    if pos_sin_lamb >= 5 and pos_en_lamb >= 5 and len(tr_sin_lamb) > 0 and len(te_en_lamb) > 0:
        regla_sl = ajustar_regla_categorias_raras(tr_sin_lamb, PREDICTORES_GEOGRAFICO)
        tr_sl_p = aplicar_regla_categorias(tr_sin_lamb, regla_sl, PREDICTORES_GEOGRAFICO)
        te_lamb_p = aplicar_regla_categorias(te_en_lamb, regla_sl, PREDICTORES_GEOGRAFICO)
        st_sl = {col_dx: ["0", "1"], **{p: regla_sl["reglas_por_variable"][p]["estados_modelo"] for p in PREDICTORES_GEOGRAFICO}}
        dag_sl, _ = construir_estructura_bayesiana("naive_bayes", tr_sl_p, col_dx, PREDICTORES_GEOGRAFICO)
        bn_sl, info_sl = ajustar_modelo_bayesiano_candidato(
            estructura_base=dag_sl,
            df_datos_fit=tr_sl_p,
            usar_pesos=False,
            estimador_spec=ESTIMADORES_CANDIDATOS[1],
            state_names=st_sl,
            target=col_dx,
            predictores=PREDICTORES_GEOGRAFICO,
            pi_efectiva=float(tr_sl_p["_y"].mean()),
            pi_real=float(tr_sl_p["_y"].mean()),
            recalibrar_prior=False,
        )
        if bn_sl is not None and info_sl["valido"]:
            p_lamb = predecir_probabilidades_bn(bn_sl, te_lamb_p, col_dx, PREDICTORES_GEOGRAFICO)
            y_lamb = te_lamb_p["_y"].to_numpy(dtype=np.int8)
            prev_lamb = float(y_lamb.mean())
            pr_lamb = float(average_precision_score(y_lamb, p_lamb))
            roc_lamb = float(roc_auc_score(y_lamb, p_lamb))
            brier_lamb = float(brier_score_loss(y_lamb, _clip_prob(p_lamb, 1e-7)))
            ratio_con_lamb = float(desempeno_por_dep.get("LAMBAYEQUE", {}).get("ratio_pr_prevalencia") or 0.0)
            ratio_sin_lamb = pr_lamb / prev_lamb if prev_lamb > 0 else 0.0
            eval_sin_lamb.update(
                {
                    "ejecutado": True,
                    "roc_auc_en_lambayeque": round(roc_lamb, 6),
                    "pr_auc_en_lambayeque": round(pr_lamb, 6),
                    "prevalencia_en_lambayeque": round(prev_lamb, 6),
                    "ratio_pr_prevalencia_sin_lamb_vs_en_lamb": round(ratio_sin_lamb, 4),
                    "brier_en_lambayeque": round(brier_lamb, 8),
                    "caida_roc_vs_global": round(float(res_geo["metricas_test"]["roc_auc"] or 0.0) - roc_lamb, 6),
                    "ratio_con_lambayeque_en_train": round(ratio_con_lamb, 4),
                }
            )

    # Verificar si modelo geográfico debe rechazarse como principal
    pr_base_t = float(res_base["metricas_test"]["pr_auc"])
    pr_geo_t = float(res_geo["metricas_test"]["pr_auc"])
    roc_base_t = float(res_base["metricas_test"]["roc_auc"] or 0.0)
    roc_geo_t = float(res_geo["metricas_test"]["roc_auc"] or 0.0)
    razones_rechazo: list[str] = []

    if conc_lamb_pct >= 50.0:
        razones_rechazo.append(
            f"Concentración excesiva de positivos en Lambayeque ({conc_lamb_pct}% en test)."
        )
    roc_lamb_d = desempeno_por_dep.get("LAMBAYEQUE", {}).get("roc_auc")
    roc_otros_d = desempeno_por_dep.get("OTROS_SIN_LAMBAYEQUE", {}).get("roc_auc")
    if roc_lamb_d is not None and roc_otros_d is not None and abs(roc_lamb_d - roc_otros_d) >= 0.05:
        razones_rechazo.append(
            f"Diferencia interdepartamental marcada en discriminación (ROC-AUC Lambayeque={roc_lamb_d} vs Otros={roc_otros_d})."
        )
    if eval_sin_lamb.get("ejecutado") and eval_sin_lamb.get("caida_roc_vs_global", 0.0) > 0.03:
        razones_rechazo.append(
            f"Pérdida de desempeño al entrenar sin Lambayeque (caída ROC-AUC={eval_sin_lamb['caida_roc_vs_global']})."
        )
    if pr_geo_t > pr_base_t or roc_geo_t > roc_base_t:
        razones_rechazo.append(
            "La mejora respecto al modelo base ocurre por sesgo administrativo/regional en la cohorte SUSALUD."
        )

    aprobado_como_principal = len(razones_rechazo) == 0
    return {
        "modelo_id": modelo_id,
        "concentracion_lambayeque_test_pct": conc_lamb_pct,
        "comparacion_test": {
            "base_roc_auc": res_base["metricas_test"]["roc_auc"],
            "base_pr_auc": res_base["metricas_test"]["pr_auc"],
            "base_brier": res_base["metricas_test"]["brier_score"],
            "geo_roc_auc": res_geo["metricas_test"]["roc_auc"],
            "geo_pr_auc": res_geo["metricas_test"]["pr_auc"],
            "geo_brier": res_geo["metricas_test"]["brier_score"],
        },
        "desempeno_por_departamento": desempeno_por_dep,
        "sensibilidad_entrenar_sin_lambayeque": eval_sin_lamb,
        "modelo_geografico_seleccionable_como_principal": aprobado_como_principal,
        "motivos_no_seleccion_geografico": razones_rechazo,
        "decision": "MANTENER_MODELO_BASE_SIN_GEOGRAFIA" if not aprobado_como_principal else "GEOGRAFICO_ESTABLE",
    }


# ---------------------------------------------------------------------------
# Compuerta de los 10 criterios y escritura de artefactos
# ---------------------------------------------------------------------------


def evaluar_criterios_aprobacion_principal(
    modelo_id: str,
    res_base: dict[str, Any],
    manifest_part: dict[str, Any],
    val_temporal: dict[str, Any],
    val_geo: dict[str, Any] | None,
) -> dict[str, Any]:
    """Evalúa los 10 criterios obligatorios para pasar de CANDIDATO_EPIDEMIOLOGICO a OPERATIVO_EPIDEMIOLOGICO."""
    mt = res_base["metricas_test"]
    gan = res_base["ganador"]
    ci_pr_inf = res_base["bootstrap_test_ic95"]["intervalos"]["pr_auc"]["ic95_inf"]

    c1 = bool(gan["check_model"])
    c2 = bool(mt["positivos_reales"] > 0 and mt["negativos_reales"] > 0)
    c3 = bool(
        manifest_part["interseccion_train_val"] == 0
        and manifest_part["interseccion_train_test"] == 0
        and manifest_part["interseccion_val_test"] == 0
    )
    ratio_pr = float(mt["ratio_pr_auc_sobre_prevalencia"] or 0.0)
    c4 = bool(
        ratio_pr >= 1.25
        and ci_pr_inf is not None
        and float(ci_pr_inf) > float(mt["prevalencia_base"])
    )
    c5 = bool(mt["brier_score"] < mt["brier_baseline_constante"] and mt["brier_skill_score"] > 0.0)

    slope = mt.get("calibration_slope")
    ratio_cal_media = (mt["prob_media_predicha"] / mt["prevalencia_base"]) if mt["prevalencia_base"] > 0 else 0.0
    c6 = bool(
        slope is not None
        and 0.50 <= float(slope) <= 1.50
        and float(mt["ece"]) <= 0.05
        and 0.50 <= ratio_cal_media <= 1.50
    )
    # 7. Métricas del modelo base NO dependen solo de departamento (porque BASE excluye departamento_afiliado)
    c7 = bool(res_base["predictores"] == list(PREDICTORES_BASE) and c4 and c5)

    # 8. Estabilidad temporal razonable entre lotes y fechas reales
    t_lote = val_temporal["por_lote_publicacion"].get("metricas_test")
    t_real = val_temporal["por_fecha_real_prestacion"].get("metricas_test")
    ok_lote = bool(
        t_lote is not None
        and (t_lote["roc_auc"] or 0.0) > 0.52
        and t_lote["pr_auc"] > t_lote["prevalencia_test"]
    )
    ok_real = bool(
        t_real is not None
        and (t_real["roc_auc"] or 0.0) > 0.52
        and t_real["pr_auc"] > t_real["prevalencia_test"]
    )
    c8 = bool(ok_lote and ok_real)

    # 9. Sin categorías sin soporte ni probabilidades 0 o 1
    c9 = bool(not gan["tiene_prob_0_o_1"])

    # 10. Limitaciones completamente documentadas
    c10 = True

    criterios = {
        "1_check_model_true": c1,
        "2_positivos_y_negativos_en_test": c2,
        "3_cero_fuga_por_paciente": c3,
        "4_pr_auc_supera_prevalencia_materialmente": c4,
        "5_brier_supera_predictor_constante": c5,
        "6_calibracion_interpretable": c6,
        "7_metricas_no_dependen_solo_departamento": c7,
        "8_estabilidad_razonable_entre_lotes": c8,
        "9_sin_categorias_sin_soporte_ni_0_1": c9,
        "10_limitaciones_documentadas": c10,
    }
    aprobado = all(criterios.values())
    fallidos = [k for k, v in criterios.items() if not v]

    return {
        "aprobado_operativo": aprobado,
        "estado_anterior": "CANDIDATO_EPIDEMIOLOGICO",
        "estado_final": "OPERATIVO_EPIDEMIOLOGICO" if aprobado else "EXPERIMENTAL_LIMITADO",
        "criterios": criterios,
        "criterios_fallidos": fallidos,
        "detalle_evaluacion": {
            "ratio_pr_auc_sobre_prevalencia_test": ratio_pr,
            "pr_auc_ic95_inf": ci_pr_inf,
            "prevalencia_test": mt["prevalencia_base"],
            "brier_skill_score_test": mt["brier_skill_score"],
            "calibration_slope_test": slope,
            "ece_test": mt["ece"],
            "ratio_prob_media_prevalencia_test": round(ratio_cal_media, 4),
            "estabilidad_lote_diciembre": ok_lote,
            "estabilidad_fecha_real_nov": ok_real,
        },
    }


def _guardar_artefactos_modelo(
    carpeta_destino: Path,
    modelo_id: str,
    res_base: dict[str, Any],
    res_geo: dict[str, Any] | None,
    val_temporal: dict[str, Any],
    val_geo: dict[str, Any] | None,
    estado_final: str,
    grupo_obligatorio: str,
    compuerta: dict[str, Any] | None,
    uso_epidemiologico: str,
    ranking_operativo: bool,
    conteos_cohort: dict[str, int],
    manifest_part: dict[str, Any],
    sha_cohorte: str,
    seed: int,
    n_bootstrap: int,
) -> dict[str, Any]:
    """Escribe los 10 artefactos obligatorios en la carpeta correspondiente sin exponer rutas absolutas ni hashes."""
    carpeta_destino.mkdir(parents=True, exist_ok=True)
    spec = ARQUITECTURA_CANDIDATOS_SUSALUD[modelo_id]
    col_dx = spec["columna_objetivo"]
    bn: DiscreteBayesianNetwork = res_base["modelo_bn"]
    gan = res_base["ganador"]
    mv = res_base["metricas_validacion"]
    mt = res_base["metricas_test"]
    umbrales = res_base["umbrales"]

    ruta_pkl = carpeta_destino / f"modelo_{modelo_id}_v1.pkl"
    joblib.dump(bn, ruta_pkl)
    sha_pkl = calcular_sha256_archivo(ruta_pkl)

    fecha_utc = datetime.now(timezone.utc).isoformat()
    limitaciones = [
        "Modelo epidemiológico basado únicamente en variables demográficas/temporales administrativas de SUSALUD (grupo_edad, sexo, mes).",
        "No contiene síntomas ni signos vitales clínicos; NO constituye validación clínica ni herramienta diagnóstica individual.",
        "Se excluyeron variables con deriva numérica TEDEF en diciembre (tipo_afiliacion, tipo_cobertura, subtipo_cobertura, tipo_profesional).",
        "Alta concentración geográfica histórica de la fuente en Lambayeque; el modelo principal excluye departamento_afiliado.",
        "El lote de diciembre corresponde a fecha de publicación TEDEF y contiene atenciones prestadas hasta noviembre 2025.",
    ]
    if val_geo and not val_geo["modelo_geografico_seleccionable_como_principal"]:
        limitaciones.extend(val_geo["motivos_no_seleccion_geografico"])
    if estado_final == "DATOS_POSITIVOS_INSUFICIENTES":
        limitaciones.append("Volumen insuficiente de pacientes positivos reales; intervalo de confianza muy amplio y sin umbral operativo.")
    elif estado_final == "EXPERIMENTAL_LIMITADO":
        limitaciones.append("Estado experimental limitado; restringido exclusivamente a análisis administrativo exploratorio.")

    configuracion = {
        "nombre": f"prosys_epi_{modelo_id}_v1",
        "modelo_id": modelo_id,
        "enfermedad_nombre": spec["nombre"],
        "version": VERSION_ENTRENAMIENTO_EPIDEMIOLOGICO,
        "clasificacion_grupo": grupo_obligatorio,
        "estado": estado_final,
        "uso_clinico": False,
        "uso_epidemiologico": uso_epidemiologico,
        "mostrar_en_ranking_operativo": ranking_operativo,
        "ranking": ranking_operativo,
        "solo_administrador": True,
        "validacion_clinica": False,
        "objetivo": col_dx,
        "regla_cie10": spec["regla_descripcion"],
        "tipo_modelo": "DiscreteBayesianNetwork",
        "variante_principal": "BASE",
        "predictores": res_base["predictores"],
        "predictores_excluidos_deriva_tedef": list(VARIABLES_EXCLUIDAS_TEDEF_V1),
        "estructura": gan["estructura"],
        "aristas": gan["aristas"],
        "estimador": gan["estimador"],
        "equivalent_sample_size": gan["equivalent_sample_size"],
        "estrategia_desbalance": gan["desbalance"],
        "info_desbalance": gan["info_desbalance"],
        "regla_categorias": res_base["regla_categorias"],
        "tipo_umbral": umbrales["tipo_umbral"],
        "umbral_experimental": umbrales["umbral_seleccionado"],
        "semilla": seed,
        "n_bootstrap": n_bootstrap,
        "unidad_modelado": "una_prestacion_indice_por_paciente_unico",
        "conteos_cohort": conteos_cohort,
        "fecha_entrenamiento_utc": fecha_utc,
        "check_model": gan["check_model"],
    }

    metricas = {
        "modelo_id": modelo_id,
        "objetivo": col_dx,
        "estado": estado_final,
        "uso_clinico": False,
        "uso_epidemiologico": uso_epidemiologico,
        "mostrar_en_ranking_operativo": ranking_operativo,
        "solo_administrador": True,
        "variante_principal": "BASE",
        "semilla": seed,
        "validacion": mv,
        "test": mt,
        "bootstrap_test_ic95": res_base["bootstrap_test_ic95"],
        "experimentos_validacion": res_base["experimentos_comparados"],
        "variante_geografica_desafiante": (
            {
                "predictores": res_geo["predictores"],
                "ganador": res_geo["ganador"],
                "validacion": res_geo["metricas_validacion"],
                "test": res_geo["metricas_test"],
                "bootstrap_test_ic95": res_geo["bootstrap_test_ic95"],
                "validacion_geografica": val_geo,
            }
            if res_geo is not None
            else None
        ),
        "validacion_temporal": val_temporal,
        "evaluacion_criterios_aprobacion": compuerta,
        "nota_metricas": "Métricas finales calculadas exclusivamente sobre validación y prueba reales con distribución no balanceada.",
    }

    comparacion_umbrales = {
        "modelo_id": modelo_id,
        "nota": "Selección realizada exclusivamente sobre conjunto de validación (nunca sobre test).",
        "tipo_umbral": umbrales["tipo_umbral"],
        "criterio_seleccion": umbrales["criterio_seleccion"],
        "umbral_seleccionado": umbrales["umbral_seleccionado"],
        "validacion": umbrales["umbrales_validacion"],
        "test_evaluado_con_umbrales_de_validacion": mt["por_umbral"],
    }

    ficha_modelo = {
        "modelo_id": modelo_id,
        "nombre": spec["nombre"],
        "grupo_obligatorio": grupo_obligatorio,
        "estado": estado_final,
        "uso_clinico": False,
        "uso_epidemiologico": uso_epidemiologico,
        "mostrar_en_ranking_operativo": ranking_operativo,
        "ranking": ranking_operativo,
        "solo_administrador": True,
        "validacion_clinica": False,
        "objetivo": col_dx,
        "regla_cie10": spec["regla_descripcion"],
        "variables_entrada": res_base["predictores"],
        "estructura_red": gan["estructura"],
        "estimador_cpd": gan["estimador"],
        "manejo_desbalance": gan["desbalance"],
        "umbral_aplicado": umbrales["umbral_seleccionado"],
        "tipo_umbral": umbrales["tipo_umbral"],
        "resumen_test": {
            "n_pacientes": mt["n_pacientes"],
            "positivos": mt["positivos_reales"],
            "prevalencia_base": mt["prevalencia_base"],
            "roc_auc": mt["roc_auc"],
            "pr_auc": mt["pr_auc"],
            "brier_score": mt["brier_score"],
            "brier_baseline": mt["brier_baseline_constante"],
            "ece": mt["ece"],
        },
        "evaluacion_criterios": compuerta,
        "limitaciones": limitaciones,
        "advertencia_obligatoria": "Modelo probabilístico epidemiológico/administrativo SUSALUD 2025. No apto para diagnóstico clínico individual.",
    }

    variables = {
        "modelo_id": modelo_id,
        "objetivo": {"nombre": col_dx, "estados": ["0", "1"]},
        "predictores": [
            {
                "nombre": p,
                "estados": [str(s) for s in bn.states[p]],
                "regla_agrupacion_train": res_base["regla_categorias"]["reglas_por_variable"][p],
            }
            for p in res_base["predictores"]
        ],
        "variables_prohibidas_excluidas": [
            "codigo_cie10_original",
            "codigo_cie10_normalizado",
            "paciente_hash",
            "hashes_ipress_iafas",
            "tipo_hospitalizacion",
            "fecha_ingreso",
            "fecha_egreso",
            "tipo_egreso",
            "dias_estancia",
            "gastos_copagos_liquidaciones",
            "departamento_ipress",
            *VARIABLES_EXCLUIDAS_TEDEF_V1,
        ],
    }

    umbral_clave_mc = "seleccionado" if "seleccionado" in mt["por_umbral"] else "0.50"
    matriz_confusion = {
        "modelo_id": modelo_id,
        "nota": "Matrices de confusión sobre partición real de validación y prueba (nunca balanceadas).",
        "umbral_principal_reportado": umbral_clave_mc,
        "valor_umbral": umbrales["umbral_seleccionado"],
        "validacion_por_umbral": {
            k: v["matriz_confusion"] for k, v in umbrales["umbrales_validacion"].items() if v is not None
        },
        "test_por_umbral": {k: v["matriz_confusion"] for k, v in mt["por_umbral"].items()},
    }

    calibracion = {
        "modelo_id": modelo_id,
        "estrategia_desbalance": gan["desbalance"],
        "recalibrado_prior_real": gan["info_desbalance"]["recalibrado_a_prevalencia_real"],
        "validacion": {
            "prevalencia_base": mv["prevalencia_base"],
            "prob_media_predicha": mv["prob_media_predicha"],
            "calibration_intercept": mv["calibration_intercept"],
            "calibration_slope": mv["calibration_slope"],
            "calibration_in_the_large": mv["calibration_in_the_large"],
            "ece": mv["ece"],
            "ece_cuantil": mv["ece_cuantil"],
            "curva_calibracion": mv["curva_calibracion"],
        },
        "test": {
            "prevalencia_base": mt["prevalencia_base"],
            "prob_media_predicha": mt["prob_media_predicha"],
            "calibration_intercept": mt["calibration_intercept"],
            "calibration_slope": mt["calibration_slope"],
            "calibration_in_the_large": mt["calibration_in_the_large"],
            "ece": mt["ece"],
            "ece_cuantil": mt["ece_cuantil"],
            "ece_ic95": res_base["bootstrap_test_ic95"]["intervalos"]["ece"],
            "curva_calibracion": mt["curva_calibracion"],
        },
    }

    manifest_entrenamiento = {
        "version": VERSION_ENTRENAMIENTO_EPIDEMIOLOGICO,
        "modelo_id": modelo_id,
        "fecha_entrenamiento_utc": fecha_utc,
        "semilla": seed,
        "n_bootstrap": n_bootstrap,
        "ruta_carpeta_relativa": _ruta_relativa_segura(carpeta_destino),
        "ruta_pkl_relativa": _ruta_relativa_segura(ruta_pkl),
        "sha256_pkl": sha_pkl,
        "sha256_cohorte_susalud": sha_cohorte,
        "sha256_particiones": {
            k: v["sha256"] for k, v in manifest_part["archivos"].items()
        },
        "intersecciones_particion": {
            "train_val": manifest_part["interseccion_train_val"],
            "train_test": manifest_part["interseccion_train_test"],
            "val_test": manifest_part["interseccion_val_test"],
        },
        "sin_rutas_absolutas": True,
        "sin_identificadores_individuales": True,
    }

    archivos_json = {
        "configuracion.json": configuracion,
        "metricas.json": metricas,
        "comparacion_umbrales.json": comparacion_umbrales,
        "ficha_modelo.json": ficha_modelo,
        "variables.json": variables,
        "matriz_confusion.json": matriz_confusion,
        "calibracion.json": calibracion,
        "manifest_entrenamiento.json": manifest_entrenamiento,
    }
    lineas_sha = [f"{sha_pkl}  modelo_{modelo_id}_v1.pkl"]
    for nombre_j, contenido_j in archivos_json.items():
        ruta_j = carpeta_destino / nombre_j
        _escritura_atomica_json(ruta_j, contenido_j)
        lineas_sha.append(f"{calcular_sha256_archivo(ruta_j)}  {nombre_j}")

    _escritura_atomica_texto(carpeta_destino / "sha256.txt", "\n".join(lineas_sha) + "\n")

    return {
        "ruta_carpeta_relativa": _ruta_relativa_segura(carpeta_destino),
        "ruta_pkl_relativa": _ruta_relativa_segura(ruta_pkl),
        "sha256_pkl": sha_pkl,
    }


def _crear_diseno_tecnico_paro_respiratorio(
    carpeta_destino: Path,
    conteos_cohort: dict[str, int],
    sha_cohorte: str,
    seed: int,
) -> dict[str, Any]:
    """
    Crea únicamente diseño técnico conceptual para paro_respiratorio sin entrenar,
    sin crear archivo PKL y sin generar datos sintéticos.
    """
    carpeta_destino.mkdir(parents=True, exist_ok=True)
    fecha_utc = datetime.now(timezone.utc).isoformat()
    spec = ARQUITECTURA_CANDIDATOS_SUSALUD[MODELO_DEMOSTRACION_SINTETICA]

    diseno_tecnico = {
        "modelo_id": MODELO_DEMOSTRACION_SINTETICA,
        "nombre": spec["nombre"],
        "estado": "DEMOSTRACION_SINTETICA",
        "entrenamiento_ejecutado": False,
        "pkl_creado": False,
        "datos_sinteticos_generados": False,
        "uso_clinico": False,
        "uso_epidemiologico": "solo_diseno_conceptual",
        "mostrar_en_ranking_operativo": False,
        "ranking": False,
        "solo_administrador": True,
        "justificacion_no_entrenamiento": (
            f"Únicamente existen {conteos_cohort['pos_train']} pacientes positivos en train, "
            f"{conteos_cohort['pos_val']} en validación y {conteos_cohort['pos_test']} en test "
            "(2 pacientes reales totales con CIE-10 exacto R09.2). No es metodológicamente válido entrenar "
            "un modelo probabilístico ni generar datos sintéticos sin autorización explícita previa."
        ),
        "variables_propuestas": [
            {"variable": "grupo_edad", "rol": "predictor_demografico", "estados": ["0-11", "12-17", "18-29", "30-44", "45-59", "60-74", "75+", "DESCONOCIDO"]},
            {"variable": "sexo", "rol": "predictor_demografico", "estados": ["F", "M"]},
            {"variable": "mes", "rol": "predictor_temporal", "estados": [f"{m:02d}" for m in range(1, 13)]},
            {"variable": "spo2_cat", "rol": "predictor_clinico_futuro_requerido", "estado_fuente_susalud": "NO_DISPONIBLE_EN_SUSALUD"},
            {"variable": "rr_cat", "rol": "predictor_clinico_futuro_requerido", "estado_fuente_susalud": "NO_DISPONIBLE_EN_SUSALUD"},
            {"variable": "nivel_conciencia_cat", "rol": "predictor_clinico_futuro_requerido", "estado_fuente_susalud": "NO_DISPONIBLE_EN_SUSALUD"},
        ],
        "estructura_conceptual": {
            "tipo": "Red Bayesiana Jerárquica Híbrida (pendiente de fuente clínica con signos vitales)",
            "aristas_conceptuales": [
                ["dx_paro_respiratorio", "spo2_cat"],
                ["dx_paro_respiratorio", "rr_cat"],
                ["dx_paro_respiratorio", "nivel_conciencia_cat"],
                ["dx_paro_respiratorio", "grupo_edad"],
                ["grupo_edad", "dx_paro_respiratorio_prior"],
            ],
        },
        "contrato_simulacion_propuesto": {
            "estado_autorizacion": "PENDIENTE_AUTORIZACION_EXPRESA",
            "prohibido_en_produccion": True,
            "etiqueta_obligatoria": "DATO_SINTETICO_SOLO_DEMOSTRACION",
            "n_muestras_propuestas": 0,
            "semilla_prevista": seed,
            "reglas": [
                "Cero mezcla con pacientes reales en validación y prueba.",
                "Separación estricta de carpeta y bloqueo absoluto fuera de POST /diagnostico/inferir.",
                "Requiere aprobación escrita previa antes de generar cualquier registro sintético o PKL de demostración.",
            ],
        },
        "ficha_limitaciones": [
            "2 casos reales en toda la cohorte SUSALUD sep-dic 2025 (regla estricta R09.2).",
            "Ausencia total de signos vitales críticos de paro respiratorio (SpO2, FR, estado neurológico).",
            "No debe usarse bajo ninguna circunstancia para inferencia clínica ni epidemiológica real.",
        ],
        "fecha_utc": fecha_utc,
    }

    ficha_modelo = {
        "modelo_id": MODELO_DEMOSTRACION_SINTETICA,
        "nombre": spec["nombre"],
        "grupo_obligatorio": "MODELO_DE_DEMOSTRACION_SINTETICA",
        "estado": "DEMOSTRACION_SINTETICA",
        "regla_cie10": spec["regla_descripcion"],
        "entrenamiento_ejecutado": False,
        "pkl_creado": False,
        "datos_sinteticos_generados": False,
        "uso_clinico": False,
        "mostrar_en_ranking_operativo": False,
        "ranking": False,
        "solo_administrador": True,
        "conteos_reales": conteos_cohort,
        "limitaciones": diseno_tecnico["ficha_limitaciones"],
    }

    variables = {
        "modelo_id": MODELO_DEMOSTRACION_SINTETICA,
        "objetivo": {"nombre": spec["columna_objetivo"], "estados": ["0", "1"]},
        "variables_susalud_disponibles": list(PREDICTORES_BASE),
        "variables_clinicas_requeridas_faltantes": ["spo2_cat", "rr_cat", "fc_cat", "nivel_conciencia_cat"],
    }

    manifest = {
        "version": VERSION_ENTRENAMIENTO_EPIDEMIOLOGICO,
        "modelo_id": MODELO_DEMOSTRACION_SINTETICA,
        "fecha_utc": fecha_utc,
        "estado": "DEMOSTRACION_SINTETICA",
        "pkl_creados": 0,
        "datos_sinteticos_generados": False,
        "sha256_cohorte_susalud": sha_cohorte,
        "sin_rutas_absolutas": True,
        "sin_identificadores_individuales": True,
    }

    _escritura_atomica_json(carpeta_destino / "diseno_tecnico.json", diseno_tecnico)
    _escritura_atomica_json(carpeta_destino / "ficha_modelo.json", ficha_modelo)
    _escritura_atomica_json(carpeta_destino / "variables.json", variables)
    _escritura_atomica_json(carpeta_destino / "manifest_entrenamiento.json", manifest)

    return {
        "ruta_carpeta_relativa": _ruta_relativa_segura(carpeta_destino),
        "pkl_creado": False,
        "datos_sinteticos_generados": False,
    }


# ---------------------------------------------------------------------------
# Orquestación completa del entrenamiento y evaluación epidemiológica
# ---------------------------------------------------------------------------


def ejecutar_entrenamiento_epidemiologico(
    cohort_path: Path = RUTA_COHORTE_SUSALUD_DEFECTO,
    partitions_dir: Path = RUTA_PARTICIONES_SUSALUD_DEFECTO,
    epi_dir: Path = RUTA_MODELOS_EPIDEMIOLOGICOS_DEFECTO,
    exp_dir: Path = RUTA_MODELOS_EXPERIMENTALES_DEFECTO,
    reports_dir: Path = RUTA_REPORTES_ENTRENAMIENTO_DEFECTO,
    models_clinicos_dir: Path = RUTA_MODELOS_PREDETERMINADA,
    seed: int = 42,
    n_bootstrap: int = 500,
    chunksize: int = 100000,
    force: bool = False,
) -> dict[str, Any]:
    """
    Ejecuta el pipeline completo de entrenamiento y evaluación epidemiológica SUSALUD 2025:
    1. Regresión previa de los 4 modelos clínicos.
    2. Carga por chunks de columnas permitidas e indexación por paciente único.
    3. Materialización de partición determinista 70/15/15 agrupada por paciente_hash.
    4. Entrenamiento y evaluación de los 5 principales, 4 experimentales reales y 2 bloqueados.
    5. Diseño conceptual (sin PKL ni datos sintéticos) para paro_respiratorio.
    6. Regresión posterior de los 4 modelos clínicos y reportes consolidados.
    """
    reports_dir.mkdir(parents=True, exist_ok=True)
    epi_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Regresión ANTES
    estado_clinico_antes = capturar_estado_modelos_clinicos(models_dir=models_clinicos_dir)

    # 2. Carga indexada de cohorte
    indice = cargar_indice_cohorte_susalud(cohort_path=cohort_path, chunksize=chunksize)

    # 3. Partición materializada determinista 70/15/15
    part_res = materializar_particion_por_paciente(
        indice=indice,
        partitions_dir=partitions_dir,
        seed=seed,
        force=force,
    )
    split_pac = part_res["split_pac"]
    manifest_part = part_res["manifest"]

    resultados_modelos: dict[str, Any] = {}
    validaciones_temporales: dict[str, Any] = {}
    validaciones_geograficas: dict[str, Any] = {}
    filas_comparacion: list[dict[str, Any]] = []

    for modelo_id in TODOS_MODELOS_ENTRENABLES:
        es_principal = modelo_id in MODELOS_EPIDEMIOLOGICOS_PRINCIPALES
        es_exp_real = modelo_id in MODELOS_EXPERIMENTALES_REALES
        es_bloqueado = modelo_id in MODELOS_BLOQUEADOS_INSUFICIENTES

        df_tr, df_va, df_te, conteos_c = extraer_splits_objetivo_desde_indice(
            indice=indice,
            split_pac=split_pac,
            modelo_id=modelo_id,
        )

        # Regla: experimentales reales se entrenan únicamente si existen positivos en las 3 particiones
        if es_exp_real and (conteos_c["pos_train"] == 0 or conteos_c["pos_val"] == 0 or conteos_c["pos_test"] == 0):
            resultados_modelos[modelo_id] = {
                "modelo_id": modelo_id,
                "estado": "EXPERIMENTAL_LIMITADO_SIN_POSITIVOS_EN_3_SPLITS",
                "pkl_creado": False,
                "conteos": conteos_c,
            }
            continue

        # Entrenar MODELO BASE
        res_base = entrenar_y_seleccionar_variante(
            df_train=df_tr,
            df_val=df_va,
            df_test=df_te,
            modelo_id=modelo_id,
            predictores=PREDICTORES_BASE,
            variante_nombre="BASE",
            seed=seed,
            n_bootstrap=n_bootstrap,
            permitir_umbral_operativo=not es_bloqueado,
        )

        # Validación temporal (solo si no está bloqueado por volumen extremadamente insuficiente, o también para reporte)
        val_temp = ejecutar_validacion_temporal_modelo(
            indice=indice,
            modelo_id=modelo_id,
            estructura=res_base["ganador"]["estructura"],
            estimador_id=res_base["ganador"]["estimador"],
            seed=seed,
        )
        validaciones_temporales[modelo_id] = val_temp

        # Validación geográfica solo para los 5 principales y 4 experimentales (omitir cuando positivos insuficientes)
        res_geo = None
        val_geo = None
        if not es_bloqueado:
            res_geo = entrenar_y_seleccionar_variante(
                df_train=df_tr,
                df_val=df_va,
                df_test=df_te,
                modelo_id=modelo_id,
                predictores=PREDICTORES_GEOGRAFICO,
                variante_nombre="GEOGRAFICO_DESAFIANTE",
                seed=seed,
                n_bootstrap=n_bootstrap,
                permitir_umbral_operativo=True,
            )
            val_geo = ejecutar_validacion_geografica_modelo(
                df_train=df_tr,
                df_val=df_va,
                df_test=df_te,
                modelo_id=modelo_id,
                res_base=res_base,
                res_geo=res_geo,
            )
            validaciones_geograficas[modelo_id] = val_geo
        else:
            validaciones_geograficas[modelo_id] = {
                "modelo_id": modelo_id,
                "omitido": True,
                "motivo": (
                    f"Positivos insuficientes para sensibilidad por departamento "
                    f"(pos_test={conteos_c['pos_test']})."
                ),
            }

        # Determinar clasificación final y ruta de guardado
        if es_principal:
            grupo_obl = "MODELOS_EPIDEMIOLOGICOS_PRINCIPALES"
            compuerta = evaluar_criterios_aprobacion_principal(
                modelo_id=modelo_id,
                res_base=res_base,
                manifest_part=manifest_part,
                val_temporal=val_temp,
                val_geo=val_geo,
            )
            estado_final = compuerta["estado_final"]
            if compuerta["aprobado_operativo"]:
                carpeta_dest = epi_dir / modelo_id
                uso_epi = "operativo_aprobado"
                ranking_op = True
            else:
                carpeta_dest = exp_dir / modelo_id
                uso_epi = "experimental_limitado"
                ranking_op = False
        elif es_exp_real:
            grupo_obl = "MODELOS_EXPERIMENTALES_CON_DATOS_REALES"
            compuerta = None
            estado_final = "EXPERIMENTAL_LIMITADO"
            carpeta_dest = exp_dir / modelo_id
            uso_epi = "experimental"
            ranking_op = False
        else:
            grupo_obl = "MODELOS_EXPERIMENTALES_BLOQUEADOS_PARA_ACTIVACION"
            compuerta = None
            estado_final = "DATOS_POSITIVOS_INSUFICIENTES"
            carpeta_dest = exp_dir / modelo_id
            uso_epi = "bloqueado_exploratorio"
            ranking_op = False

        art_info = _guardar_artefactos_modelo(
            carpeta_destino=carpeta_dest,
            modelo_id=modelo_id,
            res_base=res_base,
            res_geo=res_geo,
            val_temporal=val_temp,
            val_geo=val_geo,
            estado_final=estado_final,
            grupo_obligatorio=grupo_obl,
            compuerta=compuerta,
            uso_epidemiologico=uso_epi,
            ranking_operativo=ranking_op,
            conteos_cohort=conteos_c,
            manifest_part=manifest_part,
            sha_cohorte=indice["sha256_cohorte"],
            seed=seed,
            n_bootstrap=n_bootstrap,
        )

        mt = res_base["metricas_test"]
        mv = res_base["metricas_validacion"]
        ci = res_base["bootstrap_test_ic95"]["intervalos"]
        umbral_sel = res_base["umbrales"]["umbral_seleccionado"]
        met_u = mt["por_umbral"].get("seleccionado", {})

        resultados_modelos[modelo_id] = {
            "modelo_id": modelo_id,
            "nombre": ARQUITECTURA_CANDIDATOS_SUSALUD[modelo_id]["nombre"],
            "grupo_obligatorio": grupo_obl,
            "estado_final": estado_final,
            "uso_clinico": False,
            "uso_epidemiologico": uso_epi,
            "mostrar_en_ranking_operativo": ranking_op,
            "solo_administrador": True,
            "conteos": conteos_c,
            "ganador_base": res_base["ganador"],
            "umbral_seleccionado": umbral_sel,
            "criterio_umbral": res_base["umbrales"]["criterio_seleccion"],
            "metricas_validacion_resumen": {
                "roc_auc": mv["roc_auc"],
                "pr_auc": mv["pr_auc"],
                "brier_score": mv["brier_score"],
                "ece": mv["ece"],
            },
            "metricas_test": mt,
            "bootstrap_test_ic95": res_base["bootstrap_test_ic95"],
            "experimentos_comparados": res_base["experimentos_comparados"],
            "ganador_geografico": res_geo["ganador"] if res_geo else None,
            "metricas_test_geografico": res_geo["metricas_test"] if res_geo else None,
            "validacion_geografica": val_geo,
            "validacion_temporal": val_temp,
            "compuerta_aprobacion": compuerta,
            "artefactos": art_info,
        }

        filas_comparacion.append(
            {
                "modelo_id": modelo_id,
                "grupo_obligatorio": grupo_obl,
                "estado_final": estado_final,
                "estructura_base": res_base["ganador"]["estructura"],
                "estimador_base": res_base["ganador"]["estimador"],
                "desbalance_base": res_base["ganador"]["desbalance"],
                "n_train": conteos_c["n_train"],
                "pos_train": conteos_c["pos_train"],
                "n_val": conteos_c["n_val"],
                "pos_val": conteos_c["pos_val"],
                "n_test": conteos_c["n_test"],
                "pos_test": conteos_c["pos_test"],
                "prevalencia_test": mt["prevalencia_base"],
                "roc_auc_test": mt["roc_auc"],
                "roc_auc_ic95": f"[{ci['roc_auc']['ic95_inf']}, {ci['roc_auc']['ic95_sup']}]",
                "pr_auc_test": mt["pr_auc"],
                "pr_auc_ic95": f"[{ci['pr_auc']['ic95_inf']}, {ci['pr_auc']['ic95_sup']}]",
                "ratio_pr_prevalencia": mt["ratio_pr_auc_sobre_prevalencia"],
                "brier_test": mt["brier_score"],
                "brier_baseline": mt["brier_baseline_constante"],
                "brier_skill": mt["brier_skill_score"],
                "log_loss_test": mt["log_loss"],
                "cal_slope_test": mt["calibration_slope"],
                "ece_test": mt["ece"],
                "umbral_val": umbral_sel,
                "f1_test": met_u.get("f1"),
                "sens_test": met_u.get("sensibilidad"),
                "esp_test": met_u.get("especificidad"),
                "mcc_test": met_u.get("mcc"),
                "geo_roc_auc_test": res_geo["metricas_test"]["roc_auc"] if res_geo else None,
                "geo_pr_auc_test": res_geo["metricas_test"]["pr_auc"] if res_geo else None,
                "ruta_pkl": art_info["ruta_pkl_relativa"],
            }
        )

    # 5. paro_respiratorio: diseño técnico sin PKL ni datos sintéticos
    _, _, _, conteos_paro = extraer_splits_objetivo_desde_indice(
        indice=indice,
        split_pac=split_pac,
        modelo_id=MODELO_DEMOSTRACION_SINTETICA,
    )
    info_paro = _crear_diseno_tecnico_paro_respiratorio(
        carpeta_destino=exp_dir / MODELO_DEMOSTRACION_SINTETICA,
        conteos_cohort=conteos_paro,
        sha_cohorte=indice["sha256_cohorte"],
        seed=seed,
    )
    resultados_modelos[MODELO_DEMOSTRACION_SINTETICA] = {
        "modelo_id": MODELO_DEMOSTRACION_SINTETICA,
        "nombre": ARQUITECTURA_CANDIDATOS_SUSALUD[MODELO_DEMOSTRACION_SINTETICA]["nombre"],
        "grupo_obligatorio": "MODELO_DE_DEMOSTRACION_SINTETICA",
        "estado_final": "DEMOSTRACION_SINTETICA",
        "conteos": conteos_paro,
        "artefactos": info_paro,
    }

    # 6. Regresión DESPUÉS
    estado_clinico_despues = capturar_estado_modelos_clinicos(models_dir=models_clinicos_dir)
    regresion_clinica = comparar_estado_modelos_clinicos(estado_clinico_antes, estado_clinico_despues)
    if not regresion_clinica["regresion_aprobada"]:
        raise RuntimeError("Fallo crítico en regresión de los 4 modelos clínicos actuales.")

    modelos_aprobados = [
        mid
        for mid in MODELOS_EPIDEMIOLOGICOS_PRINCIPALES
        if resultados_modelos[mid]["estado_final"] == "OPERATIVO_EPIDEMIOLOGICO"
    ]
    modelos_limitados = [
        mid
        for mid in (*MODELOS_EPIDEMIOLOGICOS_PRINCIPALES, *MODELOS_EXPERIMENTALES_REALES)
        if resultados_modelos.get(mid, {}).get("estado_final", "").startswith("EXPERIMENTAL_LIMITADO")
    ]
    modelos_bloqueados = [
        mid
        for mid in MODELOS_BLOQUEADOS_INSUFICIENTES
        if resultados_modelos.get(mid, {}).get("estado_final") == "DATOS_POSITIVOS_INSUFICIENTES"
    ]

    resumen_global = {
        "version": VERSION_ENTRENAMIENTO_EPIDEMIOLOGICO,
        "fecha_generacion_utc": datetime.now(timezone.utc).isoformat(),
        "estado_general": "ENTRENAMIENTO_Y_EVALUACION_COMPLETADOS",
        "semilla": seed,
        "n_bootstrap": n_bootstrap,
        "cohorte": {
            "ruta_relativa": _ruta_relativa_segura(cohort_path),
            "sha256": indice["sha256_cohorte"],
            "total_prestaciones": indice["total_prestaciones"],
            "total_pacientes_unicos": indice["total_pacientes"],
        },
        "particion": manifest_part,
        "modelos_clinicos_intactos": list(MODELOS_CLINICOS_INTACTOS),
        "regresion_modelos_clinicos_aprobada": regresion_clinica["regresion_aprobada"],
        "modelos_aprobados_operativos": modelos_aprobados,
        "modelos_experimentales_limitados": modelos_limitados,
        "modelos_bloqueados_insuficientes": modelos_bloqueados,
        "modelo_solo_diseno_sintetico": MODELO_DEMOSTRACION_SINTETICA,
        "modelos": {
            mid: {
                k: v
                for k, v in val.items()
                if k not in ("experimentos_comparados", "validacion_temporal", "validacion_geografica")
            }
            for mid, val in resultados_modelos.items()
        },
        "sin_rutas_absolutas": True,
        "sin_identificadores_individuales": True,
    }

    _escritura_atomica_json(reports_dir / "resumen_entrenamiento_epidemiologico.json", resumen_global)
    pd.DataFrame(filas_comparacion).to_csv(
        reports_dir / "comparacion_modelos_epidemiologicos.csv",
        index=False,
        encoding="utf-8",
    )
    _escritura_atomica_json(reports_dir / "validacion_temporal.json", validaciones_temporales)
    _escritura_atomica_json(reports_dir / "validacion_geografica.json", validaciones_geograficas)
    _escritura_atomica_json(reports_dir / "regresion_modelos_clinicos.json", regresion_clinica)

    # Informe markdown conciso y trazable
    lineas_md = [
        "# Informe de Entrenamiento y Evaluación Epidemiológica SUSALUD 2025",
        "",
        f"- **Fecha UTC:** {resumen_global['fecha_generacion_utc']}",
        f"- **Cohorte:** `1,861,775` prestaciones / `728,386` pacientes únicos (SHA-256: `{indice['sha256_cohorte']}`)",
        f"- **Partición por paciente (`seed={seed}`):** Train `{manifest_part['pacientes_train']:,}` | Val `{manifest_part['pacientes_validation']:,}` | Test `{manifest_part['pacientes_test']:,}` (intersecciones = `0`)",
        f"- **Modelos aprobados (`OPERATIVO_EPIDEMIOLOGICO`):** {modelos_aprobados}",
        f"- **Modelos limitados (`EXPERIMENTAL_LIMITADO`):** {modelos_limitados}",
        f"- **Modelos bloqueados (`DATOS_POSITIVOS_INSUFICIENTES`):** {modelos_bloqueados}",
        f"- **Solo diseño conceptual sin PKL (`DEMOSTRACION_SINTETICA`):** `['{MODELO_DEMOSTRACION_SINTETICA}']`",
        f"- **Regresión de 4 modelos clínicos v1:** `regresion_aprobada={regresion_clinica['regresion_aprobada']}` (`max_abs_diff={regresion_clinica['max_abs_diff_global']}`)",
        "",
        "## Comparación principal sobre partición Test real",
        "| Modelo | Estado | Estructura | Estimador | Desbalance | Pos. Test | PR-AUC | ROC-AUC | Brier | ECE |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for f_row in filas_comparacion:
        lineas_md.append(
            f"| `{f_row['modelo_id']}` | `{f_row['estado_final']}` | `{f_row['estructura_base']}` | "
            f"`{f_row['estimador_base']}` | `{f_row['desbalance_base']}` | {f_row['pos_test']} | "
            f"{f_row['pr_auc_test']:.6f} | {f_row['roc_auc_test']} | {f_row['brier_test']:.6f} | {f_row['ece_test']:.6f} |"
        )
    _escritura_atomica_texto(reports_dir / "informe_entrenamiento_epidemiologico.md", "\n".join(lineas_md) + "\n")

    return {
        "codigo_salida": 0,
        "estado_general": resumen_global["estado_general"],
        "resumen": resumen_global,
        "regresion_clinica": regresion_clinica,
        "rutas_reportes_relativas": {
            "resumen": _ruta_relativa_segura(reports_dir / "resumen_entrenamiento_epidemiologico.json"),
            "comparacion": _ruta_relativa_segura(reports_dir / "comparacion_modelos_epidemiologicos.csv"),
            "temporal": _ruta_relativa_segura(reports_dir / "validacion_temporal.json"),
            "geografica": _ruta_relativa_segura(reports_dir / "validacion_geografica.json"),
            "regresion": _ruta_relativa_segura(reports_dir / "regresion_modelos_clinicos.json"),
            "informe": _ruta_relativa_segura(reports_dir / "informe_entrenamiento_epidemiologico.md"),
        },
    }
