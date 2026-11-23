import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import networkx as nx
import numpy as np
import pandas as pd
from pgmpy.estimators import BayesianEstimator, TreeSearch
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss as sklearn_log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit

from app.services.arquitectura_modelos_bayesianos import (
    _convertir_a_nativo,
    _ruta_relativa_segura,
    calcular_sha256_archivo,
)
from app.services.entrenamiento_epidemiologico import (
    _ajuste_calibracion_logistica,
    _calcular_ece_y_curva,
    _clip_prob,
)
from app.services.generador_datos_sinteticos_respiratorios import (
    DICCIONARIO_VARIABLES_SINTETICAS,
    ESPECIFICACIONES_MODELOS_SINTETICOS,
    ETIQUETAS_ADMINISTRATIVAS_SINTETICAS,
    METADATOS_SINTETICOS_OBLIGATORIOS,
    MODELOS_SINTETICOS_DOCE,
    REGISTROS_POR_MODELO_DEFECTO,
    RUTA_DATASETS_SINTETICOS_DEFECTO,
    RUTA_DICCIONARIO_SINTETICO_V1,
    RUTA_MODELOS_SINTETICOS_DEFECTO,
    SEMILLA_DEFECTO,
    VERSION_GENERADOR_SINTETICO,
    exportar_diccionario_sintetico_v1,
    generar_cohorte_modelo_sintetico,
    _escribir_csv_gz_determinista,
)
from app.services.integracion_datos_clinicos import (
    COLUMNAS_PII_PROHIBIDAS,
    _escritura_atomica_json,
    _escritura_atomica_texto,
)

ESTRUCTURAS_SINTETICAS_EVALUADAS: tuple[str, ...] = (
    "naive_bayes",
    "tan",
    "estructura_restringida",
)

UMBRALES_CANDIDATOS_SINTETICOS: tuple[float, ...] = tuple(
    round(0.05 * k, 2) for k in range(1, 18)
)

ESS_BDEU_DEFECTO = 25

# Aristas clínicas restringidas adicionales (respetando DAG y max_indegree <= 3)
ARISTAS_RESTRINGIDAS_POR_MODELO: dict[str, list[tuple[str, str]]] = {
    "bronquitis_aguda": [
        ("grupo_edad", "tabaquismo_cat"),
        ("tabaquismo_cat", "dx_bronquitis_aguda"),
        ("grupo_edad", "dx_bronquitis_aguda"),
        ("tos_cat", "esputo_cat"),
        ("tos_cat", "tipo_tos_cat"),
        ("esputo_cat", "tipo_tos_cat"),
        ("tos_cat", "dolor_toracico_cat"),
        ("fiebre_cat", "temperatura_cat"),
        ("spo2_cat", "rr_cat"),
    ],
    "laringitis_aguda": [
        ("infeccion_respiratoria_previa_cat", "dx_laringitis_aguda"),
        ("grupo_edad", "dx_laringitis_aguda"),
        ("grupo_edad", "estridor_cat"),
        ("fiebre_cat", "temperatura_cat"),
    ],
    "covid_19": [
        ("contacto_covid_cat", "dx_covid_19"),
        ("vacunacion_covid_cat", "dx_covid_19"),
        ("grupo_edad", "dx_covid_19"),
        ("contacto_covid_cat", "prueba_covid_cat"),
        ("spo2_cat", "disnea_cat"),
        ("spo2_cat", "rr_cat"),
    ],
    "cancer_pulmon": [
        ("grupo_edad", "tabaquismo_cat"),
        ("tabaquismo_cat", "paquetes_anio_cat"),
        ("grupo_edad", "paquetes_anio_cat"),
        ("grupo_edad", "dx_cancer_pulmon"),
        ("paquetes_anio_cat", "dx_cancer_pulmon"),
        ("antecedente_cancer_cat", "dx_cancer_pulmon"),
        ("exposicion_ocupacional_cat", "dx_cancer_pulmon"),
        ("hemoptisis_cat", "imagen_pulmon_cat"),
    ],
    "fibrosis_pulmonar": [
        ("grupo_edad", "dx_fibrosis_pulmonar"),
        ("exposicion_ocupacional_cat", "dx_fibrosis_pulmonar"),
        ("antecedente_autoinmune_cat", "dx_fibrosis_pulmonar"),
        ("spo2_cat", "disnea_cronica_cat"),
        ("spo2_cat", "hipocratismo_digital_cat"),
        ("patron_espirometrico_cat", "capacidad_vital_cat"),
    ],
    "influenza": [
        ("contacto_influenza_cat", "dx_influenza"),
        ("vacunacion_influenza_cat", "dx_influenza"),
        ("grupo_edad", "dx_influenza"),
        ("contacto_influenza_cat", "prueba_influenza_cat"),
        ("fiebre_cat", "temperatura_cat"),
    ],
    "bronquiectasias": [
        ("antecedente_tuberculosis_cat", "infecciones_recurrentes_cat"),
        ("antecedente_tuberculosis_cat", "dx_bronquiectasias"),
        ("infecciones_recurrentes_cat", "dx_bronquiectasias"),
        ("grupo_edad", "dx_bronquiectasias"),
        ("tos_cronica_cat", "esputo_purulento_cat"),
        ("spo2_cat", "disnea_cat"),
    ],
    "tuberculosis_pulmonar": [
        ("contacto_tuberculosis_cat", "dx_tuberculosis_pulmonar"),
        ("inmunosupresion_cat", "dx_tuberculosis_pulmonar"),
        ("grupo_edad", "dx_tuberculosis_pulmonar"),
        ("tos_mayor_2_semanas_cat", "baciloscopia_cat"),
        ("baciloscopia_cat", "genexpert_cat"),
        ("fiebre_cat", "sudoracion_nocturna_cat"),
    ],
    "derrame_pleural": [
        ("antecedente_cardiaco_cat", "dx_derrame_pleural"),
        ("grupo_edad", "dx_derrame_pleural"),
        ("antecedente_cardiaco_cat", "liquido_pleural_cat"),
        ("matidez_cat", "disminucion_murmullo_cat"),
        ("radiografia_derrame_cat", "ecografia_pleural_cat"),
        ("spo2_cat", "disnea_cat"),
    ],
    "embolia_pulmonar": [
        ("cirugia_reciente_cat", "inmovilizacion_cat"),
        ("inmovilizacion_cat", "dx_embolia_pulmonar"),
        ("cirugia_reciente_cat", "dx_embolia_pulmonar"),
        ("cancer_activo_cat", "dx_embolia_pulmonar"),
        ("antecedente_tromboembolico_cat", "dx_embolia_pulmonar"),
        ("inmovilizacion_cat", "signos_tvp_cat"),
        ("signos_tvp_cat", "wells_cat"),
        ("wells_cat", "dimero_d_cat"),
        ("dimero_d_cat", "angiotomografia_cat"),
    ],
    "sdra": [
        ("sepsis_neumonia_aspiracion_cat", "dx_sdra"),
        ("inicio_menor_7_dias_cat", "dx_sdra"),
        ("spo2_cat", "rr_cat"),
        ("spo2_cat", "pao2_cat"),
        ("pao2_cat", "relacion_pao2_fio2_cat"),
        ("fio2_cat", "relacion_pao2_fio2_cat"),
        ("relacion_pao2_fio2_cat", "ventilacion_cat"),
        ("ventilacion_cat", "peep_cat"),
    ],
    "paro_respiratorio": [
        ("causa_precipitante_cat", "dx_paro_respiratorio"),
        ("grupo_edad", "dx_paro_respiratorio"),
        ("apnea_cat", "spo2_cat"),
        ("apnea_cat", "rr_cat"),
        ("spo2_cat", "cianosis_cat"),
        ("apnea_cat", "nivel_conciencia_cat"),
        ("nivel_conciencia_cat", "ventilacion_asistida_cat"),
        ("fc_cat", "pulso_cat"),
    ],
}


def particionar_cohorte_sintetica(
    df: pd.DataFrame,
    columna_id: str = "id_sujeto_sintetico",
    columna_objetivo: str = "",
    semilla: int = SEMILLA_DEFECTO,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Separa la cohorte por identificador sintético único (70% entrenamiento,
    15% validación, 15% prueba) garantizando cero intersección entre particiones.
    """
    if df.empty:
        raise ValueError("La cohorte sintética está vacía.")
    if columna_id not in df.columns or columna_objetivo not in df.columns:
        raise ValueError(f"Columnas requeridas faltantes: {columna_id}, {columna_objetivo}")

    if not bool(df["es_sintetico"].all()):
        raise ValueError("La cohorte contiene filas con es_sintetico != True.")

    sujetos = (
        df[[columna_id, columna_objetivo]]
        .drop_duplicates(subset=[columna_id])
        .sort_values(columna_id)
        .reset_index(drop=True)
    )
    ids_unicos = sujetos[columna_id].to_numpy()
    y_sujetos = sujetos[columna_objetivo].astype(str).to_numpy()

    sss_1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=semilla)
    idx_train, idx_temp = next(sss_1.split(ids_unicos, y_sujetos))

    ids_temp = ids_unicos[idx_temp]
    y_temp = y_sujetos[idx_temp]
    sss_2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=semilla + 1)
    rel_val, rel_test = next(sss_2.split(ids_temp, y_temp))

    set_train = set(ids_unicos[idx_train].tolist())
    set_val = set(ids_temp[rel_val].tolist())
    set_test = set(ids_temp[rel_test].tolist())

    assert len(set_train & set_val) == 0, "Fuga detectada entre train y val."
    assert len(set_train & set_test) == 0, "Fuga detectada entre train y test."
    assert len(set_val & set_test) == 0, "Fuga detectada entre val y test."

    df_train = df[df[columna_id].isin(set_train)].reset_index(drop=True)
    df_val = df[df[columna_id].isin(set_val)].reset_index(drop=True)
    df_test = df[df[columna_id].isin(set_test)].reset_index(drop=True)

    resumen = {
        "metodo": "StratifiedShuffleSplit_por_id_sujeto_sintetico",
        "proporciones_objetivo": {"train": 0.70, "validacion": 0.15, "test": 0.15},
        "semilla": int(semilla),
        "n_total": int(len(df)),
        "sujetos_unicos_total": int(len(ids_unicos)),
        "n_train": int(len(df_train)),
        "pos_train": int((df_train[columna_objetivo].astype(str) == "1").sum()),
        "n_val": int(len(df_val)),
        "pos_val": int((df_val[columna_objetivo].astype(str) == "1").sum()),
        "n_test": int(len(df_test)),
        "pos_test": int((df_test[columna_objetivo].astype(str) == "1").sum()),
        "interseccion_train_val": int(len(set_train & set_val)),
        "interseccion_train_test": int(len(set_train & set_test)),
        "interseccion_val_test": int(len(set_val & set_test)),
        "fuga_particiones_detectada": False,
    }
    return df_train, df_val, df_test, resumen


def construir_estructura_sintetica(
    modelo_id: str,
    tipo_estructura: str,
    df_train: pd.DataFrame,
    target: str,
    predictores: tuple[str, ...],
) -> tuple[DiscreteBayesianNetwork, dict[str, Any]]:
    """Construye una de las 3 arquitecturas evaluadas sobre df_train exclusivamente."""
    nodos = [target, *predictores]
    meta: dict[str, Any] = {"estructura": tipo_estructura, "notas": []}

    if tipo_estructura == "naive_bayes":
        modelo = DiscreteBayesianNetwork([(target, p) for p in predictores])
        modelo.add_nodes_from(nodos)
        return modelo, meta

    if tipo_estructura == "tan":
        try:
            df_cat = pd.DataFrame({c: pd.Categorical(df_train[c].astype(str)) for c in nodos})
            raiz = "grupo_edad" if "grupo_edad" in predictores else predictores[0]
            ts = TreeSearch(df_cat, root_node=raiz, n_jobs=1)
            dag = ts.estimate(estimator_type="tan", class_node=target, show_progress=False)
            edges = [(str(u), str(v)) for u, v in dag.edges()]
            modelo = DiscreteBayesianNetwork(edges)
            modelo.add_nodes_from(nodos)
            return modelo, meta
        except Exception as err:
            meta["notas"].append(f"Fallback a Naive Bayes en TAN: {type(err).__name__}")
            modelo = DiscreteBayesianNetwork([(target, p) for p in predictores])
            modelo.add_nodes_from(nodos)
            return modelo, meta

    if tipo_estructura == "estructura_restringida":
        aristas_dominio = list(ARISTAS_RESTRINGIDAS_POR_MODELO.get(modelo_id, []))
        modelo = DiscreteBayesianNetwork()
        modelo.add_nodes_from(nodos)
        modelo.add_edges_from(aristas_dominio)
        # Conectar desde target solo los predictores que no son ancestros de target
        ancestros_target = nx.ancestors(modelo, target) | {target}
        for p in predictores:
            if p not in ancestros_target and not modelo.has_edge(target, p):
                if not nx.has_path(modelo, p, target):
                    modelo.add_edge(target, p)
        return modelo, meta

    raise ValueError(f"Tipo de estructura desconocida: '{tipo_estructura}'.")


def _state_names_modelo(target: str, predictores: tuple[str, ...]) -> dict[str, list[str]]:
    state_names: dict[str, list[str]] = {}
    for var in (target, *predictores):
        if var not in DICCIONARIO_VARIABLES_SINTETICAS:
            raise KeyError(f"Variable '{var}' no definida en DICCIONARIO_VARIABLES_SINTETICAS.")
        state_names[var] = list(DICCIONARIO_VARIABLES_SINTETICAS[var]["estados"])
    return state_names


def ajustar_y_validar_bn_sintetico(
    estructura_base: DiscreteBayesianNetwork,
    df_train: pd.DataFrame,
    target: str,
    predictores: tuple[str, ...],
    equivalent_sample_size: int = ESS_BDEU_DEFECTO,
) -> tuple[DiscreteBayesianNetwork, dict[str, Any]]:
    """Ajusta CPDs con BayesianEstimator(prior_type='BDeu') y valida ausencia de CPDs degeneradas."""
    modelo = DiscreteBayesianNetwork(list(estructura_base.edges()))
    modelo.add_nodes_from([target, *predictores])

    cols = [target, *predictores]
    state_names = _state_names_modelo(target, predictores)
    df_fit = df_train[cols].astype(str)

    est = BayesianEstimator(modelo, df_fit, state_names=state_names)
    cpds = est.get_parameters(
        prior_type="BDeu",
        equivalent_sample_size=equivalent_sample_size,
        n_jobs=1,
    )
    modelo.add_cpds(*cpds)

    if not bool(modelo.check_model()):
        raise ValueError(f"check_model() devolvió False para objetivo '{target}'.")

    min_prob = 1.0
    max_prob = 0.0
    for cpd in modelo.get_cpds():
        vals = np.asarray(cpd.values, dtype=np.float64)
        if np.isnan(vals).any():
            raise ValueError(f"Se detectaron NaN en la CPD de '{cpd.variable}'.")
        c_min = float(np.min(vals))
        c_max = float(np.max(vals))
        min_prob = min(min_prob, c_min)
        max_prob = max(max_prob, c_max)
        if c_min <= 0.0 or c_max >= 1.0:
            raise ValueError(
                f"CPD degenerada detectada en '{cpd.variable}': min={c_min}, max={c_max}."
            )

    return modelo, {
        "check_model": True,
        "sin_cpd_degeneradas": True,
        "min_prob_cpd": round(min_prob, 10),
        "max_prob_cpd": round(max_prob, 10),
        "numero_nodos": int(len(modelo.nodes())),
        "numero_aristas": int(len(modelo.edges())),
        "numero_cpds": int(len(modelo.get_cpds())),
    }


def predecir_probabilidades_bn_vectorizado(
    modelo: DiscreteBayesianNetwork,
    df: pd.DataFrame,
    target: str,
) -> np.ndarray:
    """
    Calcula exactamente P(target='1' | todas las evidencias observadas) mediante
    producto directo de los factores CPD de la red bayesiana (idéntico a VariableElimination).
    """
    if df.empty:
        return np.empty(0, dtype=np.float64)

    n = len(df)
    target_states = [str(s) for s in modelo.states[target]]
    idx_1 = target_states.index("1") if "1" in target_states else 1
    idx_0 = target_states.index("0") if "0" in target_states else 0

    col_idx_cache: dict[str, np.ndarray] = {}
    for nodo in modelo.nodes():
        nodo_str = str(nodo)
        if nodo_str == target:
            continue
        mapa_estados = {str(s): i for i, s in enumerate(modelo.states[nodo_str])}
        serie_str = df[nodo_str].astype(str).tolist()
        col_idx_cache[nodo_str] = np.array([mapa_estados[v] for v in serie_str], dtype=np.int64)

    log_joint_1 = np.zeros(n, dtype=np.float64)
    log_joint_0 = np.zeros(n, dtype=np.float64)

    for cpd in modelo.get_cpds():
        vals = np.asarray(cpd.values, dtype=np.float64)
        vars_orden = [str(v) for v in cpd.variables]

        if target not in vars_orden:
            coords = tuple(col_idx_cache[v] for v in vars_orden)
            p_v = np.clip(vals[coords], 1e-15, 1.0)
            lp = np.log(p_v)
            log_joint_1 += lp
            log_joint_0 += lp
        else:
            coords_1 = tuple(
                np.full(n, idx_1, dtype=np.int64) if v == target else col_idx_cache[v]
                for v in vars_orden
            )
            coords_0 = tuple(
                np.full(n, idx_0, dtype=np.int64) if v == target else col_idx_cache[v]
                for v in vars_orden
            )
            log_joint_1 += np.log(np.clip(vals[coords_1], 1e-15, 1.0))
            log_joint_0 += np.log(np.clip(vals[coords_0], 1e-15, 1.0))

    max_l = np.maximum(log_joint_1, log_joint_0)
    w1 = np.exp(log_joint_1 - max_l)
    w0 = np.exp(log_joint_0 - max_l)
    return w1 / (w1 + w0)


def _metricas_clasificacion_en_umbral(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    umbral: float,
) -> dict[str, Any]:
    y_pred = (y_prob >= umbral).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    esp = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    youden = sens + esp - 1.0
    return {
        "umbral": round(float(umbral), 4),
        "accuracy": round(acc, 6),
        "sensibilidad_recall": round(rec, 6),
        "especificidad": round(esp, 6),
        "precision": round(prec, 6),
        "f1_score": round(f1, 6),
        "indice_youden": round(youden, 6),
        "matriz_confusion": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def _evaluar_probabilidades_sinteticas(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    umbral_operativo: float,
) -> dict[str, Any]:
    p_clip = _clip_prob(y_prob, 1e-7)
    roc = float(roc_auc_score(y_true, y_prob))
    pr = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    ll = float(sklearn_log_loss(y_true, p_clip, labels=[0, 1]))
    cal_int, cal_slope, cal_large = _ajuste_calibracion_logistica(y_true, y_prob)
    ece_info = _calcular_ece_y_curva(y_true, y_prob, n_bins=10)
    clasif = _metricas_clasificacion_en_umbral(y_true, y_prob, umbral_operativo)

    return {
        "metricas_sinteticas": True,
        "no_representan_rendimiento_clinico": True,
        "n_registros": int(len(y_true)),
        "positivos": int(np.sum(y_true)),
        "prevalencia_observada": round(float(np.mean(y_true)), 6),
        "roc_auc": round(roc, 6),
        "pr_auc": round(pr, 6),
        "brier_score": round(brier, 6),
        "log_loss": round(ll, 6),
        **clasif,
        "calibracion": {
            "ece": ece_info["ece_uniforme"],
            "ece_cuantiles": ece_info["ece_cuantil"],
            "calibration_intercept": cal_int,
            "calibration_slope": cal_slope,
            "calibration_in_the_large": cal_large,
            "curva_calibracion": ece_info["bins_cuantil"],
        },
    }


def entrenar_y_guardar_modelo_sintetico(
    modelo_id: str,
    n_registros: int = REGISTROS_POR_MODELO_DEFECTO,
    semilla: int = SEMILLA_DEFECTO,
    ruta_datasets: Path = RUTA_DATASETS_SINTETICOS_DEFECTO,
    ruta_modelos: Path = RUTA_MODELOS_SINTETICOS_DEFECTO,
    regenerar_dataset: bool = False,
) -> dict[str, Any]:
    """Entrena, compara estructuras, evalúa en test sintético y guarda los 9 artefactos."""
    spec = ESPECIFICACIONES_MODELOS_SINTETICOS[modelo_id]
    target = spec["objetivo"]
    predictores: tuple[str, ...] = tuple(spec["predictores"])
    ruta_csv_gz = ruta_datasets / f"cohorte_sintetica_{modelo_id}_v1.csv.gz"

    if regenerar_dataset or not ruta_csv_gz.exists():
        df = generar_cohorte_modelo_sintetico(
            modelo_id=modelo_id,
            n_registros=n_registros,
            semilla=semilla,
        )
        _escribir_csv_gz_determinista(df, ruta_csv_gz)
    else:
        df = pd.read_csv(ruta_csv_gz, compression="gzip", dtype=str)
        df["es_sintetico"] = df["es_sintetico"].map(
            lambda x: str(x).strip().lower() in ("true", "1")
        )

    cols_low = {c.strip().lower() for c in df.columns}
    if cols_low & COLUMNAS_PII_PROHIBIDAS:
        raise ValueError(f"Columnas PII prohibidas en {modelo_id}.")

    df_train, df_val, df_test, info_particion = particionar_cohorte_sintetica(
        df=df,
        columna_id="id_sujeto_sintetico",
        columna_objetivo=target,
        semilla=semilla,
    )

    y_val = df_val[target].astype(int).to_numpy(dtype=np.int8)
    y_test = df_test[target].astype(int).to_numpy(dtype=np.int8)

    # Evaluación de las 3 estructuras únicamente sobre validación
    candidatos: list[dict[str, Any]] = []
    for tipo_est in ESTRUCTURAS_SINTETICAS_EVALUADAS:
        dag_base, meta_est = construir_estructura_sintetica(
            modelo_id=modelo_id,
            tipo_estructura=tipo_est,
            df_train=df_train,
            target=target,
            predictores=predictores,
        )
        bn_fit, info_fit = ajustar_y_validar_bn_sintetico(
            estructura_base=dag_base,
            df_train=df_train,
            target=target,
            predictores=predictores,
            equivalent_sample_size=ESS_BDEU_DEFECTO,
        )
        probs_val = predecir_probabilidades_bn_vectorizado(bn_fit, df_val, target)
        met_val = _evaluar_probabilidades_sinteticas(y_val, probs_val, umbral_operativo=0.50)
        candidatos.append(
            {
                "tipo_estructura": tipo_est,
                "modelo": bn_fit,
                "probs_val": probs_val,
                "resumen_val": {
                    "estructura": tipo_est,
                    "numero_nodos": info_fit["numero_nodos"],
                    "numero_aristas": info_fit["numero_aristas"],
                    "check_model": info_fit["check_model"],
                    "sin_cpd_degeneradas": info_fit["sin_cpd_degeneradas"],
                    "min_prob_cpd": info_fit["min_prob_cpd"],
                    "max_prob_cpd": info_fit["max_prob_cpd"],
                    "roc_auc_validacion": met_val["roc_auc"],
                    "pr_auc_validacion": met_val["pr_auc"],
                    "brier_score_validacion": met_val["brier_score"],
                    "log_loss_validacion": met_val["log_loss"],
                    "notas": meta_est.get("notas", []),
                },
                "info_fit": info_fit,
            }
        )

    ganador = min(
        candidatos,
        key=lambda c: (
            c["resumen_val"]["log_loss_validacion"],
            c["resumen_val"]["brier_score_validacion"],
            -c["resumen_val"]["roc_auc_validacion"],
        ),
    )
    bn_ganador: DiscreteBayesianNetwork = ganador["modelo"]
    probs_val_ganador: np.ndarray = ganador["probs_val"]

    # Selección de umbral exclusivamente en validación
    barrido_umbrales = [
        _metricas_clasificacion_en_umbral(y_val, probs_val_ganador, u)
        for u in UMBRALES_CANDIDATOS_SINTETICOS
    ]
    mejor_umbral_info = max(
        barrido_umbrales,
        key=lambda m: (m["f1_score"], m["indice_youden"]),
    )
    umbral_sel = float(mejor_umbral_info["umbral"])

    met_val_final = _evaluar_probabilidades_sinteticas(y_val, probs_val_ganador, umbral_sel)

    # Evaluación final única sobre conjunto de prueba sintético
    probs_test = predecir_probabilidades_bn_vectorizado(bn_ganador, df_test, target)
    met_test_final = _evaluar_probabilidades_sinteticas(y_test, probs_test, umbral_sel)

    casi_perfecto = bool(
        len(y_test) >= 200
        and (met_test_final["roc_auc"] >= 0.985 or met_test_final["brier_score"] <= 0.005)
    )
    if casi_perfecto:
        raise RuntimeError(
            f"Control anti-determinismo activado en '{modelo_id}': ROC-AUC={met_test_final['roc_auc']}"
        )

    # Serialización de los 9 artefactos obligatorios
    carpeta_destino = ruta_modelos / modelo_id
    carpeta_destino.mkdir(parents=True, exist_ok=True)
    fecha_utc = datetime.now(timezone.utc).isoformat()

    nombre_pkl = f"modelo_{modelo_id}_sintetico_v1.pkl"
    ruta_pkl = carpeta_destino / nombre_pkl
    joblib.dump(bn_ganador, ruta_pkl)
    sha256_pkl = calcular_sha256_archivo(ruta_pkl)

    configuracion_payload = {
        "modelo_id": modelo_id,
        "nombre": f"modelo_{modelo_id}_sintetico_v1",
        "nombre_legible": spec["nombre"],
        "version": "1.0.0",
        "regla_cie10": spec["regla_cie10"],
        **METADATOS_SINTETICOS_OBLIGATORIOS,
        "etiquetas_administrativas": list(ETIQUETAS_ADMINISTRATIVAS_SINTETICAS),
        "tipo_modelo": "DiscreteBayesianNetwork",
        "estructura": ganador["tipo_estructura"],
        "estimador": "BayesianEstimator",
        "prior": "BDeu",
        "equivalent_sample_size": ESS_BDEU_DEFECTO,
        "semilla": int(semilla),
        "objetivo": target,
        "predictores": list(predictores),
        "umbral_experimental": umbral_sel,
        "criterio_umbral": "Mejor F1-score en partición de validación sintética",
        "fecha_entrenamiento_utc": fecha_utc,
        "archivo_pkl": nombre_pkl,
        "sha256_pkl": sha256_pkl,
    }

    variables_payload = {
        "modelo_id": modelo_id,
        "origen_datos": "SINTETICO",
        "variables_continuas_usadas": False,
        "objetivo": DICCIONARIO_VARIABLES_SINTETICAS[target],
        "predictores": [DICCIONARIO_VARIABLES_SINTETICAS[p] for p in predictores],
        "total_predictores": len(predictores),
    }

    metricas_payload = {
        "modelo_id": modelo_id,
        "objetivo": target,
        "estructura_seleccionada": ganador["tipo_estructura"],
        "metricas_sinteticas": True,
        "no_representan_rendimiento_clinico": True,
        "advertencia_metricas": (
            "Métricas calculadas exclusivamente sobre partición sintética de prueba; "
            "no representan rendimiento clínico real ni validación clínica."
        ),
        "alerta_anti_determinismo": {
            "evaluado": True,
            "generacion_determinista_detectada": casi_perfecto,
            "umbral_alerta_roc_auc": 0.985,
            "roc_auc_test_observado": met_test_final["roc_auc"],
        },
        "umbral_operativo_experimental": umbral_sel,
        "validacion": met_val_final,
        "test": met_test_final,
    }

    ficha_payload = {
        "modelo_id": modelo_id,
        "nombre": spec["nombre"],
        "nombre_modelo": f"modelo_{modelo_id}_sintetico_v1",
        "version": "1.0.0",
        "regla_cie10": spec["regla_cie10"],
        **METADATOS_SINTETICOS_OBLIGATORIOS,
        "etiquetas_administrativas": list(ETIQUETAS_ADMINISTRATIVAS_SINTETICAS),
        "fuente_datos": "Cohorte sintética independiente con dependencias probabilísticas y ruido estocástico (sin datos SUSALUD ni MIMIC).",
        "reglas_generacion_principales": list(spec["reglas_generacion"]),
        "advertencia_obligatoria": (
            "Modelo EXPERIMENTAL EN MEJORA entrenado con datos 100 % SINTÉTICOS. "
            "Sin validación clínica. Excluido de consultas, diagnóstico clínico, ranking y conclusión."
        ),
        "limitaciones": [
            "Entrenado y evaluado exclusivamente sobre cohortes sintéticas generadas algorítmicamente (semilla 42).",
            "Sus métricas miden consistencia probabilística frente a reglas generativas con ruido y no rendimiento hospitalario real.",
            "No posee validación clínica prospectiva ni reemplaza al criterio médico.",
            "Habilitado exclusivamente para exploración y simulación administrativa de solo lectura.",
        ],
    }

    comparacion_estructuras_payload = {
        "modelo_id": modelo_id,
        "criterio_seleccion": "Menor log_loss en validación sintética (desempate por brier_score y roc_auc).",
        "estructura_ganadora": ganador["tipo_estructura"],
        "candidatas": [c["resumen_val"] for c in candidatos],
    }

    comparacion_umbrales_payload = {
        "modelo_id": modelo_id,
        "particion_evaluada": "validacion_sintetica",
        "criterio_seleccion": "Mejor F1-score en validación (desempate por índice de Youden).",
        "umbral_seleccionado": umbral_sel,
        "mejor_resultado_validacion": mejor_umbral_info,
        "barrido": barrido_umbrales,
    }

    manifest_payload = {
        "modelo_id": modelo_id,
        "nombre_modelo": f"modelo_{modelo_id}_sintetico_v1",
        "version_generador": VERSION_GENERADOR_SINTETICO,
        "fecha_entrenamiento_utc": fecha_utc,
        **METADATOS_SINTETICOS_OBLIGATORIOS,
        "semilla": int(semilla),
        "dataset_sintetico_relativo": _ruta_relativa_segura(ruta_csv_gz),
        "dataset_sha256": calcular_sha256_archivo(ruta_csv_gz),
        "es_sintetico_100_pct": True,
        "contiene_datos_personales": False,
        "mezclado_con_susalud_o_mimic": False,
        "particion": info_particion,
        "estructura_ganadora": ganador["tipo_estructura"],
        "aristas": [[str(u), str(v)] for u, v in bn_ganador.edges()],
        "validacion_modelo": {
            **ganador["info_fit"],
            "metricas_sinteticas": True,
            "no_representan_rendimiento_clinico": True,
        },
        "archivo_pkl": nombre_pkl,
        "sha256_pkl": sha256_pkl,
    }

    _escritura_atomica_json(carpeta_destino / "configuracion.json", configuracion_payload)
    _escritura_atomica_json(carpeta_destino / "variables.json", variables_payload)
    _escritura_atomica_json(carpeta_destino / "metricas_sinteticas.json", metricas_payload)
    _escritura_atomica_json(carpeta_destino / "ficha_modelo.json", ficha_payload)
    _escritura_atomica_json(carpeta_destino / "manifest_entrenamiento.json", manifest_payload)
    _escritura_atomica_json(
        carpeta_destino / "comparacion_estructuras.json", comparacion_estructuras_payload
    )
    _escritura_atomica_json(
        carpeta_destino / "comparacion_umbrales.json", comparacion_umbrales_payload
    )

    archivos_sha = [
        nombre_pkl,
        "configuracion.json",
        "variables.json",
        "metricas_sinteticas.json",
        "ficha_modelo.json",
        "manifest_entrenamiento.json",
        "comparacion_estructuras.json",
        "comparacion_umbrales.json",
    ]
    lineas_sha = [
        f"{calcular_sha256_archivo(carpeta_destino / fname)}  {fname}"
        for fname in archivos_sha
    ]
    _escritura_atomica_texto(carpeta_destino / "sha256.txt", "\n".join(lineas_sha) + "\n")

    return {
        "modelo_id": modelo_id,
        "objetivo": target,
        "predictores": len(predictores),
        "nodos": ganador["info_fit"]["numero_nodos"],
        "aristas": ganador["info_fit"]["numero_aristas"],
        "estructura_ganadora": ganador["tipo_estructura"],
        "umbral_validacion": umbral_sel,
        "roc_auc_test": met_test_final["roc_auc"],
        "pr_auc_test": met_test_final["pr_auc"],
        "brier_test": met_test_final["brier_score"],
        "log_loss_test": met_test_final["log_loss"],
        "f1_test": met_test_final["f1_score"],
        "sensibilidad_test": met_test_final["sensibilidad_recall"],
        "especificidad_test": met_test_final["especificidad"],
        "ece_test": met_test_final["calibracion"]["ece"],
        "min_prob_cpd": ganador["info_fit"]["min_prob_cpd"],
        "max_prob_cpd": ganador["info_fit"]["max_prob_cpd"],
        "sha256_pkl": sha256_pkl,
    }


def entrenar_todos_los_modelos_sinteticos(
    n_registros: int = REGISTROS_POR_MODELO_DEFECTO,
    semilla: int = SEMILLA_DEFECTO,
    ruta_datasets: Path = RUTA_DATASETS_SINTETICOS_DEFECTO,
    ruta_modelos: Path = RUTA_MODELOS_SINTETICOS_DEFECTO,
    regenerar_datasets: bool = False,
) -> dict[str, Any]:
    """Ejecuta exportación de diccionario, partición, entrenamiento y artefactos para los 12 modelos."""
    exportar_diccionario_sintetico_v1(ruta_modelos / RUTA_DICCIONARIO_SINTETICO_V1.name)
    resultados: list[dict[str, Any]] = []
    for modelo_id in MODELOS_SINTETICOS_DOCE:
        res = entrenar_y_guardar_modelo_sintetico(
            modelo_id=modelo_id,
            n_registros=n_registros,
            semilla=semilla,
            ruta_datasets=ruta_datasets,
            ruta_modelos=ruta_modelos,
            regenerar_dataset=regenerar_datasets,
        )
        resultados.append(res)

    resumen_global = {
        "fecha_generacion_utc": datetime.now(timezone.utc).isoformat(),
        "version_generador": VERSION_GENERADOR_SINTETICO,
        "semilla": int(semilla),
        "n_registros_por_modelo": int(n_registros),
        **METADATOS_SINTETICOS_OBLIGATORIOS,
        "metricas_sinteticas": True,
        "no_representan_rendimiento_clinico": True,
        "total_modelos_entrenados": len(resultados),
        "modelos": resultados,
    }
    _escritura_atomica_json(
        ruta_modelos / "resumen_entrenamiento_sintetico_v1.json", resumen_global
    )
    return resumen_global


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Entrena y evalúa los 12 modelos bayesianos sintéticos experimentales."
    )
    parser.add_argument("--n-registros", type=int, default=REGISTROS_POR_MODELO_DEFECTO)
    parser.add_argument("--semilla", type=int, default=SEMILLA_DEFECTO)
    parser.add_argument("--force", action="store_true", help="Regenera las cohortes sintéticas.")
    args = parser.parse_args()

    resumen = entrenar_todos_los_modelos_sinteticos(
        n_registros=args.n_registros,
        semilla=args.semilla,
        regenerar_datasets=args.force,
    )
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
