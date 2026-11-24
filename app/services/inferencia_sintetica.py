from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from pgmpy.inference import VariableElimination

from app.services.arquitectura_modelos_bayesianos import (
    _convertir_a_nativo,
    _ruta_relativa_segura,
)
from app.services.generador_datos_sinteticos_respiratorios import (
    DICCIONARIO_VARIABLES_SINTETICAS,
    ESPECIFICACIONES_MODELOS_SINTETICOS,
    ETIQUETAS_ADMINISTRATIVAS_SINTETICAS,
    METADATOS_SINTETICOS_OBLIGATORIOS,
    MODELOS_SINTETICOS_DOCE,
    REGISTROS_POR_MODELO_DEFECTO,
    RUTA_MODELOS_SINTETICOS_DEFECTO,
    VERSION_GENERADOR_SINTETICO,
)

BANNER_SINTETICO_ADMIN = (
    "Entrenado con datos sintéticos. Las métricas no representan rendimiento clínico real."
)
ADVERTENCIA_ESPECIALISTA_EXPERIMENTAL = (
    "Resultados experimentales en mejora. Deben ser interpretados por el "
    "profesional junto con las evidencias clínicas disponibles."
)
MENSAJE_INFORMACION_INSUFICIENTE = (
    "Información insuficiente para interpretar este modelo."
)

NOMBRES_LEGIBLES_CONSULTA_SINTETICOS: dict[str, str] = {
    "bronquitis_aguda": "Bronquitis aguda",
    "laringitis_aguda": "Laringitis aguda",
    "covid_19": "COVID-19",
    "cancer_pulmon": "Cáncer de pulmón",
    "fibrosis_pulmonar": "Fibrosis pulmonar",
    "influenza": "Influenza",
    "bronquiectasias": "Bronquiectasias",
    "tuberculosis_pulmonar": "Tuberculosis pulmonar",
    "derrame_pleural": "Derrame pleural",
    "embolia_pulmonar": "Embolia pulmonar",
    "sdra": "SDRA",
    "paro_respiratorio": "Paro respiratorio",
}

ESTADO_NO_PRESENTE_POR_VARIABLE: dict[str, str] = {
    "tabaquismo_cat": "NUNCA",
    "paquetes_anio_cat": "0",
    "exposicion_ocupacional_cat": "NO",
    "tos_cat": "NO",
    "tipo_tos_cat": "AUSENTE",
    "tos_seca_cat": "NO",
    "tos_persistente_cat": "NO",
    "tos_cronica_cat": "NO",
    "tos_mayor_2_semanas_cat": "NO",
    "esputo_cat": "AUSENTE",
    "esputo_purulento_cat": "NO",
    "disnea_cat": "NO",
    "disnea_cronica_cat": "NO",
    "disnea_subita_cat": "NO",
    "fiebre_cat": "NO",
    "sibilancias_cat": "NO",
    "dolor_toracico_cat": "NO",
    "dolor_pleuritico_cat": "NO",
    "disfonia_cat": "NO",
    "odinofagia_cat": "NO",
    "estridor_cat": "NO",
    "fatiga_cat": "NO",
    "mialgias_cat": "NO",
    "cefalea_cat": "NO",
    "inicio_subito_cat": "NO",
    "perdida_olfato_gusto_cat": "NO",
    "hemoptisis_cat": "NO",
    "perdida_peso_cat": "NO",
    "sudoracion_nocturna_cat": "NO",
    "inicio_menor_7_dias_cat": "NO",
    "crepitantes_cat": "NO",
    "hipocratismo_digital_cat": "NO",
    "matidez_cat": "NO",
    "disminucion_murmullo_cat": "NO",
    "signos_tvp_cat": "NO",
    "apnea_cat": "NO",
    "cianosis_cat": "NO",
    "infeccion_respiratoria_previa_cat": "NO",
    "contacto_covid_cat": "NO",
    "vacunacion_covid_cat": "NO_VACUNADO",
    "antecedente_cancer_cat": "NO",
    "antecedente_autoinmune_cat": "NO",
    "contacto_influenza_cat": "NO",
    "vacunacion_influenza_cat": "NO",
    "infecciones_recurrentes_cat": "NO",
    "antecedente_tuberculosis_cat": "NO",
    "contacto_tuberculosis_cat": "NO",
    "inmunosupresion_cat": "NO",
    "antecedente_cardiaco_cat": "NO",
    "inmovilizacion_cat": "NO",
    "cirugia_reciente_cat": "NO",
    "cancer_activo_cat": "NO",
    "antecedente_tromboembolico_cat": "NO",
    "sepsis_neumonia_aspiracion_cat": "NINGUNO",
    "peep_cat": "SIN_PEEP",
    "opacidades_bilaterales_cat": "NO",
    "ventilacion_asistida_cat": "NO",
    "causa_precipitante_cat": "NINGUNA_IDENTIFICADA",
}

ARCHIVOS_SINTETICOS_REQUERIDOS: tuple[str, ...] = (
    "configuracion.json",
    "variables.json",
    "metricas_sinteticas.json",
    "ficha_modelo.json",
    "manifest_entrenamiento.json",
    "comparacion_estructuras.json",
    "comparacion_umbrales.json",
)


@lru_cache(maxsize=128)
def _leer_json_sintetico_cacheado(ruta_str: str) -> dict[str, Any]:
    ruta = Path(ruta_str)
    if not ruta.exists():
        raise FileNotFoundError(f"Archivo requerido no encontrado: {ruta.name}")
    with open(ruta, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Formato JSON inválido en {ruta.name}")
    return data


@lru_cache(maxsize=32)
def _cargar_modelo_pkl_sintetico_cacheado(ruta_str: str) -> Any:
    ruta = Path(ruta_str)
    if not ruta.exists():
        raise FileNotFoundError(f"Archivo PKL no encontrado: {ruta.name}")
    modelo = joblib.load(ruta)
    if not bool(modelo.check_model()):
        raise ValueError(f"El modelo '{ruta.name}' no superó check_model().")
    return modelo


@lru_cache(maxsize=32)
def _obtener_motor_inferencia_sintetico_cacheado(ruta_str: str) -> VariableElimination:
    return VariableElimination(_cargar_modelo_pkl_sintetico_cacheado(ruta_str))


@lru_cache(maxsize=32)
def _leer_sha256_txt_sintetico_cacheado(ruta_str: str) -> dict[str, str]:
    if not ruta_str:
        return {}
    ruta = Path(ruta_str)
    if not ruta.is_file():
        return {}
    pares: dict[str, str] = {}
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        partes = linea.strip().split()
        if len(partes) >= 2:
            pares[partes[1]] = partes[0].lower()
    return pares


@lru_cache(maxsize=32)
def _metadata_pkl_sintetico_cacheada(ruta_str: str, ruta_sha_txt_str: str) -> dict[str, Any]:
    ruta = Path(ruta_str)
    if not ruta.exists():
        raise FileNotFoundError(f"Archivo PKL no encontrado: {ruta.name}")
    h = hashlib.sha256()
    with open(ruta, "rb") as fh:
        for bloque in iter(lambda: fh.read(65536), b""):
            h.update(bloque)
    digest = h.hexdigest().lower()
    stat = ruta.stat()
    sha_txt = _leer_sha256_txt_sintetico_cacheado(ruta_sha_txt_str)
    esperado = sha_txt.get(ruta.name)
    return {
        "nombre_archivo": ruta.name,
        "ruta_relativa": _ruta_relativa_segura(ruta),
        "sha256": digest,
        "tamano_bytes": int(stat.st_size),
        "fecha_modificacion_iso": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        "sha256_coincide_txt": True if esperado is None else (digest == esperado),
        "sha256_txt_registrado": esperado,
    }


def validar_modelo_sintetico(modelo_id: str) -> str:
    clave = str(modelo_id or "").strip().lower()
    if clave not in MODELOS_SINTETICOS_DOCE:
        raise KeyError(f"El modelo sintético '{modelo_id}' no existe en el catálogo.")
    return clave


def _metadatos_variable_sintetica(nombre_var: str) -> tuple[str, str, str]:
    info = DICCIONARIO_VARIABLES_SINTETICAS.get(nombre_var)
    if not info:
        return (nombre_var, "otra", "Variable sintética")
    return (
        str(info["nombre_legible"]),
        str(info["categoria"]),
        str(info["etiqueta_categoria"]),
    )


@lru_cache(maxsize=32)
def _cargar_paquete_sintetico_cacheado(
    clave: str,
    ruta_base_str: str,
) -> dict[str, Any]:
    carpeta = Path(ruta_base_str) / clave
    ruta_pkl = carpeta / f"modelo_{clave}_sintetico_v1.pkl"
    ruta_pkl_str = str(ruta_pkl)
    modelo = _cargar_modelo_pkl_sintetico_cacheado(ruta_pkl_str)
    motor = _obtener_motor_inferencia_sintetico_cacheado(ruta_pkl_str)
    artefactos: dict[str, Any] = {
        nombre: _leer_json_sintetico_cacheado(str(carpeta / nombre))
        for nombre in ARCHIVOS_SINTETICOS_REQUERIDOS
    }
    meta_pkl = _metadata_pkl_sintetico_cacheada(ruta_pkl_str, str(carpeta / "sha256.txt"))
    cfg = artefactos["configuracion.json"]
    objetivo = str(cfg.get("objetivo", f"dx_{clave}"))
    nodos_predictores = tuple(str(n) for n in modelo.nodes() if str(n) != objetivo)
    estados_por_variable = {
        var: frozenset(str(s) for s in modelo.states[var])
        for var in nodos_predictores
    }
    target_states = tuple(str(s) for s in modelo.states[objetivo])
    return {
        "modelo": modelo,
        "motor_inferencia": motor,
        "objetivo": objetivo,
        "nodos_predictores": nodos_predictores,
        "estados_por_variable": estados_por_variable,
        "target_states": target_states,
        "pkl_info": meta_pkl,
        **artefactos,
    }


def _cargar_paquete_sintetico(
    modelo_id: str,
    ruta_base: Path = RUTA_MODELOS_SINTETICOS_DEFECTO,
) -> dict[str, Any]:
    clave = validar_modelo_sintetico(modelo_id)
    return _cargar_paquete_sintetico_cacheado(clave, str(Path(ruta_base).resolve()))


def listar_modelos_sinteticos_admin(
    ruta_base: Path = RUTA_MODELOS_SINTETICOS_DEFECTO,
) -> list[dict[str, Any]]:
    """Lista los 12 modelos sintéticos experimentales para el Explorador administrativo."""
    resumenes: list[dict[str, Any]] = []
    for clave in MODELOS_SINTETICOS_DOCE:
        pq = _cargar_paquete_sintetico(clave, ruta_base=ruta_base)
        cfg = pq["configuracion.json"]
        met = pq["metricas_sinteticas.json"]
        ficha = pq["ficha_modelo.json"]
        manifest = pq["manifest_entrenamiento.json"]
        bn = pq["modelo"]
        test_met = met.get("test") or {}

        resumenes.append(
            {
                "tipo_categoria": "sintetico_experimental",
                "etiqueta_categoria": "EXPERIMENTAL EN MEJORA",
                "clave": clave,
                "nombre": str(ficha.get("nombre", ESPECIFICACIONES_MODELOS_SINTETICOS[clave]["nombre"])),
                "nombre_modelo": str(cfg.get("nombre", f"modelo_{clave}_sintetico_v1")),
                "version": str(cfg.get("version", "1.0.0")),
                "estado": METADATOS_SINTETICOS_OBLIGATORIOS["estado"],
                "origen_datos": METADATOS_SINTETICOS_OBLIGATORIOS["origen_datos"],
                "uso_clinico": False,
                "uso_clinico_validado": False,
                "ranking_clinico": False,
                "validacion_clinica": False,
                "metricas_sinteticas": True,
                "version_generador": str(manifest.get("version_generador", VERSION_GENERADOR_SINTETICO)),
                "cantidad_registros_sinteticos": int(
                    manifest.get("registros_generados", cfg.get("cantidad_registros_sinteticos", REGISTROS_POR_MODELO_DEFECTO))
                ),
                "banner_sintetico": BANNER_SINTETICO_ADMIN,
                "etiquetas_administrativas": list(ETIQUETAS_ADMINISTRATIVAS_SINTETICAS),
                "objetivo": str(cfg.get("objetivo", f"dx_{clave}")),
                "nodos": int(len(list(bn.nodes()))),
                "aristas": int(len(list(bn.edges()))),
                "roc_auc": _convertir_a_nativo(test_met.get("roc_auc")),
                "pr_auc": _convertir_a_nativo(test_met.get("pr_auc")),
                "umbral": _convertir_a_nativo(cfg.get("umbral_experimental")),
                "validado": bool(bn.check_model()),
                "tiene_pkl": True,
                "permite_cpd": True,
                "permite_simulacion": True,
                "solo_administrador": True,
                "sha256_pkl": pq["pkl_info"]["sha256"],
                "advertencias": [
                    str(ficha.get("advertencia_obligatoria", "")),
                    str(met.get("advertencia_metricas", "")),
                ],
            }
        )
    return resumenes


def obtener_detalle_modelo_sintetico_admin(
    modelo_id: str,
    ruta_base: Path = RUTA_MODELOS_SINTETICOS_DEFECTO,
) -> dict[str, Any]:
    """Devuelve estructura, variables sintéticas y métricas marcadas para administrador."""
    clave = validar_modelo_sintetico(modelo_id)
    pq = _cargar_paquete_sintetico(clave, ruta_base=ruta_base)
    bn = pq["modelo"]
    cfg = pq["configuracion.json"]
    ficha = pq["ficha_modelo.json"]
    met = pq["metricas_sinteticas.json"]
    manifest = pq["manifest_entrenamiento.json"]
    comp_est = pq["comparacion_estructuras.json"]

    objetivo = str(cfg.get("objetivo", f"dx_{clave}"))
    nodos_detalle: list[dict[str, Any]] = []
    variables_ev: list[str] = []

    for nodo in [str(n) for n in bn.nodes()]:
        es_obj = nodo == objetivo
        if not es_obj:
            variables_ev.append(nodo)
        n_leg, cat, etq_cat = _metadatos_variable_sintetica(nodo)
        cpd = bn.get_cpds(nodo)
        estados = [
            str(_convertir_a_nativo(e))
            for e in (cpd.state_names.get(nodo, []) if cpd else [])
        ]
        nodos_detalle.append(
            {
                "id": nodo,
                "nombre_tecnico": nodo,
                "nombre_legible": n_leg,
                "categoria": "objetivo" if es_obj else cat,
                "etiqueta_categoria": "Objetivo" if es_obj else etq_cat,
                "es_objetivo": es_obj,
                "estados": estados,
                "cardinalidad": len(estados),
                "padres": [str(p) for p in bn.get_parents(nodo)],
                "hijos": [str(h) for h in bn.get_children(nodo)],
                "dimensiones_cpd": len(cpd.values.shape) if cpd else 0,
            }
        )

    aristas_detalle = [
        {
            "id": f"{u}->{v}",
            "origen": str(u),
            "destino": str(v),
            "origen_legible": _metadatos_variable_sintetica(str(u))[0],
            "destino_legible": _metadatos_variable_sintetica(str(v))[0],
        }
        for u, v in bn.edges()
    ]

    advertencias = [
        str(ficha.get("advertencia_obligatoria", "")),
        str(met.get("advertencia_metricas", "")),
        "No incluido en diagnóstico clínico, ranking ni historial de pacientes.",
    ]

    return {
        "tipo_categoria": "sintetico_experimental",
        "clave": clave,
        "nombre_legible": str(ficha.get("nombre", ESPECIFICACIONES_MODELOS_SINTETICOS[clave]["nombre"])),
        "nombre_modelo": str(cfg.get("nombre", f"modelo_{clave}_sintetico_v1")),
        "version": str(cfg.get("version", "1.0.0")),
        "estado": METADATOS_SINTETICOS_OBLIGATORIOS["estado"],
        "origen_datos": METADATOS_SINTETICOS_OBLIGATORIOS["origen_datos"],
        "uso_clinico": False,
        "uso_clinico_validado": False,
        "ranking_clinico": False,
        "validacion_clinica": False,
        "metricas_sinteticas": True,
        "version_generador": str(manifest.get("version_generador", VERSION_GENERADOR_SINTETICO)),
        "cantidad_registros_sinteticos": int(
            manifest.get("registros_generados", cfg.get("cantidad_registros_sinteticos", REGISTROS_POR_MODELO_DEFECTO))
        ),
        "banner_sintetico": BANNER_SINTETICO_ADMIN,
        "etiquetas_administrativas": list(ETIQUETAS_ADMINISTRATIVAS_SINTETICAS),
        "tipo_modelo": str(cfg.get("tipo_modelo", "DiscreteBayesianNetwork")),
        "estructura": str(cfg.get("estructura", "")),
        "estimador": cfg.get("estimador", "BayesianEstimator"),
        "estrategia_desbalance": "Cohorte sintética controlada (sin datos clínicos reales)",
        "semilla_utilizada": _convertir_a_nativo(cfg.get("semilla")),
        "fecha_entrenamiento": cfg.get("fecha_entrenamiento_utc"),
        "objetivo": objetivo,
        "objetivo_legible": _metadatos_variable_sintetica(objetivo)[0],
        "tiene_pkl": True,
        "permite_cpd": True,
        "permite_simulacion": True,
        "validado": bool(bn.check_model()),
        "numero_nodos": len(nodos_detalle),
        "numero_aristas": len(aristas_detalle),
        "numero_cpds": len(bn.get_cpds()),
        "archivo_pkl": pq["pkl_info"],
        "nodos": nodos_detalle,
        "aristas": aristas_detalle,
        "variables_evidencia": variables_ev,
        "advertencias": advertencias,
        "limitaciones": list(ficha.get("limitaciones", [])),
        "metricas_sinteticas_detalle": {
            "metricas_sinteticas": True,
            "no_representan_rendimiento_clinico": True,
            "advertencia_metricas": met.get("advertencia_metricas"),
            "validacion": _convertir_a_nativo(met.get("validacion")),
            "test": _convertir_a_nativo(met.get("test")),
            "comparacion_estructuras": _convertir_a_nativo(comp_est),
            "umbral_experimental": _convertir_a_nativo(cfg.get("umbral_experimental")),
        },
    }


def obtener_modelo_bn_sintetico(
    modelo_id: str,
    ruta_base: Path = RUTA_MODELOS_SINTETICOS_DEFECTO,
) -> Any:
    clave = validar_modelo_sintetico(modelo_id)
    return _cargar_paquete_sintetico(clave, ruta_base=ruta_base)["modelo"]


def simular_modelo_sintetico_admin(
    modelo_id: str,
    evidencias: dict[str, Any],
    ruta_base: Path = RUTA_MODELOS_SINTETICOS_DEFECTO,
) -> dict[str, Any]:
    """Ejecuta simulación administrativa de solo lectura sobre un modelo sintético experimental."""
    clave = validar_modelo_sintetico(modelo_id)
    pq = _cargar_paquete_sintetico(clave, ruta_base=ruta_base)
    bn = pq["modelo"]
    cfg = pq["configuracion.json"]
    ficha = pq["ficha_modelo.json"]
    met = pq["metricas_sinteticas.json"]
    objetivo = str(cfg.get("objetivo", f"dx_{clave}"))

    nodos_predictores = [str(n) for n in bn.nodes() if str(n) != objetivo]
    evidencias_utilizadas: dict[str, str] = {}
    evidencias_descartadas: dict[str, dict[str, str]] = {}

    for var, valor_bruto in (evidencias or {}).items():
        var_str = str(var)
        if var_str not in nodos_predictores:
            evidencias_descartadas[var_str] = {
                "valor": str(valor_bruto),
                "motivo": "Variable no pertenece al modelo sintético.",
            }
            continue
        if valor_bruto is None or str(valor_bruto).strip() == "":
            evidencias_descartadas[var_str] = {
                "valor": "",
                "motivo": "Valor ausente o vacío.",
            }
            continue
        val_str = str(valor_bruto).strip()
        estados_modelo = {str(s) for s in bn.states[var_str]}
        if val_str not in estados_modelo:
            evidencias_descartadas[var_str] = {
                "valor": val_str,
                "motivo": "Estado desconocido para la variable del modelo.",
            }
            continue
        evidencias_utilizadas[var_str] = val_str

    infer = pq.get("motor_inferencia") or VariableElimination(bn)
    q = infer.query(variables=[objetivo], evidence=evidencias_utilizadas, show_progress=False)
    vals = np.asarray(q.values, dtype=np.float64)
    target_states = list(pq.get("target_states") or [str(s) for s in bn.states[objetivo]])
    idx_pos = target_states.index("1") if "1" in target_states else 1
    idx_neg = target_states.index("0") if "0" in target_states else 0
    total = float(vals.sum())
    prob = float(vals[idx_pos] / total) if total > 0 else 0.0
    prob_aus = float(vals[idx_neg] / total) if total > 0 else (1.0 - prob)

    prev_ref = float((met.get("test") or {}).get("prevalencia_observada") or 0.0)
    ratio = round(prob / prev_ref, 4) if prev_ref > 0 else 0.0

    return {
        "tipo_categoria": "sintetico_experimental",
        "modelo_id": clave,
        "nombre_legible": str(ficha.get("nombre", ESPECIFICACIONES_MODELOS_SINTETICOS[clave]["nombre"])),
        "nombre_modelo": str(cfg.get("nombre", f"modelo_{clave}_sintetico_v1")),
        "objetivo": objetivo,
        "probabilidad_presencia": round(prob, 8),
        "probabilidad_ausencia": round(prob_aus, 8),
        "probabilidad_porcentaje": round(prob * 100.0, 4),
        "prevalencia_referencia": prev_ref,
        "ratio_sobre_prevalencia": ratio,
        "evidencias_utilizadas": evidencias_utilizadas,
        "evidencias_descartadas": evidencias_descartadas,
        "avisos_simulacion": [
            "EXPERIMENTAL EN MEJORA — Entrenamiento 100 % sintético.",
            "Sin validación clínica; no incluido en diagnóstico clínico ni ranking.",
            "Solo administrador; no crea consulta clínica ni guarda registros en historial.",
        ],
    }


def derivar_evidencias_sinteticas_desde_datos_basicos(
    datos_basicos: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Convierte únicamente datos numéricos/demográficos presentes al dominio sintético."""
    if not datos_basicos:
        return {}

    derivadas: dict[str, dict[str, Any]] = {}

    edad = datos_basicos.get("edad")
    if isinstance(edad, (int, float)) and not isinstance(edad, bool) and np.isfinite(edad) and edad >= 0:
        if edad < 18:
            cat_edad = "0-17"
        elif edad <= 39:
            cat_edad = "18-39"
        elif edad <= 59:
            cat_edad = "40-59"
        elif edad <= 74:
            cat_edad = "60-74"
        else:
            cat_edad = "75+"
        derivadas["grupo_edad"] = {"estado": "valor_registrado", "valor": cat_edad}

    sexo = str(datos_basicos.get("sexo") or "").strip().upper()
    if sexo in ("M", "F"):
        derivadas["sexo_cat"] = {"estado": "valor_registrado", "valor": sexo}

    temp = datos_basicos.get("temperatura")
    if isinstance(temp, (int, float)) and not isinstance(temp, bool) and np.isfinite(temp):
        if temp <= 37.5:
            cat_temp = "<=37.5"
        elif temp <= 38.4:
            cat_temp = "37.6-38.4"
        else:
            cat_temp = ">=38.5"
        derivadas["temperatura_cat"] = {"estado": "valor_registrado", "valor": cat_temp}

    spo2 = datos_basicos.get("saturacion_o2")
    if isinstance(spo2, (int, float)) and not isinstance(spo2, bool) and np.isfinite(spo2):
        if spo2 >= 95:
            cat_spo2 = ">=95"
        elif spo2 >= 92:
            cat_spo2 = "92-94"
        elif spo2 >= 88:
            cat_spo2 = "88-91"
        else:
            cat_spo2 = "<88"
        derivadas["spo2_cat"] = {"estado": "valor_registrado", "valor": cat_spo2}

    rr = datos_basicos.get("frecuencia_respiratoria")
    if isinstance(rr, (int, float)) and not isinstance(rr, bool) and np.isfinite(rr) and rr >= 0:
        if rr < 12:
            cat_rr = "<12"
        elif rr <= 20:
            cat_rr = "12-20"
        elif rr <= 24:
            cat_rr = "21-24"
        elif rr <= 29:
            cat_rr = "25-29"
        else:
            cat_rr = ">=30"
        derivadas["rr_cat"] = {"estado": "valor_registrado", "valor": cat_rr}

    fc = datos_basicos.get("frecuencia_cardiaca")
    if isinstance(fc, (int, float)) and not isinstance(fc, bool) and np.isfinite(fc) and fc >= 0:
        if fc < 50:
            cat_fc = "<50"
        elif fc <= 100:
            cat_fc = "50-100"
        elif fc <= 120:
            cat_fc = "101-120"
        else:
            cat_fc = ">120"
        derivadas["fc_cat"] = {"estado": "valor_registrado", "valor": cat_fc}

    return derivadas


def _clasificar_nivel_completitud(completitud: float) -> str:
    if completitud >= 0.80:
        return "interpretable"
    if completitud >= 0.50:
        return "incompleto"
    return "informacion_insuficiente"


def evaluar_modelo_sintetico_consulta(
    modelo_id: str,
    evidencias_ampliadas: dict[str, Any],
    ruta_base: Path = RUTA_MODELOS_SINTETICOS_DEFECTO,
) -> dict[str, Any]:
    """
    Evalúa un modelo sintético experimental durante la consulta sin reentrenar,
    respetando explícitamente los estados valor_registrado, no_presente,
    no_evaluado y no_disponible, sin exponer metadatos de entrenamiento.
    """
    clave = validar_modelo_sintetico(modelo_id)
    pq = _cargar_paquete_sintetico(clave, ruta_base=ruta_base)
    bn = pq["modelo"]
    objetivo = pq["objetivo"]
    nombre_limpio = NOMBRES_LEGIBLES_CONSULTA_SINTETICOS.get(
        clave,
        str(ESPECIFICACIONES_MODELOS_SINTETICOS[clave]["nombre"]),
    )

    nodos_predictores = pq["nodos_predictores"]
    estados_por_variable = pq["estados_por_variable"]
    evidencias_utilizadas: dict[str, str] = {}
    evidencias_faltantes: list[str] = []
    evidencias_descartadas: list[dict[str, Any]] = []

    for var in nodos_predictores:
        entrada = (evidencias_ampliadas or {}).get(var)
        estados_modelo = estados_por_variable[var]

        if entrada is None:
            evidencias_faltantes.append(var)
            continue

        if isinstance(entrada, dict):
            estado_var = str(entrada.get("estado") or "no_evaluado").strip().lower()
            valor_bruto = entrada.get("valor")
        else:
            estado_var = "valor_registrado"
            valor_bruto = entrada

        if estado_var in ("no_evaluado", "no_disponible", "pendiente"):
            evidencias_faltantes.append(var)
            continue

        if estado_var == "no_presente":
            val_ausencia = ESTADO_NO_PRESENTE_POR_VARIABLE.get(var)
            if val_ausencia is None and valor_bruto is not None:
                candidato = str(valor_bruto).strip()
                if candidato in estados_modelo:
                    val_ausencia = candidato
            if val_ausencia and val_ausencia in estados_modelo:
                evidencias_utilizadas[var] = val_ausencia
            else:
                evidencias_faltantes.append(var)
            continue

        if estado_var != "valor_registrado":
            evidencias_descartadas.append(
                {
                    "variable": var,
                    "valor": valor_bruto,
                    "motivo": f"Estado de variable no reconocido ({estado_var}).",
                }
            )
            evidencias_faltantes.append(var)
            continue

        val_str = str(valor_bruto).strip() if valor_bruto is not None else ""
        if not val_str or val_str.upper() == "DESCONOCIDO":
            evidencias_faltantes.append(var)
            continue

        if val_str not in estados_modelo:
            evidencias_descartadas.append(
                {
                    "variable": var,
                    "valor": val_str,
                    "motivo": "Valor fuera del dominio del modelo.",
                }
            )
            evidencias_faltantes.append(var)
            continue

        evidencias_utilizadas[var] = val_str

    total_requeridas = len(nodos_predictores)
    validas = len(evidencias_utilizadas)
    completitud = round(validas / total_requeridas, 4) if total_requeridas > 0 else 0.0
    completitud_pct = round(completitud * 100.0, 2)
    nivel = _clasificar_nivel_completitud(completitud)

    advertencias: list[str] = []
    prob: float | None = None
    prob_pct: float | None = None
    resultado_interpretable = False

    if nivel == "informacion_insuficiente":
        advertencias.append(MENSAJE_INFORMACION_INSUFICIENTE)
        explicacion = (
            f"Se registraron {validas} de {total_requeridas} variables requeridas "
            f"({completitud_pct:.0f} %). {MENSAJE_INFORMACION_INSUFICIENTE}"
        )
    else:
        infer = pq.get("motor_inferencia") or VariableElimination(bn)
        q = infer.query(variables=[objetivo], evidence=evidencias_utilizadas, show_progress=False)
        vals = np.asarray(q.values, dtype=np.float64)
        target_states = pq["target_states"]
        idx_pos = target_states.index("1") if "1" in target_states else 1
        total = float(vals.sum())
        prob_calc = float(vals[idx_pos] / total) if total > 0 else 0.0
        prob = round(prob_calc, 6)
        prob_pct = round(prob_calc * 100.0, 2)

        if nivel == "interpretable":
            resultado_interpretable = True
            explicacion = (
                f"Calculado con {validas} de {total_requeridas} variables evaluadas "
                f"({completitud_pct:.0f} % de completitud). Modelo experimental en mejora; "
                "no integra el ranking clínico principal."
            )
        else:
            resultado_interpretable = False
            advertencias.append(
                "Evidencia incompleta (50 %–79 %): interprete este valor con cautela clínica."
            )
            explicacion = (
                f"Calculado parcialmente con {validas} de {total_requeridas} variables evaluadas "
                f"({completitud_pct:.0f} % de completitud). Complete las variables faltantes para "
                "mejorar la interpretabilidad."
            )

    return {
        "modelo_id": clave,
        "nombre": nombre_limpio,
        "probabilidad": prob,
        "probabilidad_porcentaje": prob_pct,
        "estado": METADATOS_SINTETICOS_OBLIGATORIOS["estado"],
        "evidencias_utilizadas": evidencias_utilizadas,
        "evidencias_faltantes": evidencias_faltantes,
        "evidencias_descartadas": evidencias_descartadas,
        "completitud_evidencias": completitud,
        "completitud_porcentaje": completitud_pct,
        "nivel_completitud": nivel,
        "resultado_interpretable": resultado_interpretable,
        "advertencias": advertencias,
        "explicacion_breve": explicacion,
    }


def evaluar_modelos_sinteticos_consulta(
    evidencias_ampliadas: dict[str, Any] | None = None,
    datos_basicos: dict[str, Any] | None = None,
    ruta_base: Path = RUTA_MODELOS_SINTETICOS_DEFECTO,
) -> tuple[list[dict[str, Any]], int, list[dict[str, str]]]:
    """
    Ejecuta los 12 modelos sintéticos experimentales con aislamiento de fallos por modelo.
    Devuelve (resultados_ordenados, cantidad_ejecutados_ok, errores_por_modelo).
    """
    combinadas = derivar_evidencias_sinteticas_desde_datos_basicos(datos_basicos)
    for var, valor in (evidencias_ampliadas or {}).items():
        if valor is None:
            continue
        if isinstance(valor, dict):
            estado = str(valor.get("estado") or "").strip().lower()
            if estado in ("no_evaluado", "no_disponible", "pendiente") and var in combinadas:
                continue
        combinadas[str(var)] = valor

    resultados: list[dict[str, Any]] = []
    errores: list[dict[str, str]] = []
    ejecutados_ok = 0

    for clave in MODELOS_SINTETICOS_DOCE:
        try:
            res = evaluar_modelo_sintetico_consulta(
                modelo_id=clave,
                evidencias_ampliadas=combinadas,
                ruta_base=ruta_base,
            )
            resultados.append(res)
            ejecutados_ok += 1
        except Exception as exc:
            errores.append(
                {
                    "modelo_id": clave,
                    "grupo": "experimental",
                    "error": str(exc),
                }
            )
            predictores = list(ESPECIFICACIONES_MODELOS_SINTETICOS[clave]["predictores"])
            resultados.append(
                {
                    "modelo_id": clave,
                    "nombre": NOMBRES_LEGIBLES_CONSULTA_SINTETICOS.get(clave, clave),
                    "probabilidad": None,
                    "probabilidad_porcentaje": None,
                    "estado": METADATOS_SINTETICOS_OBLIGATORIOS["estado"],
                    "evidencias_utilizadas": {},
                    "evidencias_faltantes": predictores,
                    "evidencias_descartadas": [],
                    "completitud_evidencias": 0.0,
                    "completitud_porcentaje": 0.0,
                    "nivel_completitud": "informacion_insuficiente",
                    "resultado_interpretable": False,
                    "advertencias": [
                        "No fue posible ejecutar este modelo experimental en esta consulta.",
                        MENSAJE_INFORMACION_INSUFICIENTE,
                    ],
                    "explicacion_breve": "Modelo temporalmente no disponible durante esta evaluación.",
                }
            )

    resultados.sort(
        key=lambda item: (
            -(item.get("completitud_evidencias") or 0.0),
            -(item["probabilidad"] if item.get("probabilidad") is not None else -1.0),
            str(item.get("nombre") or ""),
        )
    )
    return resultados, ejecutados_ok, errores
