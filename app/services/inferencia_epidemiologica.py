import hashlib
import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib

from app.services.arquitectura_modelos_bayesianos import (
    RUTA_MODELOS_PREDETERMINADA,
    _convertir_a_nativo,
    _ruta_relativa_segura,
)
from app.services.cohorte_susalud import ARQUITECTURA_CANDIDATOS_SUSALUD
from app.services.entrenamiento_epidemiologico import (
    MODELOS_BLOQUEADOS_INSUFICIENTES,
    MODELOS_CLINICOS_INTACTOS,
    MODELOS_EXPERIMENTALES_REALES,
    MODELO_DEMOSTRACION_SINTETICA,
    PREDICTORES_BASE,
    RUTA_MODELOS_EPIDEMIOLOGICOS_DEFECTO,
    RUTA_MODELOS_EXPERIMENTALES_DEFECTO,
    inferir_evidencia_epidemiologica,
)

MODELOS_EPIDEMIOLOGICOS_ADMITIDOS: tuple[str, ...] = (
    "bronquitis_aguda",
    "laringitis_aguda",
    "covid_19",
    "cancer_pulmon",
)

MODELOS_EXPERIMENTALES_CAT: tuple[str, ...] = (
    "fibrosis_pulmonar",
    *MODELOS_EXPERIMENTALES_REALES,
)

FUENTE_EPIDEMIOLOGICA = "SUSALUD TEDEF 2025 septiembre-diciembre"
ADVERTENCIA_GENERAL_EPIDEMIOLOGICA = (
    "El resultado describe una asociación epidemiológica basada en edad, sexo y mes. "
    "No constituye diagnóstico médico."
)

ESTADOS_ACEPTADOS_DEFECTO: dict[str, list[str]] = {
    "grupo_edad": ["0-11", "12-17", "18-29", "30-44", "45-59", "60-74", "75+", "DESCONOCIDO"],
    "sexo": ["F", "M"],
    "mes": ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"],
}

ARCHIVOS_REQUERIDOS_CON_PKL: tuple[str, ...] = (
    "configuracion.json",
    "metricas.json",
    "comparacion_umbrales.json",
    "ficha_modelo.json",
    "variables.json",
    "calibracion.json",
    "manifest_entrenamiento.json",
)

DICCIONARIO_VARIABLES_EPIDEMIOLOGICAS: dict[str, tuple[str, str, str]] = {
    "dx_bronquitis_aguda": ("Bronquitis aguda (J20)", "objetivo", "Objetivo"),
    "dx_laringitis_aguda": ("Laringitis aguda (J04)", "objetivo", "Objetivo"),
    "dx_covid_19": ("COVID-19 (U07.1/U07.2/J12.82)", "objetivo", "Objetivo"),
    "dx_cancer_pulmon": ("Cáncer de pulmón (C34)", "objetivo", "Objetivo"),
    "dx_fibrosis_pulmonar": ("Fibrosis pulmonar (J84.1/8/9)", "objetivo", "Objetivo"),
    "dx_influenza": ("Influenza (J09-J11)", "objetivo", "Objetivo"),
    "dx_bronquiectasias": ("Bronquiectasias (J47)", "objetivo", "Objetivo"),
    "dx_tuberculosis_pulmonar": ("Tuberculosis pulmonar (A15-A16)", "objetivo", "Objetivo"),
    "dx_derrame_pleural": ("Derrame pleural (J90-J91)", "objetivo", "Objetivo"),
    "dx_embolia_pulmonar": ("Embolia pulmonar (I26)", "objetivo", "Objetivo"),
    "dx_sdra": ("SDRA (J80)", "objetivo", "Objetivo"),
    "dx_paro_respiratorio": ("Paro respiratorio (R09.2)", "objetivo", "Objetivo"),
    "grupo_edad": ("Grupo de edad", "demografica", "Demográfica"),
    "sexo": ("Sexo", "demografica", "Demográfica"),
    "mes": ("Mes de prestación", "otra", "Temporal"),
}

CATALOGO_POR_TIPO: dict[str, tuple[str, ...]] = {
    "clinico": ("neumonia", "insuficiencia_respiratoria", "epoc", "asma"),
    "epidemiologico": MODELOS_EPIDEMIOLOGICOS_ADMITIDOS,
    "experimental": MODELOS_EXPERIMENTALES_CAT,
    "bloqueado": MODELOS_BLOQUEADOS_INSUFICIENTES,
    "conceptual": (MODELO_DEMOSTRACION_SINTETICA,),
}


def validar_modelo_epidemiologico_permitido(modelo_id: str) -> str:
    """Valida por lista blanca que el identificador pertenezca a los 4 modelos aprobados."""
    clave = str(modelo_id or "").strip().lower()
    if clave not in MODELOS_EPIDEMIOLOGICOS_ADMITIDOS:
        raise KeyError(
            f"El modelo epidemiológico '{modelo_id}' no existe o no está habilitado para uso operativo."
        )
    return clave


def validar_tipo_y_modelo_catalogo(tipo: str, modelo_id: str) -> tuple[str, str]:
    """Valida tipo de catálogo y modelo contra listas blancas estrictas (nunca rutas de cliente)."""
    tipo_norm = str(tipo or "").strip().lower()
    modelo_norm = str(modelo_id or "").strip().lower()
    if tipo_norm not in CATALOGO_POR_TIPO:
        raise ValueError(f"Tipo de modelo desconocido: '{tipo}'.")
    if modelo_norm not in CATALOGO_POR_TIPO[tipo_norm]:
        raise KeyError(
            f"El modelo '{modelo_id}' no pertenece a la categoría '{tipo_norm}'."
        )
    return tipo_norm, modelo_norm


def _directorio_base_por_tipo(tipo: str) -> Path:
    if tipo == "clinico":
        return RUTA_MODELOS_PREDETERMINADA
    if tipo == "epidemiologico":
        return RUTA_MODELOS_EPIDEMIOLOGICOS_DEFECTO
    return RUTA_MODELOS_EXPERIMENTALES_DEFECTO


@lru_cache(maxsize=64)
def _leer_json_ruta_cacheada(ruta_str: str) -> dict[str, Any]:
    ruta = Path(ruta_str)
    if not ruta.exists():
        raise FileNotFoundError(f"Archivo requerido no encontrado: {ruta.name}")
    with open(ruta, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Formato JSON inválido en {ruta.name}")
    return data


@lru_cache(maxsize=32)
def _cargar_modelo_pkl_cacheado(ruta_str: str) -> Any:
    ruta = Path(ruta_str)
    if not ruta.exists():
        raise FileNotFoundError(f"Archivo PKL no encontrado: {ruta.name}")
    modelo = joblib.load(ruta)
    if not bool(modelo.check_model()):
        raise ValueError(f"El modelo '{ruta.name}' no superó check_model().")
    return modelo


@lru_cache(maxsize=32)
def _leer_sha256_txt_cacheado(ruta_str: str) -> dict[str, str]:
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
def _metadata_pkl_cacheada(ruta_str: str, ruta_sha_txt_str: str) -> dict[str, Any]:
    ruta = Path(ruta_str)
    if not ruta.exists():
        raise FileNotFoundError(f"Archivo PKL no encontrado: {ruta.name}")
    h = hashlib.sha256()
    with open(ruta, "rb") as fh:
        for bloque in iter(lambda: fh.read(65536), b""):
            h.update(bloque)
    digest = h.hexdigest().lower()
    stat = ruta.stat()
    sha_txt = _leer_sha256_txt_cacheado(ruta_sha_txt_str)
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


def _cargar_paquete_epidemiologico(carpeta: Path, modelo_id: str) -> dict[str, Any]:
    """Carga PKL y todos los JSON requeridos usando caché en memoria."""
    ruta_pkl = carpeta / f"modelo_{modelo_id}_v1.pkl"
    modelo = _cargar_modelo_pkl_cacheado(str(ruta_pkl))
    artefactos: dict[str, Any] = {
        nombre: _leer_json_ruta_cacheada(str(carpeta / nombre))
        for nombre in ARCHIVOS_REQUERIDOS_CON_PKL
    }
    meta_pkl = _metadata_pkl_cacheada(str(ruta_pkl), str(carpeta / "sha256.txt"))
    return {
        "modelo": modelo,
        "pkl_info": meta_pkl,
        **artefactos,
    }


def _politica_umbral_epidemiologico(modelo_id: str, configuracion: dict[str, Any]) -> dict[str, Any]:
    """
    Política explícita de umbral para integración operativa:
    - cancer_pulmon: umbral_operativo=None, estado_umbral='PENDIENTE_REVISION'
      (no usar mejor_f1=0.022265 por sensibilidad 0 en test; no reemplazar automáticamente por Youden).
    - bronquitis_aguda, laringitis_aguda, covid_19: umbral_experimental en modo EXPERIMENTAL.
    """
    if modelo_id == "cancer_pulmon":
        return {
            "umbral_operativo": None,
            "estado_umbral": "PENDIENTE_REVISION",
            "requiere_revision_umbral": True,
            "advertencia_umbral": (
                "Umbral operativo no asignado (PENDIENTE_REVISION): el punto de corte mejor_f1 "
                "de validación obtuvo sensibilidad 0 en test y su ajuste por Youden requiere aprobación."
            ),
        }

    umbral_exp = configuracion.get("umbral_experimental")
    return {
        "umbral_operativo": float(umbral_exp) if umbral_exp is not None else None,
        "estado_umbral": "EXPERIMENTAL" if umbral_exp is not None else "PENDIENTE_REVISION",
        "requiere_revision_umbral": umbral_exp is None,
        "advertencia_umbral": None,
    }


def _extraer_metricas_epi_reales(metricas_json: dict[str, Any]) -> dict[str, Any]:
    test = metricas_json.get("test") or {}
    return {
        "roc_auc": _convertir_a_nativo(test.get("roc_auc")),
        "pr_auc": _convertir_a_nativo(test.get("pr_auc")),
        "brier_score": _convertir_a_nativo(test.get("brier_score")),
        "log_loss": _convertir_a_nativo(test.get("log_loss")),
        "ece": _convertir_a_nativo(test.get("ece")),
        "prevalencia_base": _convertir_a_nativo(test.get("prevalencia_base")),
        "ratio_pr_sobre_prevalencia": _convertir_a_nativo(test.get("ratio_pr_auc_sobre_prevalencia")),
        "n_pacientes_test": _convertir_a_nativo(test.get("n_pacientes")),
        "positivos_test": _convertir_a_nativo(test.get("positivos_reales")),
    }


def listar_modelos_epidemiologicos() -> list[dict[str, Any]]:
    """Lista únicamente los 4 modelos epidemiológicos aprobados desde modelos_bayesianos_epidemiologicos/."""
    lista: list[dict[str, Any]] = []
    for modelo_id in MODELOS_EPIDEMIOLOGICOS_ADMITIDOS:
        carpeta = RUTA_MODELOS_EPIDEMIOLOGICOS_DEFECTO / modelo_id
        pq = _cargar_paquete_epidemiologico(carpeta, modelo_id)
        cfg = pq["configuracion.json"]
        ficha = pq["ficha_modelo.json"]
        met_json = pq["metricas.json"]
        vars_json = pq["variables.json"]
        pol_umb = _politica_umbral_epidemiologico(modelo_id, cfg)
        metricas_reales = _extraer_metricas_epi_reales(met_json)

        limitaciones = list(ficha.get("limitaciones", []))
        if pol_umb["advertencia_umbral"]:
            limitaciones.append(pol_umb["advertencia_umbral"])

        lista.append(
            {
                "modelo_id": modelo_id,
                "nombre": str(ficha.get("nombre", ARQUITECTURA_CANDIDATOS_SUSALUD[modelo_id]["nombre"])),
                "nombre_modelo": str(cfg.get("nombre", f"prosys_epi_{modelo_id}_v1")),
                "tipo_modelo": "EPIDEMIOLOGICO_EXPERIMENTAL",
                "estado": str(cfg.get("estado", "OPERATIVO_EPIDEMIOLOGICO")),
                "objetivo": str(cfg.get("objetivo", f"dx_{modelo_id}")),
                "regla_cie10": str(cfg.get("regla_cie10", "")),
                "fuente": FUENTE_EPIDEMIOLOGICA,
                "uso_clinico": False,
                "variables_entrada": list(cfg.get("predictores", PREDICTORES_BASE)),
                "estados_aceptados": dict(ESTADOS_ACEPTADOS_DEFECTO),
                "prevalencia_referencia": float(metricas_reales["prevalencia_base"] or 0.0),
                "umbral_operativo": pol_umb["umbral_operativo"],
                "estado_umbral": pol_umb["estado_umbral"],
                "metricas": metricas_reales,
                "sha256_pkl": pq["pkl_info"]["sha256"],
                "limitaciones": limitaciones,
                "advertencia": str(
                    ficha.get("advertencia_obligatoria", ADVERTENCIA_GENERAL_EPIDEMIOLOGICA)
                ),
            }
        )
    return lista


def obtener_detalle_modelo_epidemiologico(modelo_id: str) -> dict[str, Any]:
    """Devuelve detalle completo de uno de los 4 modelos epidemiológicos operativos."""
    clave = validar_modelo_epidemiologico_permitido(modelo_id)
    resumen = next(m for m in listar_modelos_epidemiologicos() if m["modelo_id"] == clave)
    carpeta = RUTA_MODELOS_EPIDEMIOLOGICOS_DEFECTO / clave
    pq = _cargar_paquete_epidemiologico(carpeta, clave)
    cfg = pq["configuracion.json"]
    cal = pq["calibracion.json"]
    man = pq["manifest_entrenamiento.json"]
    umb = pq["comparacion_umbrales.json"]

    return {
        **resumen,
        "estructura": str(cfg.get("estructura", "")),
        "estimador": str(cfg.get("estimador", "")),
        "estrategia_desbalance": str(cfg.get("estrategia_desbalance", "")),
        "calibracion_test": _convertir_a_nativo(cal.get("test", {})),
        "umbrales_referencia": {
            "nota": str(umb.get("nota", "")),
            "umbral_seleccionado_validacion": (
                None if clave == "cancer_pulmon" else _convertir_a_nativo(umb.get("umbral_seleccionado"))
            ),
            "criterio_original": str(umb.get("criterio_seleccion", "")),
            "politica_integracion": resumen["estado_umbral"],
        },
        "archivo_pkl": pq["pkl_info"],
        "manifest_entrenamiento": _convertir_a_nativo(man),
        "variables_detalle": _convertir_a_nativo(pq["variables.json"]),
    }


def inferir_modelos_epidemiologicos(evidencias: dict[str, Any]) -> dict[str, Any]:
    """
    Ejecuta inferencia bayesiana epidemiológica real (VariableElimination) sobre los 4
    modelos aprobados de SUSALUD sin hardcodear probabilidades ni modificar estado en BD.
    """
    evidencias_limpias: dict[str, Any] = {
        str(k): v
        for k, v in (evidencias or {}).items()
        if v is not None and str(v).strip() != ""
    }

    resultados_modelos: list[dict[str, Any]] = []
    for modelo_id in MODELOS_EPIDEMIOLOGICOS_ADMITIDOS:
        carpeta = RUTA_MODELOS_EPIDEMIOLOGICOS_DEFECTO / modelo_id
        pq = _cargar_paquete_epidemiologico(carpeta, modelo_id)
        cfg = pq["configuracion.json"]
        ficha = pq["ficha_modelo.json"]
        met_json = pq["metricas.json"]
        modelo_bn = pq["modelo"]

        inf = inferir_evidencia_epidemiologica(
            modelo=modelo_bn,
            target=str(cfg.get("objetivo", f"dx_{modelo_id}")),
            evidencias=evidencias_limpias,
            regla_categorias=cfg.get("regla_categorias"),
        )

        prob = float(inf["probabilidad_presencia"])
        prob_pct = round(prob * 100.0, 4)
        metricas_reales = _extraer_metricas_epi_reales(met_json)
        prev_ref = float(metricas_reales["prevalencia_base"] or 0.0)
        ratio_prev = round(prob / prev_ref, 4) if prev_ref > 0 else 0.0

        pol_umb = _politica_umbral_epidemiologico(modelo_id, cfg)
        umbral_op = pol_umb["umbral_operativo"]
        if modelo_id == "cancer_pulmon" or umbral_op is None:
            supera_umb = None
            etiqueta_umb = None
        else:
            supera_umb = bool(prob >= float(umbral_op))
            etiqueta_umb = (
                "Supera el umbral experimental"
                if supera_umb
                else "Por debajo del umbral experimental"
            )

        descartadas_lista = [
            {
                "variable": str(var),
                "valor": str(info.get("valor", "")),
                "motivo": str(info.get("motivo", "Estado desconocido.")),
            }
            for var, info in inf["evidencias_descartadas"].items()
        ]

        advertencias = [
            "Probabilidad según perfil demográfico y temporal (SUSALUD TEDEF 2025).",
            "Asociación epidemiológica estimada; resultado experimental que no constituye diagnóstico.",
        ]
        if pol_umb["advertencia_umbral"]:
            advertencias.append(pol_umb["advertencia_umbral"])
        if len(inf["evidencias_utilizadas"]) == 0:
            advertencias.append(
                "Sin evidencias válidas reconocidas; la estimación corresponde a la prevalencia base del modelo."
            )

        resultados_modelos.append(
            {
                "modelo_id": modelo_id,
                "nombre": str(ficha.get("nombre", ARQUITECTURA_CANDIDATOS_SUSALUD[modelo_id]["nombre"])),
                "tipo_modelo": "EPIDEMIOLOGICO_EXPERIMENTAL",
                "probabilidad": round(prob, 8),
                "probabilidad_porcentaje": prob_pct,
                "prevalencia_referencia": prev_ref,
                "ratio_sobre_prevalencia": ratio_prev,
                "estado": str(cfg.get("estado", "OPERATIVO_EPIDEMIOLOGICO")),
                "umbral_operativo": umbral_op,
                "estado_umbral": pol_umb["estado_umbral"],
                "supera_umbral_experimental": supera_umb,
                "etiqueta_umbral": etiqueta_umb,
                "evidencias_utilizadas": dict(inf["evidencias_utilizadas"]),
                "evidencias_descartadas": descartadas_lista,
                "metricas": metricas_reales,
                "limitaciones": list(ficha.get("limitaciones", [])),
                "advertencias": advertencias,
            }
        )

    return {
        "tipo_resultado": "EPIDEMIOLOGICO_EXPERIMENTAL",
        "fuente": FUENTE_EPIDEMIOLOGICA,
        "modelos": resultados_modelos,
        "advertencia_general": ADVERTENCIA_GENERAL_EPIDEMIOLOGICA,
    }


# ---------------------------------------------------------------------------
# Catálogo unificado administrativo de solo lectura (Clínicos + Epi + Exp + Bloq + Conceptual)
# ---------------------------------------------------------------------------


def listar_catalogo_admin(tipo: str | None = None) -> list[dict[str, Any]]:
    """Lista los 16 modelos del sistema categorizados para el Explorador administrativo."""
    if tipo is not None:
        tipo_norm = tipo.strip().lower()
        if tipo_norm not in CATALOGO_POR_TIPO:
            raise ValueError(f"Filtro de tipo inválido: '{tipo}'.")
        tipos_a_listar = (tipo_norm,)
    else:
        tipos_a_listar = ("clinico", "epidemiologico", "experimental", "bloqueado", "conceptual")

    from app.services.inferencia_bayesiana import (
        cargar_archivo_json as cargar_json_clinico,
        cargar_modelo as cargar_modelo_clinico,
        obtener_ruta_archivo_modelo as ruta_pkl_clinico,
        obtener_ruta_configuracion as ruta_cfg_clinico,
        obtener_ruta_metricas as ruta_met_clinico,
        obtener_umbral_experimental as umbral_clinico,
    )
    from app.services.preparacion_entrenamiento import CONFIGURACIONES_MODELOS

    nombres_clin = {
        "neumonia": "Neumonía",
        "insuficiencia_respiratoria": "Insuficiencia respiratoria",
        "epoc": "EPOC",
        "asma": "Asma",
    }

    resumenes: list[dict[str, Any]] = []
    for t_cat in tipos_a_listar:
        for modelo_id in CATALOGO_POR_TIPO[t_cat]:
            if t_cat == "clinico":
                cfg = cargar_json_clinico(ruta_cfg_clinico(modelo_id))
                met = cargar_json_clinico(ruta_met_clinico(modelo_id))
                bn = cargar_modelo_clinico(modelo_id)
                meta_pkl = _metadata_pkl_cacheada(str(ruta_pkl_clinico(modelo_id)), "")
                resumenes.append(
                    {
                        "tipo_categoria": "clinico",
                        "etiqueta_categoria": "Clínico",
                        "clave": modelo_id,
                        "nombre": nombres_clin[modelo_id],
                        "nombre_modelo": str(cfg.get("nombre", CONFIGURACIONES_MODELOS[modelo_id]["nombre"])),
                        "version": str(cfg.get("version", "1.0.0")),
                        "estado": str(cfg.get("estado", "CANDIDATO")),
                        "objetivo": str(cfg.get("objetivo", CONFIGURACIONES_MODELOS[modelo_id]["objetivo"])),
                        "nodos": len(list(bn.nodes())),
                        "aristas": len(list(bn.edges())),
                        "roc_auc": _convertir_a_nativo(met.get("roc_auc")),
                        "pr_auc": None,
                        "umbral": round(umbral_clinico(modelo_id), 4),
                        "validado": bool(bn.check_model()),
                        "tiene_pkl": True,
                        "permite_cpd": True,
                        "permite_simulacion": True,
                        "solo_administrador": True,
                        "sha256_pkl": meta_pkl["sha256"],
                        "advertencias": [],
                    }
                )
            elif t_cat == "conceptual":
                carpeta = RUTA_MODELOS_EXPERIMENTALES_DEFECTO / modelo_id
                diseno = _leer_json_ruta_cacheada(str(carpeta / "diseno_tecnico.json"))
                ficha = _leer_json_ruta_cacheada(str(carpeta / "ficha_modelo.json"))
                vars_j = _leer_json_ruta_cacheada(str(carpeta / "variables.json"))
                resumenes.append(
                    {
                        "tipo_categoria": "conceptual",
                        "etiqueta_categoria": "Conceptual",
                        "clave": modelo_id,
                        "nombre": str(ficha.get("nombre", "Paro respiratorio")),
                        "nombre_modelo": "diseno_conceptual_paro_respiratorio",
                        "version": "conceptual",
                        "estado": str(diseno.get("estado", "DEMOSTRACION_SINTETICA")),
                        "objetivo": str(vars_j.get("objetivo", {}).get("nombre", "dx_paro_respiratorio")),
                        "nodos": 0,
                        "aristas": 0,
                        "roc_auc": None,
                        "pr_auc": None,
                        "umbral": None,
                        "validado": False,
                        "tiene_pkl": False,
                        "permite_cpd": False,
                        "permite_simulacion": False,
                        "solo_administrador": True,
                        "sha256_pkl": None,
                        "advertencias": list(diseno.get("ficha_limitaciones", [])),
                    }
                )
            else:
                carpeta = _directorio_base_por_tipo(t_cat) / modelo_id
                pq = _cargar_paquete_epidemiologico(carpeta, modelo_id)
                cfg = pq["configuracion.json"]
                ficha = pq["ficha_modelo.json"]
                met = pq["metricas.json"]
                bn = pq["modelo"]
                test_met = met.get("test") or {}
                pol_umb = (
                    _politica_umbral_epidemiologico(modelo_id, cfg)
                    if t_cat == "epidemiologico"
                    else {"umbral_operativo": cfg.get("umbral_experimental")}
                )
                etq_map = {
                    "epidemiologico": "Epidemiológico",
                    "experimental": "Experimental",
                    "bloqueado": "Bloqueado",
                }
                resumenes.append(
                    {
                        "tipo_categoria": t_cat,
                        "etiqueta_categoria": etq_map[t_cat],
                        "clave": modelo_id,
                        "nombre": str(ficha.get("nombre", ARQUITECTURA_CANDIDATOS_SUSALUD[modelo_id]["nombre"])),
                        "nombre_modelo": str(cfg.get("nombre", modelo_id)),
                        "version": str(cfg.get("version", "1.0.0")),
                        "estado": str(cfg.get("estado", "")),
                        "objetivo": str(cfg.get("objetivo", f"dx_{modelo_id}")),
                        "nodos": len(list(bn.nodes())),
                        "aristas": len(list(bn.edges())),
                        "roc_auc": _convertir_a_nativo(test_met.get("roc_auc")),
                        "pr_auc": _convertir_a_nativo(test_met.get("pr_auc")),
                        "umbral": _convertir_a_nativo(pol_umb["umbral_operativo"]),
                        "validado": bool(bn.check_model()),
                        "tiene_pkl": True,
                        "permite_cpd": True,
                        "permite_simulacion": t_cat in ("epidemiologico", "experimental"),
                        "solo_administrador": True,
                        "sha256_pkl": pq["pkl_info"]["sha256"],
                        "advertencias": [str(ficha.get("advertencia_obligatoria", ""))],
                    }
                )

    return resumenes


def obtener_detalle_no_clinico_catalogo(tipo: str, modelo_id: str) -> dict[str, Any]:
    """Devuelve detalle completo para modelos epidemiológicos, experimentales, bloqueados o conceptual."""
    tipo_norm, clave = validar_tipo_y_modelo_catalogo(tipo, modelo_id)
    if tipo_norm == "clinico":
        raise ValueError("Para modelos clínicos se utiliza la vista clínica estándar.")

    carpeta = _directorio_base_por_tipo(tipo_norm) / clave
    if tipo_norm == "conceptual":
        diseno = _leer_json_ruta_cacheada(str(carpeta / "diseno_tecnico.json"))
        ficha = _leer_json_ruta_cacheada(str(carpeta / "ficha_modelo.json"))
        vars_j = _leer_json_ruta_cacheada(str(carpeta / "variables.json"))
        man = _leer_json_ruta_cacheada(str(carpeta / "manifest_entrenamiento.json"))
        conteos = ficha.get("conteos_reales") or {}
        pacientes_reales = int(
            conteos.get("pos_train", 0) + conteos.get("pos_val", 0) + conteos.get("pos_test", 0)
        )
        return {
            "tipo_categoria": "conceptual",
            "clave": clave,
            "nombre_legible": str(ficha.get("nombre", "Paro respiratorio")),
            "nombre_modelo": "diseno_conceptual_paro_respiratorio",
            "version": "conceptual",
            "estado": str(diseno.get("estado", "DEMOSTRACION_SINTETICA")),
            "tipo_modelo": "Diseño conceptual sin PKL",
            "estructura": str(diseno.get("estructura_conceptual", {}).get("tipo", "")),
            "objetivo": str(vars_j.get("objetivo", {}).get("nombre", "dx_paro_respiratorio")),
            "objetivo_legible": "Paro respiratorio (R09.2)",
            "tiene_pkl": False,
            "permite_cpd": False,
            "permite_simulacion": False,
            "validado": False,
            "numero_nodos": 0,
            "numero_aristas": 0,
            "numero_cpds": 0,
            "archivo_pkl": None,
            "nodos": [],
            "aristas": [],
            "variables_evidencia": list(vars_j.get("variables_clinicas_requeridas_faltantes", [])),
            "advertencias": [str(diseno.get("justificacion_no_entrenamiento", ""))],
            "limitaciones": list(diseno.get("ficha_limitaciones", [])),
            "metricas_epidemiologicas": None,
            "diseno_conceptual": {
                "motivo_bloqueo": str(diseno.get("justificacion_no_entrenamiento", "")),
                "pacientes_reales": pacientes_reales,
                "regla_cie10": str(ficha.get("regla_cie10", "")),
                "sin_pkl": True,
                "sin_cpd": True,
                "sin_simulador": True,
                "datos_sinteticos_generados": bool(diseno.get("datos_sinteticos_generados", False)),
                "variables_propuestas": _convertir_a_nativo(diseno.get("variables_propuestas", [])),
                "variables_clinicas_requeridas": _convertir_a_nativo(
                    vars_j.get("variables_clinicas_requeridas_faltantes", [])
                ),
                "estructura_conceptual": _convertir_a_nativo(diseno.get("estructura_conceptual", {})),
                "contrato_simulacion_propuesto": _convertir_a_nativo(
                    diseno.get("contrato_simulacion_propuesto", {})
                ),
                "manifest": _convertir_a_nativo(man),
            },
        }

    pq = _cargar_paquete_epidemiologico(carpeta, clave)
    bn = pq["modelo"]
    cfg = pq["configuracion.json"]
    ficha = pq["ficha_modelo.json"]
    met = pq["metricas.json"]
    cal = pq["calibracion.json"]
    umb = pq["comparacion_umbrales.json"]

    objetivo = str(cfg.get("objetivo", f"dx_{clave}"))
    nodos_detalle: list[dict[str, Any]] = []
    variables_ev: list[str] = []
    for nodo in [str(n) for n in bn.nodes()]:
        es_obj = nodo == objetivo
        if not es_obj:
            variables_ev.append(nodo)
        n_leg, cat, etq_cat = DICCIONARIO_VARIABLES_EPIDEMIOLOGICAS.get(
            nodo, (nodo, "otra", "Variable epidemiológica")
        )
        cpd = bn.get_cpds(nodo)
        estados = [str(_convertir_a_nativo(e)) for e in (cpd.state_names.get(nodo, []) if cpd else [])]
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
            "origen_legible": DICCIONARIO_VARIABLES_EPIDEMIOLOGICAS.get(str(u), (str(u),))[0],
            "destino_legible": DICCIONARIO_VARIABLES_EPIDEMIOLOGICAS.get(str(v), (str(v),))[0],
        }
        for u, v in bn.edges()
    ]

    test_met = met.get("test") or {}
    val_met = met.get("validacion") or {}
    permite_sim = tipo_norm in ("epidemiologico", "experimental")
    limitaciones = list(ficha.get("limitaciones", []))
    advertencias = [
        str(ficha.get("advertencia_obligatoria", ADVERTENCIA_GENERAL_EPIDEMIOLOGICA)),
        "Modelo epidemiológico/administrativo; no incluye síntomas ni signos vitales clínicos.",
    ]
    if tipo_norm == "bloqueado":
        advertencias.append(
            "Modelo bloqueado por datos positivos insuficientes; simulador administrativo deshabilitado."
        )
    elif tipo_norm == "experimental":
        advertencias.append(
            "Modelo experimental solo para visualización y simulación administrativa; excluido del ranking operativo."
        )

    return {
        "tipo_categoria": tipo_norm,
        "clave": clave,
        "nombre_legible": str(ficha.get("nombre", ARQUITECTURA_CANDIDATOS_SUSALUD[clave]["nombre"])),
        "nombre_modelo": str(cfg.get("nombre", clave)),
        "version": str(cfg.get("version", "1.0.0")),
        "estado": str(cfg.get("estado", "")),
        "tipo_modelo": str(cfg.get("tipo_modelo", "DiscreteBayesianNetwork")),
        "estructura": str(cfg.get("estructura", "")),
        "estimador": cfg.get("estimador"),
        "estrategia_desbalance": cfg.get("estrategia_desbalance"),
        "semilla_utilizada": _convertir_a_nativo(cfg.get("semilla")),
        "fecha_entrenamiento": cfg.get("fecha_entrenamiento_utc"),
        "objetivo": objetivo,
        "objetivo_legible": DICCIONARIO_VARIABLES_EPIDEMIOLOGICAS.get(objetivo, (objetivo,))[0],
        "tiene_pkl": True,
        "permite_cpd": True,
        "permite_simulacion": permite_sim,
        "validado": bool(bn.check_model()),
        "numero_nodos": len(nodos_detalle),
        "numero_aristas": len(aristas_detalle),
        "numero_cpds": len(bn.get_cpds()),
        "archivo_pkl": pq["pkl_info"],
        "nodos": nodos_detalle,
        "aristas": aristas_detalle,
        "variables_evidencia": variables_ev,
        "advertencias": advertencias,
        "limitaciones": limitaciones,
        "metricas_epidemiologicas": {
            "validacion": {
                "n_pacientes": _convertir_a_nativo(val_met.get("n_pacientes")),
                "positivos": _convertir_a_nativo(val_met.get("positivos_reales")),
                "roc_auc": _convertir_a_nativo(val_met.get("roc_auc")),
                "pr_auc": _convertir_a_nativo(val_met.get("pr_auc")),
                "brier_score": _convertir_a_nativo(val_met.get("brier_score")),
                "ece": _convertir_a_nativo(val_met.get("ece")),
            },
            "test": {
                **_extraer_metricas_epi_reales(met),
                "calibration_intercept": _convertir_a_nativo(test_met.get("calibration_intercept")),
                "calibration_slope": _convertir_a_nativo(test_met.get("calibration_slope")),
            },
            "calibracion": _convertir_a_nativo(cal.get("test", {})),
            "umbral_experimental": (
                None if clave == "cancer_pulmon" else _convertir_a_nativo(umb.get("umbral_seleccionado"))
            ),
            "politica_umbral": (
                "PENDIENTE_REVISION" if clave == "cancer_pulmon" else str(umb.get("tipo_umbral", "NO_ASIGNADO"))
            ),
        },
        "diseno_conceptual": None,
    }


def obtener_modelo_bn_catalogo(tipo: str, modelo_id: str) -> Any:
    """Devuelve el objeto DiscreteBayesianNetwork cargado con caché solo si el tipo tiene PKL."""
    tipo_norm, clave = validar_tipo_y_modelo_catalogo(tipo, modelo_id)
    if tipo_norm == "conceptual":
        raise ValueError("El modelo conceptual no posee archivo PKL ni tablas CPD.")
    if tipo_norm == "clinico":
        from app.services.inferencia_bayesiana import cargar_modelo
        return cargar_modelo(clave)
    carpeta = _directorio_base_por_tipo(tipo_norm) / clave
    return _cargar_paquete_epidemiologico(carpeta, clave)["modelo"]


def simular_catalogo_admin_epi_o_exp(
    tipo: str,
    modelo_id: str,
    evidencias: dict[str, Any],
) -> dict[str, Any]:
    """
    Simulación administrativa de solo lectura para modelos epidemiológicos y experimentales.
    Nunca devuelve señal clínica, no guarda en BD y bloquea modelos bloqueados/conceptuales.
    """
    tipo_norm, clave = validar_tipo_y_modelo_catalogo(tipo, modelo_id)
    if tipo_norm in ("bloqueado", "conceptual"):
        raise ValueError(
            f"La simulación está deshabilitada para modelos de tipo '{tipo_norm}' ({clave})."
        )
    if tipo_norm == "clinico":
        raise ValueError("Use el simulador clínico estándar para tipo 'clinico'.")

    carpeta = _directorio_base_por_tipo(tipo_norm) / clave
    pq = _cargar_paquete_epidemiologico(carpeta, clave)
    cfg = pq["configuracion.json"]
    ficha = pq["ficha_modelo.json"]
    met = pq["metricas.json"]

    inf = inferir_evidencia_epidemiologica(
        modelo=pq["modelo"],
        target=str(cfg.get("objetivo", f"dx_{clave}")),
        evidencias=evidencias,
        regla_categorias=cfg.get("regla_categorias"),
    )
    prob = float(inf["probabilidad_presencia"])
    prob_aus = float(inf["probabilidad_ausencia"])
    prev_ref = float((met.get("test") or {}).get("prevalencia_base") or 0.0)
    ratio = round(prob / prev_ref, 4) if prev_ref > 0 else 0.0

    return {
        "tipo_categoria": tipo_norm,
        "modelo_id": clave,
        "nombre_legible": str(ficha.get("nombre", ARQUITECTURA_CANDIDATOS_SUSALUD[clave]["nombre"])),
        "nombre_modelo": str(cfg.get("nombre", clave)),
        "objetivo": str(cfg.get("objetivo", f"dx_{clave}")),
        "probabilidad_presencia": round(prob, 8),
        "probabilidad_ausencia": round(prob_aus, 8),
        "probabilidad_porcentaje": round(prob * 100.0, 4),
        "prevalencia_referencia": prev_ref,
        "ratio_sobre_prevalencia": ratio,
        "evidencias_utilizadas": dict(inf["evidencias_utilizadas"]),
        "evidencias_descartadas": dict(inf["evidencias_descartadas"]),
        "avisos_simulacion": [
            "Simulación administrativa de solo lectura (solo administrador).",
            "Asociación epidemiológica estimada; no constituye diagnóstico ni señal clínica.",
            "No crea consulta clínica ni guarda registros en Supabase.",
        ],
    }
