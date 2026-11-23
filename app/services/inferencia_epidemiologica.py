import hashlib
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.services.arquitectura_modelos_bayesianos import (
    _convertir_a_nativo,
    _ruta_relativa_segura,
)
from app.services.generador_datos_sinteticos_respiratorios import (
    MODELOS_SINTETICOS_DOCE,
)
from app.services.inferencia_sintetica import (
    listar_modelos_sinteticos_admin,
    obtener_detalle_modelo_sintetico_admin,
    obtener_modelo_bn_sintetico,
    simular_modelo_sintetico_admin,
)

ESTADO_MODULO_EPIDEMIOLOGICO = "HISTORICO_NO_OPERATIVO"
MENSAJE_MODULO_EPIDEMIOLOGICO_RETIRADO = (
    "HISTORICO_NO_OPERATIVO: los modelos epidemiológicos SUSALUD anteriores fueron retirados "
    "y reemplazados por los 12 modelos sintéticos EXPERIMENTAL_EN_MEJORA en "
    "app/modelos_bayesianos_sinteticos/ (POST /diagnostico/evaluacion-ampliada y "
    "GET /admin/modelos-probabilisticos/catalogo)."
)

MODELOS_CLINICOS_ADMITIDOS: tuple[str, ...] = (
    "neumonia",
    "insuficiencia_respiratoria",
    "epoc",
    "asma",
)

CATALOGO_POR_TIPO: dict[str, tuple[str, ...]] = {
    "clinico": MODELOS_CLINICOS_ADMITIDOS,
    "sintetico_experimental": MODELOS_SINTETICOS_DOCE,
}


class ModuloEpidemiologicoRetiradoError(RuntimeError):
    """Error controlado cuando se consultan modelos SUSALUD obsoletos retirados."""


@lru_cache(maxsize=16)
def _metadata_pkl_clinico_cacheada(ruta_str: str) -> dict[str, Any]:
    ruta = Path(ruta_str)
    if not ruta.exists():
        raise FileNotFoundError(f"Archivo PKL no encontrado: {ruta.name}")
    h = hashlib.sha256()
    with open(ruta, "rb") as fh:
        for bloque in iter(lambda: fh.read(65536), b""):
            h.update(bloque)
    digest = h.hexdigest().lower()
    stat = ruta.stat()
    return {
        "nombre_archivo": ruta.name,
        "ruta_relativa": _ruta_relativa_segura(ruta),
        "sha256": digest,
        "tamano_bytes": int(stat.st_size),
        "fecha_modificacion_iso": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
    }


def validar_tipo_y_modelo_catalogo(tipo: str, modelo_id: str) -> tuple[str, str]:
    """Valida tipo y modelo exclusivamente contra 'clinico' (4) y 'sintetico_experimental' (12)."""
    tipo_norm = str(tipo or "").strip().lower()
    modelo_norm = str(modelo_id or "").strip().lower()
    if tipo_norm not in CATALOGO_POR_TIPO:
        raise ValueError(
            f"Tipo de modelo desconocido o retirado: '{tipo}'. Tipos vigentes: clinico, sintetico_experimental."
        )
    if modelo_norm not in CATALOGO_POR_TIPO[tipo_norm]:
        raise KeyError(
            f"El modelo '{modelo_id}' no pertenece a la categoría vigente '{tipo_norm}'."
        )
    return tipo_norm, modelo_norm


def listar_modelos_epidemiologicos() -> list[dict[str, Any]]:
    raise ModuloEpidemiologicoRetiradoError(MENSAJE_MODULO_EPIDEMIOLOGICO_RETIRADO)


def obtener_detalle_modelo_epidemiologico(modelo_id: str) -> dict[str, Any]:
    raise ModuloEpidemiologicoRetiradoError(
        f"{MENSAJE_MODULO_EPIDEMIOLOGICO_RETIRADO} Modelo consultado: '{modelo_id}'."
    )


def inferir_modelos_epidemiologicos(evidencias: dict[str, Any]) -> dict[str, Any]:
    raise ModuloEpidemiologicoRetiradoError(MENSAJE_MODULO_EPIDEMIOLOGICO_RETIRADO)


def listar_catalogo_admin(tipo: str | None = None) -> list[dict[str, Any]]:
    """
    Lista exactamente los 16 modelos vigentes del Explorador administrativo:
    4 modelos clínicos principales + 12 modelos sintéticos EXPERIMENTAL_EN_MEJORA.
    """
    if tipo is not None:
        tipo_norm = tipo.strip().lower()
        if tipo_norm not in CATALOGO_POR_TIPO:
            raise ValueError(
                f"Filtro de tipo inválido o retirado: '{tipo}'. Tipos vigentes: clinico, sintetico_experimental."
            )
        tipos_a_listar = (tipo_norm,)
    else:
        tipos_a_listar = ("clinico", "sintetico_experimental")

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
        if t_cat == "sintetico_experimental":
            resumenes.extend(listar_modelos_sinteticos_admin())
            continue

        for modelo_id in CATALOGO_POR_TIPO["clinico"]:
            cfg = cargar_json_clinico(ruta_cfg_clinico(modelo_id))
            met = cargar_json_clinico(ruta_met_clinico(modelo_id))
            bn = cargar_modelo_clinico(modelo_id)
            meta_pkl = _metadata_pkl_clinico_cacheada(str(ruta_pkl_clinico(modelo_id)))
            resumenes.append(
                {
                    "tipo_categoria": "clinico",
                    "etiqueta_categoria": "Clínico",
                    "clave": modelo_id,
                    "nombre": nombres_clin[modelo_id],
                    "nombre_modelo": str(cfg.get("nombre", CONFIGURACIONES_MODELOS[modelo_id]["nombre"])),
                    "version": str(cfg.get("version", "1.0.0")),
                    "estado": str(cfg.get("estado", "CANDIDATO")),
                    "origen_datos": "COHORTE_CLINICA_V1",
                    "uso_clinico": True,
                    "ranking_clinico": True,
                    "validacion_clinica": False,
                    "metricas_sinteticas": False,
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

    return resumenes


def obtener_detalle_no_clinico_catalogo(tipo: str, modelo_id: str) -> dict[str, Any]:
    """Devuelve detalle completo del modelo sintético experimental vigente."""
    tipo_norm, clave = validar_tipo_y_modelo_catalogo(tipo, modelo_id)
    if tipo_norm != "sintetico_experimental":
        raise ValueError("Para modelos clínicos se utiliza la vista clínica estándar.")
    return obtener_detalle_modelo_sintetico_admin(clave)


def obtener_modelo_bn_catalogo(tipo: str, modelo_id: str) -> Any:
    """Devuelve el objeto DiscreteBayesianNetwork cargado con caché para modelos vigentes."""
    tipo_norm, clave = validar_tipo_y_modelo_catalogo(tipo, modelo_id)
    if tipo_norm == "clinico":
        from app.services.inferencia_bayesiana import cargar_modelo

        return cargar_modelo(clave)
    return obtener_modelo_bn_sintetico(clave)


def simular_catalogo_admin_epi_o_exp(
    tipo: str,
    modelo_id: str,
    evidencias: dict[str, Any],
) -> dict[str, Any]:
    """Ejecuta simulación administrativa para modelos sintéticos experimentales vigentes."""
    tipo_norm, clave = validar_tipo_y_modelo_catalogo(tipo, modelo_id)
    if tipo_norm == "clinico":
        raise ValueError("Use el simulador clínico estándar para tipo 'clinico'.")
    return simular_modelo_sintetico_admin(clave, evidencias)
