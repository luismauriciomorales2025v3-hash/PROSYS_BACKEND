import hashlib
import itertools
import json
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, status

from app.core.dependencies import exigir_admin
from app.models.usuario import Usuario
from app.schemas.admin_modelos import (
    ArchivoPklInfo,
    AristaModeloAdmin,
    CandidatoModeloFase1Admin,
    CandidatoRankingFase2Admin,
    CategoriaNodo,
    CoberturaDiagnosticaFase2Admin,
    ColumnaCpdAdmin,
    DetalleCatalogoModeloAdmin,
    DetalleCandidatoFase1Admin,
    DetalleCandidatoFase2Admin,
    DetalleEstructuraModeloAdmin,
    EstadoFase2Admin,
    ItemValidacionModeloAdmin,
    ListadoCandidatosFase1Admin,
    ListadoRankingFase2Admin,
    MetricasModeloAdmin,
    NodoModeloAdmin,
    RespuestaSimulacionAdmin,
    RespuestaSimulacionCatalogoAdmin,
    RespuestaValidacionModelosAdmin,
    ResumenAuditoriaDatasetAdmin,
    ResumenCatalogoModeloAdmin,
    ResumenModeloAdmin,
    SolicitudSimulacionAdmin,
    TablaCpdAdmin,
)
from app.services.generador_datos_sinteticos_respiratorios import (
    DICCIONARIO_VARIABLES_SINTETICAS,
)
from app.services.inferencia_epidemiologica import (
    listar_catalogo_admin as listar_catalogo_admin_srv,
    obtener_detalle_no_clinico_catalogo,
    obtener_modelo_bn_catalogo,
    simular_catalogo_admin_epi_o_exp,
    validar_tipo_y_modelo_catalogo,
)
from app.services.integracion_datos_clinicos import (
    ValidadorPrivacidadClinica,
)
from app.services.inferencia_bayesiana import (
    cargar_archivo_json,
    cargar_modelo,
    inferir_enfermedad,
    obtener_ruta_archivo_modelo,
    obtener_ruta_comparacion_umbrales,
    obtener_ruta_configuracion,
    obtener_ruta_metricas,
    obtener_umbral_experimental,
)
from app.services.preparacion_entrenamiento import CONFIGURACIONES_MODELOS


router = APIRouter(
    prefix="/admin/modelos-probabilisticos",
    tags=["Administración - Modelos Probabilísticos"],
)


NOMBRES_ENFERMEDADES: dict[str, str] = {
    "neumonia": "Neumonía",
    "insuficiencia_respiratoria": "Insuficiencia respiratoria",
    "epoc": "EPOC",
    "asma": "Asma",
}


DICCIONARIO_VARIABLES: dict[str, tuple[str, CategoriaNodo, str]] = {
    "dx_neumonia": ("Diagnóstico de neumonía", "objetivo", "Objetivo"),
    "dx_insuficiencia_respiratoria": (
        "Diagnóstico de insuficiencia respiratoria",
        "objetivo",
        "Objetivo",
    ),
    "dx_epoc": ("Diagnóstico de EPOC", "objetivo", "Objetivo"),
    "dx_asma": ("Diagnóstico de asma", "objetivo", "Objetivo"),
    "grupo_edad": ("Grupo de edad", "demografica", "Demográfica"),
    "sexo_cat": ("Sexo", "demografica", "Demográfica"),
    "disnea_cat": ("Disnea", "sintoma", "Síntoma"),
    "fiebre_cat": ("Fiebre", "sintoma", "Síntoma"),
    "dolor_toracico_cat": ("Dolor torácico", "sintoma", "Síntoma"),
    "tos_cat": ("Tos", "sintoma", "Síntoma"),
    "temperatura_cat": ("Temperatura", "signo_vital", "Signo vital"),
    "rr_cat": ("Frecuencia respiratoria", "signo_vital", "Signo vital"),
    "spo2_cat": ("Saturación de oxígeno", "signo_vital", "Signo vital"),
    "fc_cat": ("Frecuencia cardíaca", "signo_vital", "Signo vital"),
    "hipoxia_motivo_cat": ("Hipoxia", "signo_vital", "Signo vital"),
    "ant_neumonia": ("Antecedente de neumonía", "antecedente", "Antecedente"),
    "ant_insuficiencia_respiratoria": (
        "Antecedente de insuficiencia respiratoria",
        "antecedente",
        "Antecedente",
    ),
    "ant_epoc": ("Antecedente de EPOC", "antecedente", "Antecedente"),
    "ant_asma": ("Antecedente de asma", "antecedente", "Antecedente"),
}


NOTA_PROBABILISTICA = (
    "Las flechas representan dependencias probabilísticas definidas en el modelo. "
    "No demuestran causalidad clínica."
)


def _convertir_a_nativo(valor: Any) -> Any:
    if isinstance(valor, np.integer):
        return int(valor)
    if isinstance(valor, np.floating):
        return float(valor)
    if isinstance(valor, np.bool_):
        return bool(valor)
    if isinstance(valor, np.ndarray):
        return _convertir_a_nativo(valor.tolist())
    if isinstance(valor, (list, tuple)):
        return [_convertir_a_nativo(item) for item in valor]
    if isinstance(valor, dict):
        return {str(k): _convertir_a_nativo(v) for k, v in valor.items()}
    return valor


def _metadatos_presentacion(nombre_variable: str) -> tuple[str, CategoriaNodo, str]:
    if nombre_variable in DICCIONARIO_VARIABLES:
        return DICCIONARIO_VARIABLES[nombre_variable]
    if nombre_variable in DICCIONARIO_VARIABLES_SINTETICAS:
        info = DICCIONARIO_VARIABLES_SINTETICAS[nombre_variable]
        return (
            str(info["nombre_legible"]),
            str(info["categoria"]),  # type: ignore[return-value]
            str(info["etiqueta_categoria"]),
        )
    return (nombre_variable, "otra", "Variable clínica")


def _validar_enfermedad(enfermedad: str) -> str:
    clave = enfermedad.strip().lower()
    if clave not in CONFIGURACIONES_MODELOS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"El modelo probabilístico '{enfermedad}' no existe.",
        )
    return clave


def _ruta_relativa_pkl(enfermedad: str) -> str:
    return f"app/modelos_bayesianos/{enfermedad}/modelo_{enfermedad}_v1.pkl"


@lru_cache(maxsize=8)
def _calcular_metadata_archivo_pkl(enfermedad: str) -> ArchivoPklInfo:
    ruta_pkl = obtener_ruta_archivo_modelo(enfermedad)
    if not ruta_pkl.exists():
        raise FileNotFoundError(f"Archivo PKL no encontrado para {enfermedad}")

    hash_sha256 = hashlib.sha256()
    with open(ruta_pkl, "rb") as archivo:
        for bloque in iter(lambda: archivo.read(65536), b""):
            hash_sha256.update(bloque)

    stat = ruta_pkl.stat()
    fecha_mod = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()

    return ArchivoPklInfo(
        nombre_archivo=ruta_pkl.name,
        ruta_relativa=_ruta_relativa_pkl(enfermedad),
        sha256=hash_sha256.hexdigest(),
        tamano_bytes=int(stat.st_size),
        fecha_modificacion_iso=fecha_mod,
    )


def _construir_advertencias(
    enfermedad: str,
    umbral: float,
    metricas: dict[str, Any],
    comparacion: dict[str, Any],
    configuracion: dict[str, Any],
) -> tuple[list[str], list[str]]:
    advertencias: list[str] = []
    limitaciones: list[str] = []

    estado = str(configuracion.get("estado", "CANDIDATO"))
    if estado != "ACTIVO":
        limitaciones.append(
            f"Modelo experimental en estado {estado}; no posee validación clínica prospectiva."
        )

    mejor_f1 = comparacion.get("mejor_umbral_por_f1") or {}
    f1_ref = mejor_f1.get("f1_score", metricas.get("f1_score"))
    if enfermedad == "asma" and round(umbral, 4) == 0.05 and f1_ref == 0:
        msg_asma = (
            "Umbral experimental (5 %) con calibración limitada "
            "(F1 de referencia = 0.000 en la cohorte de prueba)."
        )
        advertencias.append(msg_asma)
        limitaciones.append(msg_asma)

    if enfermedad == "neumonia" and "temperatura_cat" in configuracion.get("variables", []):
        limitaciones.append(
            "La variable temperatura_cat solo contempla los intervalos '35.1-36.0' y '36.1-38.0' "
            "en la versión v1.0.0; temperaturas mayores a 38.0 °C se omiten como DESCONOCIDO."
        )

    adv_conf = configuracion.get("advertencia")
    if isinstance(adv_conf, str) and adv_conf.strip():
        limitaciones.append(adv_conf.strip())

    casos_prueba = metricas.get("casos_prueba")
    positivos_prueba = metricas.get("positivos_reales")
    if casos_prueba is not None and positivos_prueba is not None:
        limitaciones.append(
            f"Evaluado sobre cohorte académica de prueba de {casos_prueba} casos "
            f"({positivos_prueba} positivos reales)."
        )

    return advertencias, limitaciones


def _construir_metricas(
    enfermedad: str,
    configuracion: dict[str, Any],
    metricas: dict[str, Any],
    comparacion: dict[str, Any],
) -> MetricasModeloAdmin:
    umbral_exp = round(obtener_umbral_experimental(enfermedad), 4)
    mejor_f1 = comparacion.get("mejor_umbral_por_f1") or {}
    tiene_mejor_f1 = isinstance(mejor_f1, dict) and mejor_f1.get("umbral") is not None

    fuente_umbral = mejor_f1 if tiene_mejor_f1 else metricas
    criterio = (
        "Mejor umbral por F1-score en comparacion_umbrales.json"
        if tiene_mejor_f1
        else "Umbral predeterminado (0.50)"
    )

    matriz_bruta = fuente_umbral.get("matriz_confusion")
    matriz = (
        {str(k): int(v) for k, v in matriz_bruta.items()}
        if isinstance(matriz_bruta, dict)
        else None
    )

    return MetricasModeloAdmin(
        roc_auc=_convertir_a_nativo(metricas.get("roc_auc")),
        brier_score=_convertir_a_nativo(metricas.get("brier_score")),
        log_loss=_convertir_a_nativo(metricas.get("log_loss")),
        accuracy=_convertir_a_nativo(fuente_umbral.get("accuracy")),
        sensibilidad_recall=_convertir_a_nativo(fuente_umbral.get("sensibilidad_recall")),
        especificidad=_convertir_a_nativo(fuente_umbral.get("especificidad")),
        precision=_convertir_a_nativo(fuente_umbral.get("precision")),
        f1_score=_convertir_a_nativo(fuente_umbral.get("f1_score")),
        indice_youden=_convertir_a_nativo(fuente_umbral.get("indice_youden")),
        umbral_evaluacion=_convertir_a_nativo(fuente_umbral.get("umbral")),
        umbral_experimental=umbral_exp,
        criterio_seleccion_umbral=criterio,
        casos_entrenamiento=_convertir_a_nativo(configuracion.get("casos_entrenamiento")),
        casos_prueba=_convertir_a_nativo(metricas.get("casos_prueba")),
        pacientes_entrenamiento=_convertir_a_nativo(configuracion.get("pacientes_entrenamiento")),
        pacientes_prueba=_convertir_a_nativo(configuracion.get("pacientes_prueba")),
        positivos_entrenamiento=_convertir_a_nativo(configuracion.get("positivos_entrenamiento")),
        positivos_prueba=_convertir_a_nativo(metricas.get("positivos_reales")),
        matriz_confusion=matriz,
    )


def _serializar_cpd(enfermedad: str, modelo: Any, nodo: str) -> TablaCpdAdmin:
    cpd = modelo.get_cpds(nodo)
    if cpd is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"El nodo '{nodo}' no tiene una tabla CPD asociada.",
        )

    variables_orden = [str(v) for v in cpd.variables]
    variable_principal = str(cpd.variable)
    variables_evidencia = variables_orden[1:]

    nombre_legible, categoria, etiqueta_cat = _metadatos_presentacion(variable_principal)
    variables_evidencia_legibles = [
        _metadatos_presentacion(var)[0] for var in variables_evidencia
    ]

    estados: dict[str, list[str]] = {}
    for var in variables_orden:
        lista_estados = cpd.state_names.get(var, [])
        estados[var] = [str(_convertir_a_nativo(estado)) for estado in lista_estados]

    cardinalidades = {
        var: int(card)
        for var, card in zip(variables_orden, _convertir_a_nativo(cpd.cardinality))
    }

    valores_nd = _convertir_a_nativo(cpd.values)
    dimensiones = [int(dim) for dim in cpd.values.shape]
    valores_2d = _convertir_a_nativo(cpd.get_values())
    filas_estados = estados.get(variable_principal, [])

    columnas_tabla: list[ColumnaCpdAdmin] = []
    if not variables_evidencia:
        probs_col = [round(float(fila[0]), 6) for fila in valores_2d]
        columnas_tabla.append(
            ColumnaCpdAdmin(
                etiqueta="Distribución marginal",
                condicion={},
                probabilidades=probs_col,
            )
        )
    else:
        listas_estados_padres = [estados[p] for p in variables_evidencia]
        for idx_col, combinacion in enumerate(itertools.product(*listas_estados_padres)):
            condicion = {
                var_padre: valor_padre
                for var_padre, valor_padre in zip(variables_evidencia, combinacion)
            }
            etiqueta = " · ".join(
                f"{var_padre}={valor_padre}"
                for var_padre, valor_padre in condicion.items()
            )
            probs_col = [round(float(fila[idx_col]), 6) for fila in valores_2d]
            columnas_tabla.append(
                ColumnaCpdAdmin(
                    etiqueta=etiqueta,
                    condicion=condicion,
                    probabilidades=probs_col,
                )
            )

    return TablaCpdAdmin(
        enfermedad=enfermedad,
        variable=variable_principal,
        nombre_legible=nombre_legible,
        categoria=categoria,
        etiqueta_categoria=etiqueta_cat,
        es_objetivo=categoria == "objetivo",
        variables_evidencia=variables_evidencia,
        variables_evidencia_legibles=variables_evidencia_legibles,
        orden_ejes=variables_orden,
        dimensiones=dimensiones,
        cardinalidades=cardinalidades,
        estados=estados,
        valores=valores_nd if isinstance(valores_nd, list) else [valores_nd],
        filas_estados=filas_estados,
        columnas_tabla=columnas_tabla,
    )


@router.get(
    "",
    response_model=list[ResumenModeloAdmin],
    summary="Listar los modelos bayesianos reales del sistema",
)
@router.get(
    "/",
    response_model=list[ResumenModeloAdmin],
    include_in_schema=False,
)
def listar_modelos_admin(
    admin: Usuario = Depends(exigir_admin),
) -> list[ResumenModeloAdmin]:
    resumenes: list[ResumenModeloAdmin] = []

    for clave, cfg_base in CONFIGURACIONES_MODELOS.items():
        try:
            modelo = cargar_modelo(clave)
            configuracion = cargar_archivo_json(obtener_ruta_configuracion(clave))
            metricas = cargar_archivo_json(obtener_ruta_metricas(clave))
            comparacion = cargar_archivo_json(obtener_ruta_comparacion_umbrales(clave))
        except FileNotFoundError as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"No se encontró el archivo requerido para el modelo '{clave}'.",
            ) from error
        except ValueError as error:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error al validar el modelo '{clave}'.",
            ) from error

        umbral = round(obtener_umbral_experimental(clave), 4)
        advertencias, _ = _construir_advertencias(
            enfermedad=clave,
            umbral=umbral,
            metricas=metricas,
            comparacion=comparacion,
            configuracion=configuracion,
        )

        resumenes.append(
            ResumenModeloAdmin(
                clave=clave,
                nombre=NOMBRES_ENFERMEDADES.get(clave, clave),
                nombre_modelo=str(configuracion.get("nombre", cfg_base["nombre"])),
                version=str(configuracion.get("version", "1.0.0")),
                estado=str(configuracion.get("estado", "CANDIDATO")),
                objetivo=str(configuracion.get("objetivo", cfg_base["objetivo"])),
                nodos=len(list(modelo.nodes())),
                aristas=len(list(modelo.edges())),
                casos_prueba=_convertir_a_nativo(metricas.get("casos_prueba")),
                umbral=umbral,
                roc_auc=_convertir_a_nativo(metricas.get("roc_auc")),
                validado=bool(modelo.check_model()),
                advertencias=advertencias,
            )
        )

    return resumenes


@router.get(
    "/validacion",
    response_model=RespuestaValidacionModelosAdmin,
    summary="Validar integridad y hash SHA-256 de los modelos PKL y JSON",
)
def validar_modelos_admin(
    admin: Usuario = Depends(exigir_admin),
) -> RespuestaValidacionModelosAdmin:
    items: list[ItemValidacionModeloAdmin] = []

    for clave in CONFIGURACIONES_MODELOS.keys():
        ruta_pkl = obtener_ruta_archivo_modelo(clave)
        ruta_cfg = obtener_ruta_configuracion(clave)
        ruta_met = obtener_ruta_metricas(clave)
        ruta_umb = obtener_ruta_comparacion_umbrales(clave)

        archivos_presentes = all(
            ruta.exists() for ruta in (ruta_pkl, ruta_cfg, ruta_met, ruta_umb)
        )

        json_legibles = False
        pkl_cargado = False
        check_ok = False
        cpds_coinciden = False
        cantidad_nodos = 0
        cantidad_cpds = 0
        sha256: str | None = None
        detalle_error: str | None = None

        try:
            if archivos_presentes:
                cfg = cargar_archivo_json(ruta_cfg)
                met = cargar_archivo_json(ruta_met)
                umb = cargar_archivo_json(ruta_umb)
                json_legibles = bool(cfg and met and umb)

                modelo = cargar_modelo(clave)
                pkl_cargado = True
                check_ok = bool(modelo.check_model())

                nodos_set = {str(n) for n in modelo.nodes()}
                cpds_list = list(modelo.get_cpds())
                cpds_set = {str(c.variable) for c in cpds_list}
                cantidad_nodos = len(nodos_set)
                cantidad_cpds = len(cpds_list)
                cpds_coinciden = nodos_set == cpds_set

                sha256 = _calcular_metadata_archivo_pkl(clave).sha256
            else:
                detalle_error = f"Faltan archivos requeridos para el modelo '{clave}'."
        except Exception:
            detalle_error = f"No fue posible validar los recursos del modelo '{clave}'."

        items.append(
            ItemValidacionModeloAdmin(
                clave=clave,
                nombre=NOMBRES_ENFERMEDADES.get(clave, clave),
                archivos_presentes=archivos_presentes,
                json_legibles=json_legibles,
                pkl_cargado=pkl_cargado,
                check_model=check_ok,
                cpds_coinciden_con_nodos=cpds_coinciden,
                cantidad_nodos=cantidad_nodos,
                cantidad_cpds=cantidad_cpds,
                sha256=sha256,
                ruta_relativa=_ruta_relativa_pkl(clave),
                detalle_error=detalle_error,
            )
        )

    todos_validos = all(
        item.archivos_presentes
        and item.json_legibles
        and item.pkl_cargado
        and item.check_model
        and item.cpds_coinciden_con_nodos
        for item in items
    )

    return RespuestaValidacionModelosAdmin(
        todos_validos=todos_validos,
        modelos=items,
    )


@router.get(
    "/catalogo",
    response_model=list[ResumenCatalogoModeloAdmin],
    summary="Listar catálogo completo de modelos por categoría para administrador",
)
def listar_catalogo_modelos_admin(
    tipo: str | None = None,
    admin: Usuario = Depends(exigir_admin),
) -> list[ResumenCatalogoModeloAdmin]:
    try:
        items = listar_catalogo_admin_srv(tipo=tipo)
        return [ResumenCatalogoModeloAdmin(**item) for item in items]
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Faltan artefactos de uno o más modelos del catálogo.",
        ) from error


@router.get(
    "/catalogo/{tipo}/{modelo}",
    response_model=DetalleCatalogoModeloAdmin,
    summary="Obtener detalle administrativo por categoría y modelo (sin exponer rutas ni hashes de pacientes)",
)
def obtener_detalle_catalogo_admin(
    tipo: str,
    modelo: str,
    admin: Usuario = Depends(exigir_admin),
) -> DetalleCatalogoModeloAdmin:
    try:
        tipo_norm, clave = validar_tipo_y_modelo_catalogo(tipo, modelo)
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
    except KeyError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error

    if tipo_norm == "clinico":
        det_c = obtener_estructura_modelo_admin(clave, admin)
        return DetalleCatalogoModeloAdmin(
            tipo_categoria="clinico",
            clave=det_c.clave,
            nombre_legible=det_c.nombre_legible,
            nombre_modelo=det_c.nombre_modelo,
            version=det_c.version,
            estado=det_c.estado,
            origen_datos="COHORTE_CLINICA_V1",
            uso_clinico=True,
            ranking_clinico=True,
            tipo_modelo=det_c.tipo_modelo,
            estructura=det_c.estructura,
            estimador=det_c.estimador,
            semilla_utilizada=det_c.semilla_utilizada,
            fecha_entrenamiento=det_c.fecha_entrenamiento,
            objetivo=det_c.objetivo,
            objetivo_legible=det_c.objetivo_legible,
            tiene_pkl=True,
            permite_cpd=True,
            permite_simulacion=True,
            validado=det_c.validado,
            numero_nodos=det_c.numero_nodos,
            numero_aristas=det_c.numero_aristas,
            numero_cpds=det_c.numero_cpds,
            archivo_pkl=det_c.archivo_pkl.model_dump(),
            nodos=det_c.nodos,
            aristas=det_c.aristas,
            variables_evidencia=det_c.variables_evidencia,
            advertencias=det_c.advertencias,
            limitaciones=det_c.limitaciones,
            detalle_clinico=det_c,
            nota_probabilistica=det_c.nota_probabilistica,
        )

    try:
        det = obtener_detalle_no_clinico_catalogo(tipo_norm, clave)
        return DetalleCatalogoModeloAdmin(**det, nota_probabilistica=NOTA_PROBABILISTICA)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Artefactos no disponibles para '{clave}'.",
        ) from error


@router.get(
    "/catalogo/{tipo}/{modelo}/cpds/{nodo}",
    response_model=TablaCpdAdmin,
    summary="Obtener tabla CPD real de un modelo del catálogo (no disponible para modelo conceptual)",
)
def obtener_cpd_catalogo_admin(
    tipo: str,
    modelo: str,
    nodo: str,
    admin: Usuario = Depends(exigir_admin),
) -> TablaCpdAdmin:
    try:
        tipo_norm, clave = validar_tipo_y_modelo_catalogo(tipo, modelo)
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
    except KeyError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error

    try:
        bn = obtener_modelo_bn_catalogo(tipo_norm, clave)
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Archivo PKL no disponible para '{clave}'.",
        ) from error

    nodos_validos = {str(n) for n in bn.nodes()}
    if nodo not in nodos_validos:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"El nodo '{nodo}' no existe en el modelo '{clave}'.",
        )
    return _serializar_cpd(enfermedad=clave, modelo=bn, nodo=nodo)


@router.post(
    "/catalogo/{tipo}/{modelo}/simular",
    response_model=RespuestaSimulacionCatalogoAdmin,
    summary="Simulación administrativa de solo lectura en catálogo (bloqueada para bloqueados y conceptual)",
)
def simular_catalogo_admin(
    tipo: str,
    modelo: str,
    solicitud: SolicitudSimulacionAdmin,
    admin: Usuario = Depends(exigir_admin),
) -> RespuestaSimulacionCatalogoAdmin:
    try:
        tipo_norm, clave = validar_tipo_y_modelo_catalogo(tipo, modelo)
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
    except KeyError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error

    inicio = time.perf_counter()
    if tipo_norm == "clinico":
        sim_c = simular_inferencia_admin(clave, solicitud, admin)
        descartadas_clinicas = {
            str(item.get("variable") or f"var_{idx}"): {
                "valor": str(item.get("valor", "")),
                "motivo": str(item.get("motivo", "Descartada por validación del modelo.")),
            }
            if isinstance(item, dict)
            else {"valor": str(item), "motivo": "Descartada por validación del modelo."}
            for idx, item in enumerate(sim_c.evidencias_descartadas)
        }
        return RespuestaSimulacionCatalogoAdmin(
            tipo_categoria="clinico",
            modelo_id=sim_c.enfermedad,
            nombre_legible=sim_c.nombre_legible,
            nombre_modelo=sim_c.nombre_modelo,
            objetivo=sim_c.objetivo,
            probabilidad_presencia=sim_c.probabilidad_presencia,
            probabilidad_ausencia=sim_c.probabilidad_ausencia,
            probabilidad_porcentaje=sim_c.probabilidad_porcentaje,
            evidencias_utilizadas=sim_c.evidencias_utilizadas,
            evidencias_descartadas=descartadas_clinicas,
            avisos_simulacion=sim_c.avisos_simulacion,
            duracion_ms=sim_c.duracion_ms,
        )

    try:
        res_sim = simular_catalogo_admin_epi_o_exp(tipo_norm, clave, solicitud.evidencias)
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Artefactos no disponibles para '{clave}'.",
        ) from error

    duracion_ms = round((time.perf_counter() - inicio) * 1000, 3)
    return RespuestaSimulacionCatalogoAdmin(**res_sim, duracion_ms=duracion_ms)


@router.get(
    "/{enfermedad}",
    response_model=DetalleEstructuraModeloAdmin,
    summary="Obtener estructura completa, métricas y hash de un modelo bayesiano",
)
def obtener_estructura_modelo_admin(
    enfermedad: str,
    admin: Usuario = Depends(exigir_admin),
) -> DetalleEstructuraModeloAdmin:
    clave = _validar_enfermedad(enfermedad)
    cfg_base = CONFIGURACIONES_MODELOS[clave]

    try:
        modelo = cargar_modelo(clave)
        configuracion = cargar_archivo_json(obtener_ruta_configuracion(clave))
        metricas_json = cargar_archivo_json(obtener_ruta_metricas(clave))
        comparacion_json = cargar_archivo_json(obtener_ruta_comparacion_umbrales(clave))
        archivo_pkl = _calcular_metadata_archivo_pkl(clave)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"No se encontró el archivo del modelo '{clave}'.",
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"El modelo '{clave}' no superó la validación estructural.",
        ) from error

    objetivo = str(configuracion.get("objetivo", cfg_base["objetivo"]))
    objetivo_legible = _metadatos_presentacion(objetivo)[0]
    nodos_modelo = [str(n) for n in modelo.nodes()]
    aristas_modelo = [(str(u), str(v)) for u, v in modelo.edges()]

    nodos_detalle: list[NodoModeloAdmin] = []
    variables_evidencia: list[str] = []

    for nodo in nodos_modelo:
        nombre_legible, categoria, etiqueta_cat = _metadatos_presentacion(nodo)
        es_objetivo = nodo == objetivo
        if not es_objetivo:
            variables_evidencia.append(nodo)

        cpd = modelo.get_cpds(nodo)
        estados_raw = cpd.state_names.get(nodo, []) if cpd is not None else []
        estados = [str(_convertir_a_nativo(e)) for e in estados_raw]
        dimensiones_cpd = len(cpd.values.shape) if cpd is not None else 0

        padres = [str(p) for p in modelo.get_parents(nodo)]
        hijos = [str(h) for h in modelo.get_children(nodo)]

        nodos_detalle.append(
            NodoModeloAdmin(
                id=nodo,
                nombre_tecnico=nodo,
                nombre_legible=nombre_legible,
                categoria="objetivo" if es_objetivo else categoria,
                etiqueta_categoria="Objetivo" if es_objetivo else etiqueta_cat,
                es_objetivo=es_objetivo,
                estados=estados,
                cardinalidad=len(estados),
                padres=padres,
                hijos=hijos,
                dimensiones_cpd=dimensiones_cpd,
            )
        )

    aristas_detalle = [
        AristaModeloAdmin(
            id=f"{origen}->{destino}",
            origen=origen,
            destino=destino,
            origen_legible=_metadatos_presentacion(origen)[0],
            destino_legible=_metadatos_presentacion(destino)[0],
        )
        for origen, destino in aristas_modelo
    ]

    metricas_admin = _construir_metricas(
        enfermedad=clave,
        configuracion=configuracion,
        metricas=metricas_json,
        comparacion=comparacion_json,
    )
    advertencias, limitaciones = _construir_advertencias(
        enfermedad=clave,
        umbral=metricas_admin.umbral_experimental,
        metricas=metricas_json,
        comparacion=comparacion_json,
        configuracion=configuracion,
    )

    return DetalleEstructuraModeloAdmin(
        clave=clave,
        nombre_legible=NOMBRES_ENFERMEDADES.get(clave, clave),
        nombre_modelo=str(configuracion.get("nombre", cfg_base["nombre"])),
        enfermedad=str(configuracion.get("enfermedad", clave)),
        version=str(configuracion.get("version", "1.0.0")),
        estado=str(configuracion.get("estado", "CANDIDATO")),
        tipo_modelo=str(configuracion.get("tipo_modelo", "DiscreteBayesianNetwork")),
        estructura=str(configuracion.get("estructura", "Naive Bayes")),
        estimador=configuracion.get("estimador"),
        prior=configuracion.get("prior"),
        equivalent_sample_size=_convertir_a_nativo(configuracion.get("equivalent_sample_size")),
        semilla_utilizada=_convertir_a_nativo(configuracion.get("semilla_utilizada")),
        proporcion_prueba=_convertir_a_nativo(configuracion.get("proporcion_prueba")),
        fecha_entrenamiento=configuracion.get("fecha_entrenamiento"),
        objetivo=objetivo,
        objetivo_legible=objetivo_legible,
        numero_nodos=len(nodos_modelo),
        numero_aristas=len(aristas_modelo),
        numero_cpds=len(modelo.get_cpds()),
        validado=bool(modelo.check_model()),
        archivo_pkl=archivo_pkl,
        metricas=metricas_admin,
        nodos=nodos_detalle,
        aristas=aristas_detalle,
        variables_evidencia=variables_evidencia,
        advertencias=advertencias,
        limitaciones=limitaciones,
        nota_probabilistica=NOTA_PROBABILISTICA,
    )


@router.get(
    "/{enfermedad}/cpds/{nodo}",
    response_model=TablaCpdAdmin,
    summary="Obtener tabla CPD real de un nodo del modelo",
)
def obtener_cpd_nodo_admin(
    enfermedad: str,
    nodo: str,
    admin: Usuario = Depends(exigir_admin),
) -> TablaCpdAdmin:
    clave = _validar_enfermedad(enfermedad)

    try:
        modelo = cargar_modelo(clave)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"No se encontró el archivo del modelo '{clave}'.",
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error al cargar el modelo '{clave}'.",
        ) from error

    nodos_validos = {str(n) for n in modelo.nodes()}
    if nodo not in nodos_validos:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"El nodo '{nodo}' no existe en el modelo '{clave}'.",
        )

    return _serializar_cpd(enfermedad=clave, modelo=modelo, nodo=nodo)


@router.post(
    "/{enfermedad}/simular",
    response_model=RespuestaSimulacionAdmin,
    summary="Ejecutar simulación administrativa de solo lectura sobre un modelo bayesiano",
)
def simular_inferencia_admin(
    enfermedad: str,
    solicitud: SolicitudSimulacionAdmin,
    admin: Usuario = Depends(exigir_admin),
) -> RespuestaSimulacionAdmin:
    clave = _validar_enfermedad(enfermedad)

    inicio = time.perf_counter()
    try:
        resultado = inferir_enfermedad(
            enfermedad=clave,
            evidencias=solicitud.evidencias,
        )
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"No se encontró el archivo del modelo '{clave}'.",
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error
    except Exception as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="No fue posible completar la simulación administrativa.",
        ) from error

    duracion_ms = round((time.perf_counter() - inicio) * 1000, 3)

    advertencias: list[str] = list(resultado.get("advertencias_tecnicas", []))
    if "advertencia_calibracion" in resultado:
        adv_cal = str(resultado["advertencia_calibracion"])
        if adv_cal not in advertencias:
            advertencias.append(adv_cal)

    probabilidades = resultado["probabilidades"]

    return RespuestaSimulacionAdmin(
        enfermedad=clave,
        nombre_legible=NOMBRES_ENFERMEDADES.get(clave, clave),
        nombre_modelo=str(resultado["nombre_modelo"]),
        objetivo=str(resultado["objetivo"]),
        probabilidad_presencia=float(probabilidades["presencia"]),
        probabilidad_ausencia=float(probabilidades["ausencia"]),
        probabilidad_porcentaje=float(resultado["probabilidad_porcentaje"]),
        umbral_experimental=float(resultado["umbral_experimental"]),
        senal_probabilistica_positiva=bool(resultado["senal_probabilistica_positiva"]),
        evidencias_utilizadas=_convertir_a_nativo(resultado["evidencias_utilizadas"]),
        evidencias_descartadas=_convertir_a_nativo(resultado["evidencias_descartadas"]),
        advertencias=advertencias,
        version=str(resultado["version"]),
        duracion_ms=duracion_ms,
        avisos_simulacion=[
            "Simulación administrativa",
            "No crea una consulta clínica",
            "No se guarda en el historial",
            "Resultado experimental",
        ],
    )


RUTA_REPORTES_FASE1 = Path(__file__).resolve().parents[2] / "reports"

router_auditoria_fase1 = APIRouter(
    prefix="/api/admin/modelos",
    tags=["Administración - Auditoría de Modelos (Fase 1)"],
)


def _leer_reporte_json_fase1(nombre_archivo: str) -> dict[str, Any]:
    ruta = RUTA_REPORTES_FASE1 / nombre_archivo
    if not ruta.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "La auditoría de modelos de Fase 1 aún no ha sido ejecutada "
                "o el informe solicitado no se encuentra disponible."
            ),
        )
    try:
        with open(ruta, "r", encoding="utf-8") as archivo:
            contenido = json.load(archivo)
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="El informe de auditoría de Fase 1 no pudo ser leído correctamente.",
        ) from error

    if not isinstance(contenido, dict):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="El formato del informe de auditoría de Fase 1 es inválido.",
        )
    return contenido


@router_auditoria_fase1.get(
    "/auditoria",
    response_model=ResumenAuditoriaDatasetAdmin,
    summary="Obtener el resumen de auditoría del dataset (Fase 1)",
)
def obtener_auditoria_fase1_admin(
    admin: Usuario = Depends(exigir_admin),
) -> ResumenAuditoriaDatasetAdmin:
    datos = _leer_reporte_json_fase1("auditoria_dataset_modelos.json")
    return ResumenAuditoriaDatasetAdmin(
        fase=datos["fase"],
        fecha_generacion_utc=datos["fecha_generacion_utc"],
        semilla=datos["semilla"],
        parametros=datos["parametros"],
        dataset={
            "nombre_archivo": datos["dataset"].get("nombre_archivo"),
            "ruta_dataset": datos["dataset"].get("ruta_dataset"),
            "sha256": datos["dataset"].get("sha256"),
            "tamano_bytes": datos["dataset"].get("tamano_bytes"),
            "codificacion": datos["dataset"].get("codificacion"),
            "separador": datos["dataset"].get("separador"),
        },
        estructura_dataset=datos["estructura_dataset"],
        diagnosticos_y_codigos=datos["diagnosticos_y_codigos"],
        inconsistencias_detectadas=datos.get("inconsistencias_detectadas", []),
        resumen_capacidad=datos["resumen_capacidad"],
    )


@router_auditoria_fase1.get(
    "/candidatos",
    response_model=ListadoCandidatosFase1Admin,
    summary="Listar el ranking reproducible de modelos candidatos evaluados (Fase 1)",
)
def listar_candidatos_fase1_admin(
    admin: Usuario = Depends(exigir_admin),
) -> ListadoCandidatosFase1Admin:
    datos = _leer_reporte_json_fase1("ranking_modelos_candidatos.json")
    ranking = [CandidatoModeloFase1Admin(**item) for item in datos["ranking"]]
    return ListadoCandidatosFase1Admin(
        fecha_generacion_utc=datos["fecha_generacion_utc"],
        semilla=datos["semilla"],
        min_positive_patients=datos["min_positive_patients"],
        top_n=datos["top_n"],
        formula_viabilidad=datos["formula_viabilidad"],
        cantidad_seleccionados_nuevos=datos["cantidad_seleccionados_nuevos"],
        ids_seleccionados_nuevos=datos["ids_seleccionados_nuevos"],
        reemplazos=datos.get("reemplazos", []),
        ranking=ranking,
    )


@router_auditoria_fase1.get(
    "/candidatos/{modelo_id}",
    response_model=DetalleCandidatoFase1Admin,
    summary="Obtener el detalle auditado y control de fugas de un modelo candidato (Fase 1)",
)
def obtener_detalle_candidato_fase1_admin(
    modelo_id: str,
    admin: Usuario = Depends(exigir_admin),
) -> DetalleCandidatoFase1Admin:
    clave = modelo_id.strip().lower()
    datos = _leer_reporte_json_fase1("ranking_modelos_candidatos.json")
    for item in datos["ranking"]:
        if str(item.get("id_modelo", "")).lower() == clave:
            return DetalleCandidatoFase1Admin(**item)

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"No existe registro de auditoría para el modelo candidato '{modelo_id}'.",
    )


RUTA_REPORTES_FASE2 = Path(__file__).resolve().parents[2] / "reports" / "fase2"


def _leer_reporte_json_fase2(nombre_archivo: str) -> dict[str, Any]:
    ruta = RUTA_REPORTES_FASE2 / nombre_archivo
    if not ruta.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "La integración y auditoría diagnóstica de Fase 2 aún no ha sido ejecutada "
                "o el informe solicitado no se encuentra disponible."
            ),
        )
    try:
        with open(ruta, "r", encoding="utf-8") as archivo:
            contenido = json.load(archivo)
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="El informe de Fase 2 no pudo ser leído correctamente.",
        ) from error

    if not isinstance(contenido, dict):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="El formato del informe de Fase 2 es inválido.",
        )
    return ValidadorPrivacidadClinica.validar_sin_identificadores_en_endpoint(contenido)


@router_auditoria_fase1.get(
    "/fase2/estado",
    response_model=EstadoFase2Admin,
    summary="Consultar el estado de integración de fuentes clínicas (Fase 2)",
)
def obtener_estado_fase2_admin(
    admin: Usuario = Depends(exigir_admin),
) -> EstadoFase2Admin:
    datos = _leer_reporte_json_fase2("integracion_fuentes.json")
    dataset_v2 = datos.get("dataset_v2")
    return EstadoFase2Admin(
        estado_general=datos["estado_general"],
        fecha_generacion_utc=datos["fecha_generacion_utc"],
        modalidad_detectada=datos.get("modalidad_detectada", "DESCONOCIDA"),
        dataset_v2_construido=bool(dataset_v2),
        dataset_base=datos.get("dataset_base", {}),
        dataset_v2=dataset_v2,
        fuentes_encontradas=datos.get("fuentes_encontradas", []),
        fuentes_faltantes=datos.get("fuentes_faltantes", []),
        nota=datos.get("nota"),
    )


@router_auditoria_fase1.get(
    "/fase2/cobertura",
    response_model=CoberturaDiagnosticaFase2Admin,
    summary="Consultar cobertura diagnóstica CIE-10 y resultado de integración (Fase 2)",
)
def obtener_cobertura_fase2_admin(
    admin: Usuario = Depends(exigir_admin),
) -> CoberturaDiagnosticaFase2Admin:
    datos = _leer_reporte_json_fase2("cobertura_diagnostica.json")
    resumen_join = datos.get("resumen_join")
    cobertura_vis = (
        float(resumen_join.get("porcentaje_cobertura_visitas", 0.0))
        if isinstance(resumen_join, dict)
        else float(datos.get("cobertura_visitas_pct", 0.0))
    )
    cobertura_pac = (
        float(resumen_join.get("porcentaje_cobertura_pacientes", 0.0))
        if isinstance(resumen_join, dict)
        else float(datos.get("cobertura_pacientes_pct", 0.0))
    )
    return CoberturaDiagnosticaFase2Admin(
        estado_general=datos["estado_general"],
        fecha_generacion_utc=datos["fecha_generacion_utc"],
        resumen_join=resumen_join,
        cobertura_visitas_pct=cobertura_vis,
        cobertura_pacientes_pct=cobertura_pac,
        fuentes_faltantes=datos.get("fuentes_faltantes", []),
        por_modelo=datos.get("por_modelo", {}),
    )


@router_auditoria_fase1.get(
    "/fase2/ranking",
    response_model=ListadoRankingFase2Admin,
    summary="Listar el ranking de modelos evaluados con etiquetas CIE-10 (Fase 2)",
)
def obtener_ranking_fase2_admin(
    admin: Usuario = Depends(exigir_admin),
) -> ListadoRankingFase2Admin:
    datos = _leer_reporte_json_fase2("ranking_modelos_fase2.json")
    ranking = [CandidatoRankingFase2Admin(**item) for item in datos.get("ranking", [])]
    return ListadoRankingFase2Admin(
        estado_general=datos["estado_general"],
        fecha_generacion_utc=datos["fecha_generacion_utc"],
        cantidad_seleccionados=int(datos.get("cantidad_seleccionados", 0)),
        ids_seleccionados=datos.get("ids_seleccionados", []),
        carpetas_creadas=datos.get("carpetas_creadas", []),
        ranking=ranking,
    )


@router_auditoria_fase1.get(
    "/fase2/candidatos/{modelo_id}",
    response_model=DetalleCandidatoFase2Admin,
    summary="Consultar detalle de un modelo candidato en Fase 2",
)
def obtener_detalle_candidato_fase2_admin(
    modelo_id: str,
    admin: Usuario = Depends(exigir_admin),
) -> DetalleCandidatoFase2Admin:
    clave = modelo_id.strip().lower()
    datos = _leer_reporte_json_fase2("ranking_modelos_fase2.json")
    estado_gen = datos["estado_general"]
    for item in datos.get("ranking", []):
        if str(item.get("modelo_id", "")).lower() == clave:
            return DetalleCandidatoFase2Admin(estado_general=estado_gen, **item)

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"No existe registro de Fase 2 para el modelo '{modelo_id}'.",
    )
