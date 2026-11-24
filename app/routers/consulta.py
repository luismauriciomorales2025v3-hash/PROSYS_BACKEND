from datetime import date, datetime, timezone
from typing import Any
import logging

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlalchemy import func, or_
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.dependencies import (
    exigir_admin_o_especialista,
    exigir_especialista,
)
from app.database import get_db
from app.models.consulta import Consulta
from app.models.detalle_consulta import DetalleConsulta
from app.models.diccionario_clinico import DiccionarioClinico
from app.models.especialista import Especialista
from app.models.paciente import Paciente
from app.models.paciente_antecedente import PacienteAntecedente
from app.models.signos_vitales import SignosVitales
from app.models.usuario import Usuario
from app.schemas.consulta import (
    ConsultaCompletaRequest,
    ConsultaCompletaResponse,
    ConsultaHistorialDetalleResponse,
    ConsultaHistorialItemResponse,
    ConsultaHistorialListaResponse,
    EspecialistaResumenHistorial,
    PacienteResumenHistorial,
)
from app.services.preparacion_entrenamiento import CONFIGURACIONES_MODELOS
from app.services.clustering_kmeans import (
    actualizar_clustering_tras_consulta, previsualizar_cluster_desde_consulta,
)


logger = logging.getLogger(__name__)


_CLAVES_MODELOS_CLINICOS = set(CONFIGURACIONES_MODELOS.keys())
_CAMPOS_EXPERIMENTALES_CONSULTA = (
    "modelo_id",
    "nombre",
    "probabilidad",
    "probabilidad_porcentaje",
    "estado",
    "evidencias_utilizadas",
    "evidencias_faltantes",
    "evidencias_descartadas",
    "completitud_evidencias",
    "completitud_porcentaje",
    "nivel_completitud",
    "resultado_interpretable",
    "advertencias",
    "explicacion_breve",
)


router = APIRouter(
    prefix="/consultas",
    tags=["Consultas e Historial Clínico"],
)


def _normalizar_clave_concepto(
    categoria: str,
    nombre: str,
) -> tuple[str, str, str, str]:
    categoria_limpia = categoria.strip().upper()[:40]
    nombre_limpio = nombre.strip()[:300]
    return (
        categoria_limpia.lower(),
        nombre_limpio.lower(),
        categoria_limpia,
        nombre_limpio,
    )


def _precargar_conceptos_diccionario(
    db: Session,
    pares: list[tuple[str, str]],
) -> dict[tuple[str, str], DiccionarioClinico]:
    if not pares:
        return {}

    claves_solicitadas: dict[tuple[str, str], tuple[str, str]] = {}
    categorias_lower: set[str] = set()
    nombres_lower: set[str] = set()

    for categoria, nombre in pares:
        cat_low, nom_low, cat_limpia, nom_limpio = _normalizar_clave_concepto(categoria, nombre)
        claves_solicitadas[(cat_low, nom_low)] = (cat_limpia, nom_limpio)
        categorias_lower.add(cat_low)
        nombres_lower.add(nom_low)

    existentes = (
        db.query(DiccionarioClinico)
        .filter(
            func.lower(func.trim(DiccionarioClinico.categoria)).in_(categorias_lower),
            func.lower(func.trim(DiccionarioClinico.nombre)).in_(nombres_lower),
        )
        .all()
    )

    cache: dict[tuple[str, str], DiccionarioClinico] = {}
    for item in existentes:
        cat_k = (item.categoria or "").strip().lower()
        nom_k = (item.nombre or "").strip().lower()
        if (cat_k, nom_k) in claves_solicitadas and (cat_k, nom_k) not in cache:
            cache[(cat_k, nom_k)] = item

    return cache


def _buscar_o_crear_concepto(
    db: Session,
    categoria: str,
    nombre: str,
    cache_conceptos: dict[tuple[str, str], DiccionarioClinico] | None = None,
) -> DiccionarioClinico:
    cat_low, nom_low, categoria_limpia, nombre_limpio = _normalizar_clave_concepto(
        categoria, nombre
    )
    clave = (cat_low, nom_low)

    if cache_conceptos is not None and clave in cache_conceptos:
        return cache_conceptos[clave]

    concepto = (
        db.query(DiccionarioClinico)
        .filter(
            func.lower(func.trim(DiccionarioClinico.categoria)) == cat_low,
            func.lower(func.trim(DiccionarioClinico.nombre)) == nom_low,
        )
        .first()
    )
    if concepto is not None:
        if cache_conceptos is not None:
            cache_conceptos[clave] = concepto
        return concepto

    concepto = DiccionarioClinico(
        categoria=categoria_limpia,
        nombre=nombre_limpio,
    )
    db.add(concepto)
    db.flush()
    if cache_conceptos is not None:
        cache_conceptos[clave] = concepto
    return concepto


def _limpiar_resultado_clinico(raw: dict[str, Any] | None) -> dict[str, Any]:
    fuente = dict(raw or {})
    if isinstance(fuente.get("resultados_clinicos"), dict) and fuente["resultados_clinicos"]:
        fuente = dict(fuente["resultados_clinicos"])
    else:
        fuente.pop("resultados_clinicos", None)
        fuente.pop("resultados_experimentales", None)

    ranking_bruto = fuente.get("ranking_probabilistico") or []
    if isinstance(ranking_bruto, list):
        fuente["ranking_probabilistico"] = [
            item
            for item in ranking_bruto
            if isinstance(item, dict) and item.get("enfermedad") in _CLAVES_MODELOS_CLINICOS
        ]

    resultados_brutos = fuente.get("resultados")
    if isinstance(resultados_brutos, dict):
        fuente["resultados"] = {
            k: v for k, v in resultados_brutos.items() if k in _CLAVES_MODELOS_CLINICOS
        }
        fuente["cantidad_modelos_evaluados"] = len(fuente["resultados"])
    return fuente


def _sanitizar_resultados_experimentales(items: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    sanitizados: list[dict[str, Any]] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        limpio = {k: item[k] for k in _CAMPOS_EXPERIMENTALES_CONSULTA if k in item}
        if not limpio.get("modelo_id"):
            continue
        limpio.setdefault("estado", "EXPERIMENTAL_EN_MEJORA")
        limpio["es_diagnostico_confirmado"] = False
        sanitizados.append(limpio)
    return sanitizados


def _extraer_resumen_ranking(resultado_probabilistico: dict[str, Any]) -> tuple[str | None, float | None, str | None]:
    limpio = _limpiar_resultado_clinico(resultado_probabilistico)
    ranking = limpio.get("ranking_probabilistico") or []
    version_modelos = limpio.get("version")
    if isinstance(ranking, list) and len(ranking) > 0 and isinstance(ranking[0], dict):
        condicion = ranking[0].get("enfermedad")
        prob_bruta = ranking[0].get("probabilidad_porcentaje")
        prob = float(prob_bruta) if prob_bruta is not None else None
        return condicion, prob, version_modelos
    return None, None, version_modelos


def _paciente_esta_activo(paciente: Paciente) -> bool:
    """
    Valida que el paciente esté activo.
    En el esquema actual de public.paciente no existen columnas activo/estado,
    por lo que todo paciente registrado se considera activo salvo que un campo
    explícito indique lo contrario.
    """
    activo = getattr(paciente, "activo", True)
    if activo is False:
        return False
    estado = getattr(paciente, "estado", None)
    if isinstance(estado, str) and estado.strip().lower() in {
        "inactivo",
        "eliminado",
        "baja",
    }:
        return False
    return True


def _ejecutar_clustering_en_background(
    id_paciente: int,
    bind_engine: Any = None,
) -> None:
    """
    Ejecuta la actualización de clustering K-Medoids en segundo plano con una
    sesión independiente ligada al mismo motor que persistió la consulta.
    """
    from app.database import SessionLocal as DefaultSessionLocal

    fabrica_sesion = (
        sessionmaker(autocommit=False, autoflush=False, bind=bind_engine)
        if bind_engine is not None
        else DefaultSessionLocal
    )
    db_bg = fabrica_sesion()
    try:
        actualizar_clustering_tras_consulta(db_bg, id_paciente)
    except Exception as error:
        db_bg.rollback()
        logger.warning(
            "No se pudo actualizar el clustering tras guardar una consulta: %s",
            type(error).__name__,
        )
    finally:
        db_bg.close()


@router.post(
    "/completa",
    response_model=ConsultaCompletaResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Guardar consulta clínica completa, inferencia y conclusión profesional",
)
def crear_consulta_completa(
    payload: ConsultaCompletaRequest,
    usuario_actual: Usuario = Depends(exigir_especialista),
    db: Session = Depends(get_db),
    background_tasks: BackgroundTasks = None,  # type: ignore[assignment]
) -> ConsultaCompletaResponse:
    paciente = (
        db.query(Paciente)
        .filter(Paciente.id_paciente == payload.id_paciente)
        .first()
    )
    if paciente is None or not _paciente_esta_activo(paciente):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="El paciente no existe o no está activo.",
        )

    especialista = (
        db.query(Especialista)
        .filter(Especialista.id_usuario == usuario_actual.id_usuario)
        .first()
    )
    if especialista is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="La cuenta autenticada no tiene un perfil de especialista asociado.",
        )

    fecha_consulta = payload.fecha_evaluacion or datetime.now(timezone.utc)
    if fecha_consulta.tzinfo is None:
        fecha_consulta = fecha_consulta.replace(tzinfo=timezone.utc)

    resultados_clinicos_limpios = _limpiar_resultado_clinico(
        payload.resultados_clinicos or payload.resultado_probabilistico
    )
    resultados_exp_sanitizados = _sanitizar_resultados_experimentales(
        payload.resultados_experimentales
    )

    condicion_ranking, prob_principal, version_modelos = _extraer_resumen_ranking(
        resultados_clinicos_limpios
    )

    resultado_persistido = {
        **resultados_clinicos_limpios,
        "resultados_clinicos": resultados_clinicos_limpios,
        "resultados_experimentales": resultados_exp_sanitizados,
    }

    datos_clinicos_serializados = payload.datos_consulta.model_dump(mode="json")
    try:
        datos_clinicos_serializados["resultado_cluster_previo"] = (
            previsualizar_cluster_desde_consulta(
                db, paciente, payload.datos_consulta, fecha_consulta.date()
            )
        )
    except (ValueError, FileNotFoundError, RuntimeError):
        datos_clinicos_serializados["resultado_cluster_previo"] = None
    conclusion = payload.conclusion_profesional
    datos_clinicos_serializados["registro_uso_experimental"] = {
        "consulto_resultados_experimentales": bool(conclusion.consulto_resultados_experimentales),
        "utilizo_resultados_experimentales": bool(conclusion.utilizo_resultados_experimentales),
        "modelos_experimentales_consultados": [
            str(m).strip() for m in conclusion.modelos_experimentales_consultados if str(m).strip()
        ],
    }

    try:
        nueva_consulta = Consulta(
            fecha_hora=fecha_consulta,
            tipo_consulta="evaluacion_bayesiana",
            id_paciente=paciente.id_paciente,
            id_especialista=especialista.id_especialista,
            diagnostico_principal=conclusion.diagnostico_principal,
            diagnosticos_secundarios=list(conclusion.diagnosticos_secundarios),
            concordancia=conclusion.concordancia,
            prioridad=conclusion.prioridad,
            observaciones=conclusion.observaciones,
            recomendaciones=conclusion.recomendaciones,
            condicion_principal_ranking=condicion_ranking,
            probabilidad_principal=prob_principal,
            version_modelos=version_modelos,
            evidencias_modelo=dict(payload.evidencias_modelo),
            resultado_probabilistico=resultado_persistido,
            datos_clinicos=datos_clinicos_serializados,
        )
        db.add(nueva_consulta)
        db.flush()

        sv = payload.datos_consulta.signos_vitales
        db.add(
            SignosVitales(
                fecha_toma=fecha_consulta.date(),
                presion_sistolica=sv.presion_sistolica,
                presion_diastolica=sv.presion_diastolica,
                glucosa=sv.glucosa,
                temperatura=sv.temperatura,
                saturacion_o2=sv.saturacion_o2,
                frecuencia_cardiaca=sv.frecuencia_cardiaca,
                frec_respiratoria=sv.frecuencia_respiratoria,
                id_paciente=paciente.id_paciente,
                id_especialista=especialista.id_especialista,
                id_consulta=nueva_consulta.id_consulta,
            )
        )

        ant = payload.datos_consulta.antecedentes
        mapa_resp = {
            "Antecedente de neumonía": ant.respiratorios.neumonia,
            "Antecedente de insuficiencia respiratoria": ant.respiratorios.insuficiencia_respiratoria,
            "Antecedente de EPOC": ant.respiratorios.epoc,
            "Antecedente de asma": ant.respiratorios.asma,
        }

        pares_conceptos: list[tuple[str, str]] = []
        for sintoma in payload.datos_consulta.sintomas:
            pares_conceptos.append(("SINTOMA", sintoma.nombre))
        for enfermedad in payload.datos_consulta.enfermedades:
            if enfermedad.seleccionada:
                pares_conceptos.append(("ENFERMEDAD_CIE10", enfermedad.nombre))
        for nombre_ant, valor_ant in mapa_resp.items():
            if valor_ant in ("SI", "NO"):
                pares_conceptos.append(("ANTECEDENTE_RESPIRATORIO", nombre_ant))
        for alergia in ant.alergias:
            pares_conceptos.append(("ALERGIA", alergia.agente))
        for cronica in ant.cronicas:
            pares_conceptos.append(("ENFERMEDAD_CRONICA", cronica.nombre))
        for med in ant.medicacion:
            pares_conceptos.append(("MEDICACION", med.nombre))

        cache_conceptos = _precargar_conceptos_diccionario(db, pares_conceptos)

        for sintoma in payload.datos_consulta.sintomas:
            concepto = _buscar_o_crear_concepto(
                db, "SINTOMA", sintoma.nombre, cache_conceptos
            )
            db.add(
                DetalleConsulta(
                    id_consulta=nueva_consulta.id_consulta,
                    id_concepto=concepto.id_concepto,
                    presente=sintoma.presente,
                    intensidad=sintoma.intensidad,
                    duracion_dias=sintoma.duracion_dias,
                    tipo_concepto="SINTOMA",
                )
            )

        for enfermedad in payload.datos_consulta.enfermedades:
            if not enfermedad.seleccionada:
                continue
            concepto = _buscar_o_crear_concepto(
                db, "ENFERMEDAD_CIE10", enfermedad.nombre, cache_conceptos
            )
            db.add(
                DetalleConsulta(
                    id_consulta=nueva_consulta.id_consulta,
                    id_concepto=concepto.id_concepto,
                    presente=True,
                    codigo_cie10=enfermedad.codigo,
                    tipo_concepto="ENFERMEDAD",
                )
            )

        for nombre_ant, valor_ant in mapa_resp.items():
            if valor_ant in ("SI", "NO"):
                concepto = _buscar_o_crear_concepto(
                    db, "ANTECEDENTE_RESPIRATORIO", nombre_ant, cache_conceptos
                )
                db.add(
                    PacienteAntecedente(
                        id_paciente=paciente.id_paciente,
                        id_concepto=concepto.id_concepto,
                        id_consulta=nueva_consulta.id_consulta,
                        fecha_deteccion=fecha_consulta.date(),
                        estado=valor_ant,
                        observaciones=f"Registrado en consulta #{nueva_consulta.id_consulta}: {valor_ant}",
                    )
                )

        for alergia in ant.alergias:
            concepto = _buscar_o_crear_concepto(
                db, "ALERGIA", alergia.agente, cache_conceptos
            )
            db.add(
                PacienteAntecedente(
                    id_paciente=paciente.id_paciente,
                    id_concepto=concepto.id_concepto,
                    id_consulta=nueva_consulta.id_consulta,
                    fecha_deteccion=fecha_consulta.date(),
                    estado="REGISTRADO",
                    observaciones=f"Tipo: {alergia.tipo} | Severidad: {alergia.severidad}",
                    metadatos={"tipo": alergia.tipo, "severidad": alergia.severidad},
                )
            )

        for cronica in ant.cronicas:
            concepto = _buscar_o_crear_concepto(
                db, "ENFERMEDAD_CRONICA", cronica.nombre, cache_conceptos
            )
            db.add(
                PacienteAntecedente(
                    id_paciente=paciente.id_paciente,
                    id_concepto=concepto.id_concepto,
                    id_consulta=nueva_consulta.id_consulta,
                    fecha_deteccion=date(cronica.anio, 1, 1) if cronica.anio else None,
                    estado="REGISTRADO",
                    observaciones=f"Año diagnóstico: {cronica.anio}" if cronica.anio else None,
                    metadatos={"anio": cronica.anio} if cronica.anio else None,
                )
            )

        for med in ant.medicacion:
            concepto = _buscar_o_crear_concepto(
                db, "MEDICACION", med.nombre, cache_conceptos
            )
            db.add(
                PacienteAntecedente(
                    id_paciente=paciente.id_paciente,
                    id_concepto=concepto.id_concepto,
                    id_consulta=nueva_consulta.id_consulta,
                    fecha_deteccion=fecha_consulta.date(),
                    estado="REGISTRADO",
                    observaciones="Medicación habitual",
                )
            )

        db.commit()
        db.refresh(nueva_consulta)

    except IntegrityError as error:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Conflicto de integridad al registrar la consulta clínica.",
        ) from error

    except SQLAlchemyError as error:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="No fue posible guardar la consulta en la base de datos.",
        ) from error

    except Exception as error:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error inesperado al guardar la consulta clínica.",
        ) from error

    if isinstance(background_tasks, BackgroundTasks):
        background_tasks.add_task(
            _ejecutar_clustering_en_background,
            paciente.id_paciente,
            db.get_bind(),
        )
    else:
        try:
            actualizar_clustering_tras_consulta(db, paciente.id_paciente)
        except Exception as error:
            db.rollback()
            logger.warning(
                "No se pudo actualizar el clustering tras guardar una consulta: %s",
                type(error).__name__,
            )

    return ConsultaCompletaResponse(
        id_consulta=nueva_consulta.id_consulta,
        mensaje="Consulta guardada correctamente",
        fecha_hora=nueva_consulta.fecha_hora,
        id_paciente=nueva_consulta.id_paciente,
    )


def _construir_item_historial(consulta: Consulta, paciente: Paciente) -> ConsultaHistorialItemResponse:
    return ConsultaHistorialItemResponse(
        id_consulta=consulta.id_consulta,
        fecha_hora=consulta.fecha_hora,
        id_paciente=paciente.id_paciente,
        paciente_nombre=f"{paciente.nombres} {paciente.apellidos}".strip(),
        paciente_dni=paciente.num_dni,
        diagnostico_principal=consulta.diagnostico_principal,
        condicion_principal_ranking=consulta.condicion_principal_ranking,
        probabilidad_principal=(
            float(consulta.probabilidad_principal)
            if consulta.probabilidad_principal is not None
            else None
        ),
        prioridad=consulta.prioridad,
        concordancia=consulta.concordancia,
    )


@router.get(
    "",
    response_model=ConsultaHistorialListaResponse,
    summary="Listar historial clínico del especialista autenticado",
)
@router.get(
    "/",
    response_model=ConsultaHistorialListaResponse,
    include_in_schema=False,
)
def listar_consultas_historial(
    id_paciente: int | None = Query(default=None, gt=0),
    fecha_desde: date | None = Query(default=None),
    fecha_hasta: date | None = Query(default=None),
    prioridad: str | None = Query(default=None),
    diagnostico_principal: str | None = Query(default=None),
    busqueda: str | None = Query(default=None),
    salto: int = Query(default=0, ge=0),
    limite: int = Query(default=20, ge=1, le=100),
    usuario_actual: Usuario = Depends(exigir_admin_o_especialista),
    db: Session = Depends(get_db),
) -> ConsultaHistorialListaResponse:
    consulta_base = (
        db.query(Consulta, Paciente)
        .join(Paciente, Consulta.id_paciente == Paciente.id_paciente)
        .join(Especialista, Consulta.id_especialista == Especialista.id_especialista)
        .filter(Especialista.id_usuario == usuario_actual.id_usuario)
    )

    if id_paciente is not None:
        consulta_base = consulta_base.filter(Consulta.id_paciente == id_paciente)
    if fecha_desde is not None:
        consulta_base = consulta_base.filter(func.date(Consulta.fecha_hora) >= fecha_desde)
    if fecha_hasta is not None:
        consulta_base = consulta_base.filter(func.date(Consulta.fecha_hora) <= fecha_hasta)
    if prioridad:
        consulta_base = consulta_base.filter(Consulta.prioridad == prioridad.strip())
    if diagnostico_principal:
        consulta_base = consulta_base.filter(
            Consulta.diagnostico_principal == diagnostico_principal.strip()
        )
    if busqueda and busqueda.strip():
        patron = f"%{busqueda.strip().lower()}%"
        consulta_base = consulta_base.filter(
            or_(
                func.lower(Paciente.nombres).like(patron),
                func.lower(Paciente.apellidos).like(patron),
                func.lower(Paciente.num_dni).like(patron),
                func.lower(func.coalesce(Consulta.diagnostico_principal, "")).like(patron),
            )
        )

    total = consulta_base.count()
    filas = (
        consulta_base.order_by(Consulta.fecha_hora.desc(), Consulta.id_consulta.desc())
        .offset(salto)
        .limit(limite)
        .all()
    )

    return ConsultaHistorialListaResponse(
        total=total,
        salto=salto,
        limite=limite,
        items=[_construir_item_historial(c, p) for c, p in filas],
    )


@router.get(
    "/{id_consulta}",
    response_model=ConsultaHistorialDetalleResponse,
    summary="Obtener detalle completo de una consulta clínica",
)
def obtener_detalle_consulta(
    id_consulta: int,
    usuario_actual: Usuario = Depends(exigir_admin_o_especialista),
    db: Session = Depends(get_db),
) -> ConsultaHistorialDetalleResponse:
    fila = (
        db.query(Consulta, Paciente, Especialista)
        .join(Paciente, Consulta.id_paciente == Paciente.id_paciente)
        .join(Especialista, Consulta.id_especialista == Especialista.id_especialista)
        .filter(
            Consulta.id_consulta == id_consulta,
            Especialista.id_usuario == usuario_actual.id_usuario,
        )
        .first()
    )

    if fila is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="La consulta no existe o no pertenece al especialista autenticado.",
        )

    consulta, paciente, especialista = fila
    datos_clinicos = consulta.datos_clinicos or {}

    signos_vitales = dict(datos_clinicos.get("signos_vitales") or {})
    if not signos_vitales and consulta.signos_vitales:
        sv = consulta.signos_vitales
        signos_vitales = {
            "presion_sistolica": sv.presion_sistolica,
            "presion_diastolica": sv.presion_diastolica,
            "glucosa": float(sv.glucosa) if sv.glucosa is not None else None,
            "temperatura": float(sv.temperatura) if sv.temperatura is not None else None,
            "saturacion_o2": float(sv.saturacion_o2) if sv.saturacion_o2 is not None else None,
            "frecuencia_cardiaca": sv.frecuencia_cardiaca,
            "frecuencia_respiratoria": sv.frec_respiratoria,
        }

    sintomas = list(datos_clinicos.get("sintomas") or [])
    enfermedades = list(datos_clinicos.get("enfermedades") or [])
    if not sintomas and not enfermedades and consulta.detalles:
        for detalle in consulta.detalles:
            concepto = detalle.concepto
            nombre = concepto.nombre if concepto else f"Concepto #{detalle.id_concepto}"
            if detalle.tipo_concepto == "ENFERMEDAD" or (
                concepto and concepto.categoria == "ENFERMEDAD_CIE10"
            ):
                enfermedades.append(
                    {
                        "codigo": detalle.codigo_cie10,
                        "nombre": nombre,
                        "seleccionada": detalle.presente,
                    }
                )
            else:
                sintomas.append(
                    {
                        "nombre": nombre,
                        "presente": detalle.presente,
                        "intensidad": detalle.intensidad,
                        "duracion_dias": detalle.duracion_dias,
                    }
                )

    antecedentes = dict(datos_clinicos.get("antecedentes") or {})
    if not antecedentes:
        antecedentes = {
            "respiratorios": {},
            "alergias": [],
            "cronicas": [],
            "medicacion": [],
        }

    registro_exp = datos_clinicos.get("registro_uso_experimental") or {}
    conclusion_profesional = {
        "diagnostico_principal": consulta.diagnostico_principal,
        "diagnosticos_secundarios": list(consulta.diagnosticos_secundarios or []),
        "concordancia": consulta.concordancia,
        "prioridad": consulta.prioridad,
        "observaciones": consulta.observaciones,
        "recomendaciones": consulta.recomendaciones,
        "consulto_resultados_experimentales": bool(
            registro_exp.get("consulto_resultados_experimentales", False)
        ),
        "utilizo_resultados_experimentales": bool(
            registro_exp.get("utilizo_resultados_experimentales", False)
        ),
        "modelos_experimentales_consultados": list(
            registro_exp.get("modelos_experimentales_consultados") or []
        ),
    }

    resultado_guardado = dict(consulta.resultado_probabilistico or {})
    resultados_clinicos = _limpiar_resultado_clinico(resultado_guardado)
    resultados_experimentales = _sanitizar_resultados_experimentales(
        resultado_guardado.get("resultados_experimentales")
        if isinstance(resultado_guardado.get("resultados_experimentales"), list)
        else []
    )
    variables_ampliadas = dict(datos_clinicos.get("variables_ampliadas") or {})

    return ConsultaHistorialDetalleResponse(
        id_consulta=consulta.id_consulta,
        fecha_hora=consulta.fecha_hora,
        paciente=PacienteResumenHistorial(
            id_paciente=paciente.id_paciente,
            nombres=paciente.nombres,
            apellidos=paciente.apellidos,
            num_dni=paciente.num_dni,
            sexo=paciente.sexo,
            fecha_nacim=paciente.fecha_nacim,
        ),
        especialista=EspecialistaResumenHistorial(
            id_especialista=especialista.id_especialista,
            nombres=especialista.nombres,
            apellidos=especialista.apellidos,
            colegiatura=especialista.colegiatura,
        ),
        signos_vitales=signos_vitales,
        antecedentes=antecedentes,
        sintomas=sintomas,
        enfermedades=enfermedades,
        evidencias_modelo=dict(consulta.evidencias_modelo or {}),
        resultado_probabilistico=resultados_clinicos,
        resultados_clinicos=resultados_clinicos,
        resultados_experimentales=resultados_experimentales,
        variables_ampliadas=variables_ampliadas,
        resultado_cluster_previo=datos_clinicos.get("resultado_cluster_previo"),
        conclusion_profesional=conclusion_profesional,
        version_modelos=consulta.version_modelos,
    )
