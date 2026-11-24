"""Rutas del clustering; la preparación y el cálculo viven en el servicio."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.dependencies import exigir_admin, exigir_admin_o_especialista
from app.database import get_db
from app.models.paciente import Paciente
from app.models.usuario import Usuario
from app.schemas.clustering import (
    PerfilClusterResponse, PrevisualizacionClusterRequest,
    PrevisualizacionClusterResponse, ReentrenamientoResponse,
)
from app.services.clustering_kmeans import (
    entrenar_clustering,
    obtener_perfil_paciente,
    registrar_asignacion,
    previsualizar_cluster_desde_consulta,
)


router = APIRouter(tags=["Clustering"])


@router.post(
    "/clusters/previsualizar", response_model=PrevisualizacionClusterResponse,
    summary="Comparar una consulta con los medoides sin guardar resultados",
)
def previsualizar_cluster(
    payload: PrevisualizacionClusterRequest,
    usuario_actual: Usuario = Depends(exigir_admin_o_especialista),
    db: Session = Depends(get_db),
) -> dict:
    paciente = db.query(Paciente).filter(
        Paciente.id_paciente == payload.id_paciente,
        Paciente.id_usuario == usuario_actual.id_usuario,
    ).first()
    if paciente is None:
        raise HTTPException(status_code=404, detail="Paciente no encontrado para esta cuenta.")
    try:
        return previsualizar_cluster_desde_consulta(db, paciente, payload.datos_consulta)
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


def _exigir_paciente(db: Session, id_paciente: int) -> None:
    if db.query(Paciente.id_paciente).filter(Paciente.id_paciente == id_paciente).first() is None:
        raise HTTPException(status_code=404, detail="Paciente no encontrado.")


@router.post(
    "/clusters/reentrenar", response_model=ReentrenamientoResponse,
    summary="Reentrenar los perfiles de pacientes",
)
def reentrenar(
    _: Usuario = Depends(exigir_admin),
    db: Session = Depends(get_db),
) -> dict:
    try:
        return entrenar_clustering(db)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.get(
    "/pacientes/{id_paciente}/cluster", response_model=PerfilClusterResponse,
    summary="Consultar el perfil vigente",
)
def consultar_cluster(
    id_paciente: int,
    _: Usuario = Depends(exigir_admin_o_especialista),
    db: Session = Depends(get_db),
) -> dict:
    _exigir_paciente(db, id_paciente)
    perfil = obtener_perfil_paciente(db, id_paciente)
    if perfil is None:
        raise HTTPException(status_code=404, detail="El paciente aún no tiene una asignación vigente.")
    return perfil


@router.post(
    "/pacientes/{id_paciente}/cluster", response_model=PerfilClusterResponse,
    summary="Clasificar y registrar un paciente",
)
def asignar_cluster(
    id_paciente: int,
    _: Usuario = Depends(exigir_admin_o_especialista),
    db: Session = Depends(get_db),
) -> dict:
    _exigir_paciente(db, id_paciente)
    try:
        return registrar_asignacion(db, id_paciente)
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error
