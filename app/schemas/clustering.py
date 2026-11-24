"""Respuestas públicas del servicio de clustering."""

from pydantic import BaseModel, Field

from app.schemas.consulta import DatosConsultaInput


class DiagnosticoFrecuente(BaseModel):
    diagnostico: str
    pacientes: int
    porcentaje: float


class PerfilClusterResponse(BaseModel):
    id_paciente: int
    id_cluster: int
    tamano_cluster: int
    confianza: str
    pacientes_con_diagnostico: int
    diagnosticos_frecuentes: list[DiagnosticoFrecuente]


class PrevisualizacionClusterRequest(BaseModel):
    id_paciente: int = Field(gt=0)
    datos_consulta: DatosConsultaInput


class PrevisualizacionClusterResponse(PerfilClusterResponse):
    distancia_al_medoid: float


class ReentrenamientoResponse(BaseModel):
    k: int
    silueta: float
    siluetas_por_k: dict[int, float]
    iteraciones: int
    pacientes: int
    medoides: list[int]
    tamanos: list[int]
