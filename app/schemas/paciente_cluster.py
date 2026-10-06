from pydantic import BaseModel, ConfigDict
from datetime import date


class PacienteClusterBase(BaseModel):

    id_cluster: int
    id_paciente: int
    fecha_asignacion: date


# POST
class PacienteClusterCreate(PacienteClusterBase):
    pass


# GET
class PacienteClusterResponse(PacienteClusterBase):

    id_asignacion: int

    model_config = ConfigDict(from_attributes=True)