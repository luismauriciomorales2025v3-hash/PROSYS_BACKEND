from pydantic import BaseModel, ConfigDict
from datetime import date


class PacienteAntecedenteBase(BaseModel):

    fecha_deteccion: date | None = None
    observaciones: str | None = None
    id_paciente: int
    id_concepto: int


# POST
class PacienteAntecedenteCreate(PacienteAntecedenteBase):
    pass


# GET
class PacienteAntecedenteResponse(PacienteAntecedenteBase):

    id_pac_ant: int

    model_config = ConfigDict(from_attributes=True)