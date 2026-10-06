from pydantic import BaseModel, ConfigDict
from datetime import datetime


class ConsultaBase(BaseModel):

    fecha_hora: datetime | None = None
    tipo_consulta: str | None = None
    id_paciente: int
    id_especialista: int


# POST
class ConsultaCreate(ConsultaBase):
    pass


# GET
class ConsultaResponse(ConsultaBase):

    id_consulta: int

    model_config = ConfigDict(from_attributes=True)