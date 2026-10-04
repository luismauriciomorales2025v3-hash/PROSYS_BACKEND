

from datetime import  datetime

from pydantic import BaseModel, ConfigDict


class Signos_VitalesBase(BaseModel):

    fecha_toma: datetime
    saturacion_o2: float
    frec_respiratoria: float
    temperatura: float
    id_paciente: int
    id_especialista: int

"""POST"""
class Signos_VitalesCreate(Signos_VitalesBase):
    pass

"""GET"""
class Signos_VitalesResponse(Signos_VitalesBase):
    id_signos: int
    model_config = ConfigDict(from_attributes=True)