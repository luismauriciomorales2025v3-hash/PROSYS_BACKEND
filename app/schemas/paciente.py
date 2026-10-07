from datetime import date

from pydantic import BaseModel, ConfigDict


class PacienteBase(BaseModel):
    nombre : str
    apellidos: str
    num_dni : str
    sexo : str
    celular : str
    fecha_nacim : date
    id_usuario: int

"""POST"""
class PacienteCreate(PacienteBase):
    pass
"""GET"""
class PacienteResponse(PacienteBase):
    id_paciente: int

    model_config = ConfigDict(from_attributes=True)