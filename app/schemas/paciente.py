from datetime import date

from pydantic import BaseModel


class PacienteBase(BaseModel):
    nombre : str
    apellidos: str
    num_dni : str
    sexo : str
    celular : str
    fecha_nacim : date

class PacienteResponse(PacienteBase):
    id_paciente: int

    class config:
        from_attributes = True