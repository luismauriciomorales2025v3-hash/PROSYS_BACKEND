from pydantic import BaseModel, ConfigDict


class EspecialistaBase(BaseModel):

    nombres: str
    apellidos: str
    colegiatura: str
    num_dni : str
    celular : str
    id_usuario: int


"""POST"""
class EspecialistaCreate(EspecialistaBase):
    pass

"""GET"""
class EspecialistaResponse(EspecialistaBase):
    id_especialista: int
    model_config = ConfigDict(from_attributes=True)
    