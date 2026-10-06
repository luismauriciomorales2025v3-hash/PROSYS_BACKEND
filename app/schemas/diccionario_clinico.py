from pydantic import BaseModel, ConfigDict


class DiccionarioClinicoBase(BaseModel):

    categoria: str
    nombre: str


# POST
class DiccionarioClinicoCreate(DiccionarioClinicoBase):
    pass


# GET
class DiccionarioClinicoResponse(DiccionarioClinicoBase):

    id_concepto: int

    model_config = ConfigDict(from_attributes=True)