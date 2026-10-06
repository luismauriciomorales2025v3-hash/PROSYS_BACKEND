from pydantic import BaseModel, ConfigDict


class NodoRedBase(BaseModel):

    id_concepto: int
    tipo_origen: str


# POST
class NodoRedCreate(NodoRedBase):
    pass


# GET
class NodoRedResponse(NodoRedBase):

    id_nodo_red: int

    model_config = ConfigDict(from_attributes=True)