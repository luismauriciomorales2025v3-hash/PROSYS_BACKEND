from pydantic import BaseModel, ConfigDict


class RelacionRedBase(BaseModel):

    id_nodo_padre: int
    id_nodo_hijo: int


# POST
class RelacionRedCreate(RelacionRedBase):
    pass


# GET
class RelacionRedResponse(RelacionRedBase):

    id_realacionrd: int

    model_config = ConfigDict(from_attributes=True)