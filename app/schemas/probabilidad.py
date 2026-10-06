from pydantic import BaseModel, ConfigDict


class ProbabilidadBase(BaseModel):

    matriz_probabilidad: str
    id_nodo_red: int


# POST
class ProbabilidadCreate(ProbabilidadBase):
    pass


# GET
class ProbabilidadResponse(ProbabilidadBase):

    id_cpt: int

    model_config = ConfigDict(from_attributes=True)