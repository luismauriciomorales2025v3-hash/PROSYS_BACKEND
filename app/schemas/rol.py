from pydantic import BaseModel, ConfigDict


class RolBase(BaseModel):

    nombre: str | None = None
    descripcion: str | None = None


# POST
class RolCreate(RolBase):
    pass


# GET
class RolResponse(RolBase):

    id_rol: int

    model_config = ConfigDict(from_attributes=True)