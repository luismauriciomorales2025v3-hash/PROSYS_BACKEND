from pydantic import BaseModel, ConfigDict


class UsuarioRolBase(BaseModel):

    id_usuario: int
    id_rol: int


# POST
class UsuarioRolCreate(UsuarioRolBase):
    pass


# GET
class UsuarioRolResponse(UsuarioRolBase):

    id_usu_rol: int

    model_config = ConfigDict(from_attributes=True)