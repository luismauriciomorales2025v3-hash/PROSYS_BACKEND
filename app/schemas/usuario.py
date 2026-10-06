from pydantic import BaseModel, ConfigDict


class UsuarioBase(BaseModel):

    email: str | None = None
    password_hash: str | None = None
    id_especialista: int | None = None


# POST
class UsuarioCreate(UsuarioBase):
    pass


# GET
class UsuarioResponse(UsuarioBase):

    id_usuario: int

    model_config = ConfigDict(from_attributes=True)