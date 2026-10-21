from typing import Literal, Optional

from pydantic import BaseModel


class UsuarioAdminResponse(BaseModel):
    id_usuario: int
    email: Optional[str] = None
    estado: str
    rol: Optional[str] = None
    nombres: Optional[str] = None
    apellidos: Optional[str] = None
    num_dni: Optional[str] = None
    celular: Optional[str] = None
    colegiatura: Optional[str] = None


class CambiarEstadoRequest(BaseModel):
    estado: Literal["aprobado", "rechazado"]