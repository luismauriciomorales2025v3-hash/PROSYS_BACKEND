from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, EmailStr, Field, field_validator


class CrearEstudianteRequest(BaseModel):
    email: EmailStr
    password_temporal: str = Field(min_length=8)

    @field_validator("password_temporal")
    @classmethod
    def validar_password(cls, valor: str) -> str:
        if len(valor.encode("utf-8")) > 72:
            raise ValueError("La contraseña es demasiado larga (máximo 72 bytes)")
        return valor


class UsuarioAdminResponse(BaseModel):
    id_usuario: int
    email: Optional[str] = None
    estado: str
    rol: Optional[str] = None
    roles: list[str] = Field(default_factory=list)
    nombres: Optional[str] = None
    apellidos: Optional[str] = None
    num_dni: Optional[str] = None
    celular: Optional[str] = None
    colegiatura: Optional[str] = None
    fecha_registro: Optional[datetime] = None


class CambiarEstadoRequest(BaseModel):
    estado: Literal["aprobado", "rechazado"]


class CambiarRolRequest(BaseModel):
    rol: Literal["admin", "especialista"]
    accion: Literal["agregar", "quitar"]


class AuditoriaResponse(BaseModel):
    id_auditoria: int
    fecha: datetime
    accion: str
    detalle: Optional[str] = None
    admin_email: Optional[str] = None
    afectado_email: Optional[str] = None
    afectado_nombre: Optional[str] = None


class RestablecerPasswordRequest(BaseModel):
    password_temporal: str = Field(min_length=8)

    @field_validator("password_temporal")
    @classmethod
    def temporal_max_72_bytes(cls, v: str) -> str:
        if len(v.encode("utf-8")) > 72:
            raise ValueError("La contraseña es demasiado larga (máximo 72 bytes)")
        return v
