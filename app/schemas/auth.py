from typing import Optional

from pydantic import BaseModel, EmailStr, Field, field_validator


class RegistroRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8)
    nombres: str = Field(min_length=1, max_length=100)
    apellidos: str = Field(min_length=1, max_length=100)
    num_dni: str
    celular: str
    colegiatura: Optional[str] = Field(default=None, max_length=20)

    @field_validator("password")
    @classmethod
    def password_max_72_bytes(cls, v: str) -> str:
        if len(v.encode("utf-8")) > 72:
            raise ValueError("La contraseña es demasiado larga (máximo 72 bytes)")
        return v

    @field_validator("num_dni")
    @classmethod
    def dni_8_digitos(cls, v: str) -> str:
        if not (v.isdigit() and len(v) == 8):
            raise ValueError("El DNI debe tener 8 dígitos")
        return v

    @field_validator("celular")
    @classmethod
    def celular_9_digitos(cls, v: str) -> str:
        if not (v.isdigit() and len(v) == 9):
            raise ValueError("El celular debe tener 9 dígitos")
        return v


class RegistroEstudianteRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8)
    nombres: str = Field(min_length=1, max_length=50)
    apellidos: str = Field(min_length=1, max_length=50)

    @field_validator("password")
    @classmethod
    def password_max_72_bytes(cls, v: str) -> str:
        if len(v.encode("utf-8")) > 72:
            raise ValueError("La contraseña es demasiado larga (máximo 72 bytes)")
        return v

    @field_validator("nombres", "apellidos")
    @classmethod
    def limpiar_nombre(cls, v: str) -> str:
        valor = " ".join(v.split())
        if not valor:
            raise ValueError("Este campo es obligatorio")
        return valor

class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class CuentaResponse(BaseModel):
    id_usuario: int
    email: Optional[str] = None
    estado: str
    rol: Optional[str] = None
    roles: list[str] = Field(default_factory=list)
    nombres: Optional[str] = None
    apellidos: Optional[str] = None


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    cuenta: Optional[CuentaResponse] = None

class CambiarPasswordRequest(BaseModel):
    password_actual: str
    password_nueva: str = Field(min_length=8)

    @field_validator("password_nueva")
    @classmethod
    def nueva_max_72_bytes(cls, v: str) -> str:
        if len(v.encode("utf-8")) > 72:
            raise ValueError("La contraseña es demasiado larga (máximo 72 bytes)")
        return v    
