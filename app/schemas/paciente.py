from datetime import date
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class PacienteBase(BaseModel):
    nombres: str = Field(
        min_length=1,
        max_length=50,
    )

    apellidos: str = Field(
        min_length=1,
        max_length=50,
    )

    num_dni: str = Field(
        min_length=8,
        max_length=8,
    )

    sexo: Literal["M", "F"]

    celular: str | None = Field(
        default=None,
        min_length=9,
        max_length=9,
    )

    fecha_nacim: date

    @field_validator(
        "nombres",
        "apellidos",
    )
    @classmethod
    def validar_texto(
        cls,
        valor: str,
    ) -> str:
        valor_limpio = valor.strip()

        if not valor_limpio:
            raise ValueError(
                "El campo no puede estar vacío"
            )

        return valor_limpio

    @field_validator("num_dni")
    @classmethod
    def validar_dni(
        cls,
        valor: str,
    ) -> str:
        valor_limpio = valor.strip()

        if (
            len(valor_limpio) != 8
            or not valor_limpio.isdigit()
        ):
            raise ValueError(
                "El DNI debe contener "
                "exactamente 8 dígitos"
            )

        return valor_limpio

    @field_validator("celular")
    @classmethod
    def validar_celular(
        cls,
        valor: str | None,
    ) -> str | None:
        if valor is None:
            return None

        valor_limpio = valor.strip()

        if not valor_limpio:
            return None

        if (
            len(valor_limpio) != 9
            or not valor_limpio.isdigit()
            or not valor_limpio.startswith("9")
        ):
            raise ValueError(
                "El celular debe contener "
                "9 dígitos y comenzar con 9"
            )

        return valor_limpio

    @field_validator("fecha_nacim")
    @classmethod
    def validar_fecha_nacimiento(
        cls,
        valor: date,
    ) -> date:
        if valor < date(1900, 1, 1):
            raise ValueError(
                "La fecha de nacimiento no puede "
                "ser anterior al año 1900"
            )

        if valor > date.today():
            raise ValueError(
                "La fecha de nacimiento "
                "no puede ser futura"
            )

        return valor


class PacienteCreate(PacienteBase):
    pass


class PacienteUpdate(BaseModel):
    nombres: str | None = Field(
        default=None,
        min_length=1,
        max_length=50,
    )

    apellidos: str | None = Field(
        default=None,
        min_length=1,
        max_length=50,
    )

    num_dni: str | None = Field(
        default=None,
        min_length=8,
        max_length=8,
    )

    sexo: Literal["M", "F"] | None = None

    celular: str | None = Field(
        default=None,
        min_length=9,
        max_length=9,
    )

    fecha_nacim: date | None = None

    @field_validator(
        "nombres",
        "apellidos",
    )
    @classmethod
    def validar_texto(
        cls,
        valor: str | None,
    ) -> str | None:
        if valor is None:
            return None

        valor_limpio = valor.strip()

        if not valor_limpio:
            raise ValueError(
                "El campo no puede estar vacío"
            )

        return valor_limpio

    @field_validator("num_dni")
    @classmethod
    def validar_dni(
        cls,
        valor: str | None,
    ) -> str | None:
        if valor is None:
            return None

        valor_limpio = valor.strip()

        if (
            len(valor_limpio) != 8
            or not valor_limpio.isdigit()
        ):
            raise ValueError(
                "El DNI debe contener "
                "exactamente 8 dígitos"
            )

        return valor_limpio

    @field_validator("celular")
    @classmethod
    def validar_celular(
        cls,
        valor: str | None,
    ) -> str | None:
        if valor is None:
            return None

        valor_limpio = valor.strip()

        if not valor_limpio:
            return None

        if (
            len(valor_limpio) != 9
            or not valor_limpio.isdigit()
            or not valor_limpio.startswith("9")
        ):
            raise ValueError(
                "El celular debe contener "
                "9 dígitos y comenzar con 9"
            )

        return valor_limpio

    @field_validator("fecha_nacim")
    @classmethod
    def validar_fecha_nacimiento(
        cls,
        valor: date | None,
    ) -> date | None:
        if valor is None:
            return None

        if valor < date(1900, 1, 1):
            raise ValueError(
                "La fecha de nacimiento no puede "
                "ser anterior al año 1900"
            )

        if valor > date.today():
            raise ValueError(
                "La fecha de nacimiento "
                "no puede ser futura"
            )

        return valor


class PacienteResponse(PacienteBase):
    id_paciente: int
    id_usuario: int
    ultima_consulta: date | None = None

    model_config = ConfigDict(
        from_attributes=True,
    )