from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ConsultaBase(BaseModel):
    fecha_hora: datetime | None = None
    tipo_consulta: str | None = None
    id_paciente: int
    id_especialista: int


class ConsultaCreate(ConsultaBase):
    pass


class ConsultaResponse(ConsultaBase):
    id_consulta: int

    model_config = ConfigDict(from_attributes=True)


class SignosVitalesInput(BaseModel):
    presion_sistolica: int = Field(ge=50, le=250)
    presion_diastolica: int = Field(ge=30, le=150)
    glucosa: float = Field(ge=20, le=600)
    temperatura: float = Field(ge=30, le=45)
    saturacion_o2: float | None = Field(default=None, ge=50, le=100)
    frecuencia_cardiaca: int | None = Field(default=None, ge=30, le=220)
    frecuencia_respiratoria: int | None = Field(default=None, ge=5, le=60)


class AntecedentesRespiratoriosInput(BaseModel):
    neumonia: Literal["SI", "NO", "DESCONOCIDO"] = "DESCONOCIDO"
    insuficiencia_respiratoria: Literal["SI", "NO", "DESCONOCIDO"] = "DESCONOCIDO"
    epoc: Literal["SI", "NO", "DESCONOCIDO"] = "DESCONOCIDO"
    asma: Literal["SI", "NO", "DESCONOCIDO"] = "DESCONOCIDO"


class AlergiaInput(BaseModel):
    agente: str = Field(min_length=1, max_length=150)
    tipo: str = Field(default="otro", max_length=50)
    severidad: str = Field(default="leve", max_length=50)


class CronicaInput(BaseModel):
    nombre: str = Field(min_length=1, max_length=150)
    anio: int | None = Field(default=None, ge=1900, le=2100)


class MedicacionInput(BaseModel):
    nombre: str = Field(min_length=1, max_length=150)


class AntecedentesInput(BaseModel):
    respiratorios: AntecedentesRespiratoriosInput = Field(
        default_factory=AntecedentesRespiratoriosInput
    )
    alergias: list[AlergiaInput] = Field(default_factory=list)
    cronicas: list[CronicaInput] = Field(default_factory=list)
    medicacion: list[MedicacionInput] = Field(default_factory=list)


class SintomaConsultaInput(BaseModel):
    id: int | None = None
    nombre: str = Field(min_length=1, max_length=200)
    categoria: str | None = Field(default=None, max_length=50)
    presente: bool
    intensidad: str | None = Field(default=None, max_length=30)
    duracion_dias: int | None = Field(default=None, ge=0, le=3650)


class EnfermedadConsultaInput(BaseModel):
    id: int | None = None
    codigo: str | None = Field(default=None, max_length=20)
    nombre: str = Field(min_length=1, max_length=200)
    categoria: str | None = Field(default=None, max_length=50)
    seleccionada: bool


class DatosConsultaInput(BaseModel):
    signos_vitales: SignosVitalesInput
    antecedentes: AntecedentesInput = Field(default_factory=AntecedentesInput)
    sintomas: list[SintomaConsultaInput] = Field(default_factory=list)
    enfermedades: list[EnfermedadConsultaInput] = Field(default_factory=list)
    variables_ampliadas: dict[str, Any] = Field(default_factory=dict)


class ConclusionProfesionalInput(BaseModel):
    diagnostico_principal: str = Field(min_length=1, max_length=80)
    diagnosticos_secundarios: list[str] = Field(default_factory=list)
    concordancia: Literal["coincide", "parcial", "no_coincide", "insuficiente"]
    prioridad: Literal["baja", "moderada", "alta", "inmediata"]
    observaciones: str = Field(min_length=10, max_length=1000)
    recomendaciones: str = Field(min_length=10, max_length=1000)
    consulto_resultados_experimentales: bool = False
    utilizo_resultados_experimentales: bool = False
    modelos_experimentales_consultados: list[str] = Field(default_factory=list)

    @field_validator("observaciones", "recomendaciones", "diagnostico_principal")
    @classmethod
    def limpiar_texto(cls, valor: str) -> str:
        limpio = valor.strip()
        if not limpio:
            raise ValueError("El campo no puede estar vacío")
        return limpio

    @field_validator("observaciones", "recomendaciones")
    @classmethod
    def validar_largo_minimo(cls, valor: str) -> str:
        if len(valor) < 10:
            raise ValueError("Debe contener al menos 10 caracteres")
        return valor


class ConsultaCompletaRequest(BaseModel):
    id_paciente: int = Field(gt=0)
    fecha_evaluacion: datetime | None = None
    datos_consulta: DatosConsultaInput
    evidencias_modelo: dict[str, Any] = Field(default_factory=dict)
    resultado_probabilistico: dict[str, Any] = Field(default_factory=dict)
    resultados_clinicos: dict[str, Any] | None = None
    resultados_experimentales: list[dict[str, Any]] = Field(default_factory=list)
    conclusion_profesional: ConclusionProfesionalInput

    @field_validator("resultado_probabilistico")
    @classmethod
    def validar_resultado_no_vacio(cls, valor: dict[str, Any]) -> dict[str, Any]:
        if not valor or "ranking_probabilistico" not in valor or "resultados" not in valor:
            raise ValueError(
                "El resultado probabilístico debe incluir ranking_probabilistico y resultados."
            )
        return valor


class ConsultaCompletaResponse(BaseModel):
    id_consulta: int
    mensaje: str
    fecha_hora: datetime
    id_paciente: int


class PacienteResumenHistorial(BaseModel):
    id_paciente: int
    nombres: str
    apellidos: str
    num_dni: str
    sexo: str
    fecha_nacim: date


class EspecialistaResumenHistorial(BaseModel):
    id_especialista: int
    nombres: str
    apellidos: str
    colegiatura: str | None = None


class ConsultaHistorialItemResponse(BaseModel):
    id_consulta: int
    fecha_hora: datetime
    id_paciente: int
    paciente_nombre: str
    paciente_dni: str
    diagnostico_principal: str | None = None
    condicion_principal_ranking: str | None = None
    probabilidad_principal: float | None = None
    prioridad: str | None = None
    concordancia: str | None = None


class ConsultaHistorialListaResponse(BaseModel):
    total: int
    salto: int
    limite: int
    items: list[ConsultaHistorialItemResponse]


class ConsultaHistorialDetalleResponse(BaseModel):
    id_consulta: int
    fecha_hora: datetime
    paciente: PacienteResumenHistorial
    especialista: EspecialistaResumenHistorial
    signos_vitales: dict[str, Any]
    antecedentes: dict[str, Any]
    sintomas: list[dict[str, Any]]
    enfermedades: list[dict[str, Any]]
    evidencias_modelo: dict[str, Any]
    resultado_probabilistico: dict[str, Any]
    resultados_clinicos: dict[str, Any] = Field(default_factory=dict)
    resultados_experimentales: list[dict[str, Any]] = Field(default_factory=list)
    variables_ampliadas: dict[str, Any] = Field(default_factory=dict)
    resultado_cluster_previo: dict[str, Any] | None = None
    conclusion_profesional: dict[str, Any]
    version_modelos: str | None = None
