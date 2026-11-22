from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    Numeric,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship

from app.database import Base


TIPO_JSON = JSON().with_variant(JSONB, "postgresql")


class Consulta(Base):
    __tablename__ = "consulta"

    # Columnas originales
    id_consulta = Column(Integer, primary_key=True)
    fecha_hora = Column(DateTime(timezone=True), nullable=True, server_default=func.now())
    tipo_consulta = Column(Text, nullable=True)

    # Llaves foráneas
    id_paciente = Column(Integer, ForeignKey("paciente.id_paciente"), nullable=False, index=True)
    id_especialista = Column(Integer, ForeignKey("especialista.id_especialista"), nullable=False, index=True)

    # Conclusión profesional e inferencia bayesiana persistida
    diagnostico_principal = Column(String(80), nullable=True, index=True)
    diagnosticos_secundarios = Column(TIPO_JSON, nullable=False, default=list)
    concordancia = Column(String(40), nullable=True)
    prioridad = Column(String(30), nullable=True, index=True)
    observaciones = Column(Text, nullable=True)
    recomendaciones = Column(Text, nullable=True)
    condicion_principal_ranking = Column(String(80), nullable=True)
    probabilidad_principal = Column(Numeric(6, 2), nullable=True)
    version_modelos = Column(String(40), nullable=True)
    evidencias_modelo = Column(TIPO_JSON, nullable=False, default=dict)
    resultado_probabilistico = Column(TIPO_JSON, nullable=False, default=dict)
    datos_clinicos = Column(TIPO_JSON, nullable=False, default=dict)

    # Navegación entre tablas relacionadas
    paciente = relationship("Paciente", back_populates="consultas")
    especialista = relationship("Especialista", back_populates="consultas")
    detalles = relationship(
        "DetalleConsulta",
        back_populates="consulta",
        cascade="all, delete-orphan",
    )
    signos_vitales = relationship(
        "SignosVitales",
        back_populates="consulta",
        uselist=False,
        cascade="all, delete-orphan",
    )
    antecedentes = relationship("PacienteAntecedente", back_populates="consulta")