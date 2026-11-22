from sqlalchemy import JSON, Column, Date, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship

from app.database import Base


TIPO_JSON_ANTECEDENTE = JSON().with_variant(JSONB, "postgresql")


class PacienteAntecedente(Base):
    __tablename__ = "paciente_antecedente"

    # Columnas
    id_pac_ant = Column(Integer, primary_key=True)
    fecha_deteccion = Column(Date, nullable=True)
    observaciones = Column(Text, nullable=True)
    estado = Column(String(20), nullable=True)
    metadatos = Column(TIPO_JSON_ANTECEDENTE, nullable=True)

    # Llaves foráneas
    id_paciente = Column(Integer, ForeignKey("paciente.id_paciente"), nullable=False)
    id_concepto = Column(Integer, ForeignKey("diccionario_clinico.id_concepto"), nullable=False)
    id_consulta = Column(
        Integer,
        ForeignKey("consulta.id_consulta", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    # Navegación entre tablas relacionadas
    paciente = relationship("Paciente", back_populates="antecedentes")
    concepto = relationship("DiccionarioClinico", back_populates="antecedentes")
    consulta = relationship("Consulta", back_populates="antecedentes")