from sqlalchemy import Column, Integer, Date, Text, ForeignKey
from sqlalchemy.orm import relationship

from app.database import Base


class PacienteAntecedente(Base):
    __tablename__ = "paciente_antecedente"

    # Columnas
    id_pac_ant = Column(Integer, primary_key=True)
    fecha_deteccion = Column(Date, nullable=True)
    observaciones = Column(Text, nullable=True)

    # Llaves foráneas
    id_paciente = Column(Integer, ForeignKey("paciente.id_paciente"), nullable=False)
    id_concepto = Column(Integer, ForeignKey("diccionario_clinico.id_concepto"), nullable=False)

    # Navegación entre tablas relacionadas
    paciente = relationship("Paciente", back_populates="antecedentes")
    concepto = relationship("DiccionarioClinico", back_populates="antecedentes")