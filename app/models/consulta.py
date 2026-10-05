from sqlalchemy import Column, Integer, Text, DateTime, ForeignKey
from sqlalchemy.orm import relationship

from app.database import Base


class Consulta(Base):
    __tablename__ = "consulta"

    # Columnas
    id_consulta = Column(Integer, primary_key=True)
    fecha_hora = Column(DateTime, nullable=True)
    tipo_consulta = Column(Text, nullable=True)

    # Llaves foráneas
    id_paciente = Column(Integer, ForeignKey("paciente.id_paciente"), nullable=False)
    id_especialista = Column(Integer, ForeignKey("especialista.id_especialista"), nullable=False)

    # Navegación entre tablas relacionadas
    paciente = relationship("Paciente", back_populates="consultas")
    especialista = relationship("Especialista", back_populates="consultas")
    detalles = relationship("DetalleConsulta", back_populates="consulta")