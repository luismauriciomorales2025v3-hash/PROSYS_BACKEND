from sqlalchemy import Column, Integer, Date, Numeric, ForeignKey
from sqlalchemy.orm import relationship

from app.database import Base


class SignosVitales(Base):
    __tablename__ = "signos_vitales"

    # Columnas
    id_signos = Column(Integer, primary_key=True)
    fecha_toma = Column(Date, nullable=True)
    saturacion_o2 = Column(Numeric(6, 0), nullable=True)
    frec_respiratoria = Column(Integer, nullable=True)
    temperatura = Column(Numeric(6, 0), nullable=True)

    # Llaves foráneas
    id_paciente = Column(Integer, ForeignKey("paciente.id_paciente"), nullable=False)
    id_especialista = Column(Integer, ForeignKey("especialista.id_especialista"), nullable=False)

    # Navegación entre tablas relacionadas
    paciente = relationship("Paciente", back_populates="signos_vitales")
    especialista = relationship("Especialista", back_populates="signos_vitales")