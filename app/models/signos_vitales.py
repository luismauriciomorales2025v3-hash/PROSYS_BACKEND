from sqlalchemy import Column, Date, ForeignKey, Integer, Numeric
from sqlalchemy.orm import relationship

from app.database import Base


class SignosVitales(Base):
    __tablename__ = "signos_vitales"

    # Columnas
    id_signos = Column(Integer, primary_key=True)
    fecha_toma = Column(Date, nullable=True)
    presion_sistolica = Column(Integer, nullable=True)
    presion_diastolica = Column(Integer, nullable=True)
    glucosa = Column(Numeric(6, 2), nullable=True)
    saturacion_o2 = Column(Numeric(5, 2), nullable=True)
    frecuencia_cardiaca = Column(Integer, nullable=True)
    frec_respiratoria = Column(Integer, nullable=True)
    temperatura = Column(Numeric(4, 1), nullable=True)

    # Llaves foráneas
    id_paciente = Column(Integer, ForeignKey("paciente.id_paciente"), nullable=False)
    id_especialista = Column(Integer, ForeignKey("especialista.id_especialista"), nullable=False)
    id_consulta = Column(
        Integer,
        ForeignKey("consulta.id_consulta", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )

    # Navegación entre tablas relacionadas
    paciente = relationship("Paciente", back_populates="signos_vitales")
    especialista = relationship("Especialista", back_populates="signos_vitales")
    consulta = relationship("Consulta", back_populates="signos_vitales")