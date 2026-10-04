from sqlalchemy import Boolean, Column, Date, Integer, String
from app.database import Base
from sqlalchemy.orm import relationship


class Paciente(Base):
    __tablename__ = "paciente"
    id_paciente = Column(Integer, primary_key=True, index=True)
    nombres = Column(String(50), nullable=False)
    apellidos = Column(String(50), nullable=False)
    num_dni = Column(String(8), nullable=False)
    sexo = Column(Boolean, nullable=False)
    celular = Column(String(9), nullable=False)
    fecha_nacim = Column(Date, nullable=False)


    """Navegación entre tablas relacionadas"""
    signos_vitales = relationship("Signos_Vitales", back_populates="paciente")

    