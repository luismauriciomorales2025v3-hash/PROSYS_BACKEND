from sqlalchemy import Column, Integer, String
from sqlalchemy.orm import relationship

from app.database import Base


class Especialista(Base):
    __tablename__ = "especialista"

    # Columnas
    id_especialista = Column(Integer, primary_key=True)
    nombres = Column(String(50), nullable=True)
    apellidos = Column(String(50), nullable=True)
    colegiatura = Column(String(20), nullable=True)
    num_dni = Column(String(8), nullable=True)
    celular = Column(String(9), nullable=True)

    # Llaves foráneas
    # (ninguna: esta tabla es el lado "uno")

    # Navegación entre tablas relacionadas
    usuario = relationship("Usuario", back_populates="especialista", uselist=False)
    signos_vitales = relationship("SignosVitales", back_populates="especialista")
    consultas = relationship("Consulta", back_populates="especialista")