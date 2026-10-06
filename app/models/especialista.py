from sqlalchemy import Column, ForeignKey, Integer, String
from sqlalchemy.orm import relationship

from app.database import Base


class Especialista(Base):
    __tablename__ = "especialista"

    # Columnas
    id_especialista = Column(Integer, primary_key=True)
    nombres = Column(String(50), nullable=False)
    apellidos = Column(String(50), nullable=False)
    colegiatura = Column(String(20), nullable=True)
    num_dni = Column(String(8), nullable=False)
    celular = Column(String(9), nullable=False)

    # Llaves foráneas
    # (ninguna: esta tabla es el lado "uno")
    id_usuario = Column(Integer, ForeignKey("usuario.id_usuario"), nullable=False, unique=True)

    # Navegación entre tablas relacionadas
    signos_vitales = relationship("SignosVitales", back_populates="especialista")
    consultas = relationship("Consulta", back_populates="especialista")
    usuario = relationship("Usuario", back_populates="especialista")