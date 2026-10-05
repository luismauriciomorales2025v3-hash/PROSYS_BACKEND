from sqlalchemy import Column, Integer, String, ForeignKey
from sqlalchemy.orm import relationship

from app.database import Base


class Usuario(Base):
    __tablename__ = "usuario"

    # Columnas
    id_usuario = Column(Integer, primary_key=True)
    email = Column(String(50), nullable=True)
    password_hash = Column(String(255), nullable=True)

    # Llaves foráneas
    id_especialista = Column(Integer, ForeignKey("especialista.id_especialista"), nullable=True)

    # Navegación entre tablas relacionadas
    especialista = relationship("Especialista", back_populates="usuario")
    roles = relationship("UsuarioRol", back_populates="usuario")