from sqlalchemy import Column, Integer, String, ForeignKey
from sqlalchemy.orm import relationship

from app.database import Base


class Usuario(Base):
    __tablename__ = "usuario"

    # Columnas
    id_usuario = Column(Integer, primary_key=True)
    email = Column(String(50), nullable=True)
    password_hash = Column(String(255), nullable=True)
    estado = Column(String(20), nullable=False, default="pendiente", server_default="pendiente")


    # Navegación entre tablas relacionadas
    roles = relationship("UsuarioRol", back_populates="usuario")