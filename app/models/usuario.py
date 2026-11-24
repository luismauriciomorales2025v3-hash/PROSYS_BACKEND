from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, func
from sqlalchemy.orm import relationship

from app.database import Base


class Usuario(Base):
    __tablename__ = "usuario"

    # Columnas
    id_usuario = Column(Integer, primary_key=True)
    email = Column(String(50), nullable=True)
    nombres = Column(String(100), nullable=True)
    apellidos = Column(String(100), nullable=True)
    password_hash = Column(String(255), nullable=True)
    estado = Column(String(20), nullable=False, default="pendiente", server_default="pendiente")
    fecha_registro = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    # Navegación entre tablas relacionadas
    roles = relationship("UsuarioRol", back_populates="usuario")
