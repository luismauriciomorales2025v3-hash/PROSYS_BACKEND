from sqlalchemy import Column, Integer, ForeignKey
from sqlalchemy.orm import relationship

from app.database import Base


class UsuarioRol(Base):
    __tablename__ = "usuario_rol"

    # Columnas
    id_usu_rol = Column(Integer, primary_key=True)

    # Llaves foráneas
    id_usuario = Column(Integer, ForeignKey("usuario.id_usuario"), nullable=False)
    id_rol = Column(Integer, ForeignKey("rol.id_rol"), nullable=False)

    # Navegación entre tablas relacionadas
    usuario = relationship("Usuario", back_populates="roles")
    rol = relationship("Rol", back_populates="usuarios_rol")