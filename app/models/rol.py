from sqlalchemy import Column, Integer, String, Text
from sqlalchemy.orm import relationship

from app.database import Base


class Rol(Base):
    __tablename__ = "rol"

    # Columnas
    id_rol = Column(Integer, primary_key=True)
    nombre = Column(String(50), nullable=True)
    descripcion = Column(Text, nullable=False)

    # Llaves foráneas
    # (ninguna: esta tabla es el lado "uno")

    # Navegación entre tablas relacionadas
    usuarios_rol = relationship("UsuarioRol", back_populates="rol")