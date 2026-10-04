from sqlalchemy import Column, Integer, Nullable, String
from sqlalchemy.orm import relationship;
from app.database import Base


class Rol(Base):

    __tablename__ = "rol"
    id_rol = Column(Integer, primary_key=True)
    nombre = Column(String(50))
    descripcion = Column(String)


usuario_rol = relationship(usuario_rol)


