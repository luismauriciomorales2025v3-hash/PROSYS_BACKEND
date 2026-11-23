from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, func
from sqlalchemy.orm import relationship

from app.database import Base


class Auditoria(Base):
    __tablename__ = "auditoria"

    # Columnas
    id_auditoria = Column(Integer, primary_key=True)
    fecha = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    accion = Column(String(20), nullable=False)
    detalle = Column(String(255), nullable=True)

    # Llaves foráneas
    id_admin = Column(Integer, ForeignKey("usuario.id_usuario"), nullable=False)
    id_usuario_afectado = Column(Integer, ForeignKey("usuario.id_usuario"), nullable=False)

    # Navegación entre tablas relacionadas
    admin = relationship("Usuario", foreign_keys=[id_admin])
    usuario_afectado = relationship("Usuario", foreign_keys=[id_usuario_afectado])
