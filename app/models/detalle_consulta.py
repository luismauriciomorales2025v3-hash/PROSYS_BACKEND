from sqlalchemy import Column, Integer, Boolean, ForeignKey
from sqlalchemy.orm import relationship

from app.database import Base


class DetalleConsulta(Base):
    __tablename__ = "detalle_consulta"

    # Columnas
    id_detalle = Column(Integer, primary_key=True)
    presente = Column(Boolean, nullable=False)

    # Llaves foráneas
    id_consulta = Column(Integer, ForeignKey("consulta.id_consulta"), nullable=False)
    id_concepto = Column(Integer, ForeignKey("diccionario_clinico.id_concepto"), nullable=False)

    # Navegación entre tablas relacionadas
    consulta = relationship("Consulta", back_populates="detalles")
    concepto = relationship("DiccionarioClinico", back_populates="detalles")