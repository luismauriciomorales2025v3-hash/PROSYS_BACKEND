from sqlalchemy import Boolean, Column, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from app.database import Base


class DetalleConsulta(Base):
    __tablename__ = "detalle_consulta"

    # Columnas
    id_detalle = Column(Integer, primary_key=True)
    presente = Column(Boolean, nullable=False)
    intensidad = Column(String(30), nullable=True)
    duracion_dias = Column(Integer, nullable=True)
    codigo_cie10 = Column(String(20), nullable=True)
    tipo_concepto = Column(String(40), nullable=True)
    observacion = Column(Text, nullable=True)

    # Llaves foráneas
    id_consulta = Column(Integer, ForeignKey("consulta.id_consulta"), nullable=False)
    id_concepto = Column(Integer, ForeignKey("diccionario_clinico.id_concepto"), nullable=False)

    # Navegación entre tablas relacionadas
    consulta = relationship("Consulta", back_populates="detalles")
    concepto = relationship("DiccionarioClinico", back_populates="detalles")