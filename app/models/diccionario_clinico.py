from sqlalchemy import Column, Integer, String
from sqlalchemy.orm import relationship

from app.database import Base


class DiccionarioClinico(Base):
    __tablename__ = "diccionario_clinico"

    # Columnas
    id_concepto = Column(Integer, primary_key=True)
    categoria = Column(String(40), nullable=False)
    nombre = Column(String(300), nullable=False)

    # Llaves foráneas
    # (ninguna: esta tabla es el lado "uno")

    # Navegación entre tablas relacionadas
    detalles = relationship("DetalleConsulta", back_populates="concepto")
    antecedentes = relationship("PacienteAntecedente", back_populates="concepto")
    nodos = relationship("NodoRed", back_populates="concepto")