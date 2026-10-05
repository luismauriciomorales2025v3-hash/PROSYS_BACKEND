from sqlalchemy import Column, Integer, Text, ForeignKey
from sqlalchemy.orm import relationship

from app.database import Base


class Probabilidad(Base):
    __tablename__ = "probabilidad"

    # Columnas
    id_cpt = Column(Integer, primary_key=True)
    matriz_probabilidad = Column(Text, nullable=False)

    # Llaves foráneas
    id_nodo_red = Column(Integer, ForeignKey("nodo_red.id_nodo_red"), nullable=False)

    # Navegación entre tablas relacionadas
    nodo = relationship("NodoRed", back_populates="probabilidades")