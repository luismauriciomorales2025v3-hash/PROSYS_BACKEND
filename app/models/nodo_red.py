from sqlalchemy import Column, Integer, String, ForeignKey
from sqlalchemy.orm import relationship

from app.database import Base


class NodoRed(Base):
    __tablename__ = "nodo_red"

    # Columnas
    id_nodo_red = Column(Integer, primary_key=True)
    tipo_origen = Column(String(40), nullable=False)

    # Llaves foráneas
    id_concepto = Column(Integer, ForeignKey("diccionario_clinico.id_concepto"), nullable=False)

    # Navegación entre tablas relacionadas
    concepto = relationship("DiccionarioClinico", back_populates="nodos")
    probabilidades = relationship("Probabilidad", back_populates="nodo")

    # Dos FK hacia nodo_red en relacion_red: se indica cuál usar en cada una
    relaciones_como_padre = relationship(
        "RelacionRed",
        foreign_keys="RelacionRed.id_nodo_padre",
        back_populates="nodo_padre",
    )
    relaciones_como_hijo = relationship(
        "RelacionRed",
        foreign_keys="RelacionRed.id_nodo_hijo",
        back_populates="nodo_hijo",
    )