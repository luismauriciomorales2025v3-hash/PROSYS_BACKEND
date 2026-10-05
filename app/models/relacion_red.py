from sqlalchemy import Column, Integer, ForeignKey
from sqlalchemy.orm import relationship

from app.database import Base


class RelacionRed(Base):
    __tablename__ = "relacion_red"

    # Columnas
    # El atributo está bien escrito; la columna real en la BD tiene el typo
    id_relacion = Column("id_realacionrd", Integer, primary_key=True)

    # Llaves foráneas
    id_nodo_padre = Column(Integer, ForeignKey("nodo_red.id_nodo_red"), nullable=False)
    id_nodo_hijo = Column(Integer, ForeignKey("nodo_red.id_nodo_red"), nullable=False)

    # Navegación entre tablas relacionadas
    nodo_padre = relationship(
        "NodoRed",
        foreign_keys=[id_nodo_padre],
        back_populates="relaciones_como_padre",
    )
    nodo_hijo = relationship(
        "NodoRed",
        foreign_keys=[id_nodo_hijo],
        back_populates="relaciones_como_hijo",
    )