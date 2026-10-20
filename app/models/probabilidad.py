from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Integer,
    Text,
    UniqueConstraint,
    func,
)

from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship

from app.database import Base


class Probabilidad(Base):
    __tablename__ = "probabilidad"

    __table_args__ = (
        UniqueConstraint(
            "id_nodo_red",
            name=(
                "uq_probabilidad_"
                "id_nodo_red"
            ),
        ),
    )

    id_cpt = Column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    matriz_probabilidad = Column(
        Text,
        nullable=False,
    )

    id_nodo_red = Column(
        Integer,
        ForeignKey(
            "nodo_red.id_nodo_red",
            ondelete="CASCADE",
        ),
        nullable=False,
    )

    definicion_cpt = Column(
        JSONB,
        nullable=True,
    )

    fecha_registro = Column(
        DateTime,
        nullable=False,
        server_default=func.now(),
    )

    fecha_actualizacion = Column(
        DateTime,
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    nodo = relationship(
        "NodoRed",
        back_populates="probabilidades",
    )