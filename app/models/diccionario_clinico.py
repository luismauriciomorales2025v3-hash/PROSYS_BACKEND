from sqlalchemy import (
    Column,
    Integer,
    String,
    UniqueConstraint,
)

from sqlalchemy.orm import relationship

from app.database import Base


class DiccionarioClinico(Base):
    __tablename__ = "diccionario_clinico"

    __table_args__ = (
        UniqueConstraint(
            "categoria",
            "nombre",
            name=(
                "uq_diccionario_clinico_"
                "categoria_nombre"
            ),
        ),
    )

    id_concepto = Column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    categoria = Column(
        String(40),
        nullable=False,
    )

    nombre = Column(
        String(300),
        nullable=False,
    )

    detalles = relationship(
        "DetalleConsulta",
        back_populates="concepto",
    )

    antecedentes = relationship(
        "PacienteAntecedente",
        back_populates="concepto",
    )

    nodos = relationship(
        "NodoRed",
        back_populates="concepto",
    )