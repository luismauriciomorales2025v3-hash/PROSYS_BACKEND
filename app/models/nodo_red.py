from sqlalchemy import (
    Column,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
)

from sqlalchemy.orm import relationship

from app.database import Base


class NodoRed(Base):
    __tablename__ = "nodo_red"

    __table_args__ = (
        UniqueConstraint(
            "id_modelo",
            "id_concepto",
            name="uq_nodo_red_modelo_concepto",
        ),
    )

    id_nodo_red = Column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    id_concepto = Column(
        Integer,
        ForeignKey(
            "diccionario_clinico.id_concepto",
        ),
        nullable=False,
    )

    tipo_origen = Column(
        String(40),
        nullable=False,
    )

    id_modelo = Column(
        Integer,
        ForeignKey(
            "modelo_bayesiano.id_modelo",
            onupdate="CASCADE",
            ondelete="CASCADE",
        ),
        nullable=False,
    )

    concepto = relationship(
        "DiccionarioClinico",
        back_populates="nodos",
    )

    modelo = relationship(
        "ModeloBayesiano",
        back_populates="nodos",
    )

    probabilidad = relationship(
        "Probabilidad",
        back_populates="nodo",
        cascade="all, delete-orphan",
        passive_deletes=True,
        uselist=False,
        single_parent=True,
    )

    relaciones_como_padre = relationship(
        "RelacionRed",
        foreign_keys=(
            "RelacionRed.id_nodo_padre"
        ),
        back_populates="nodo_padre",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    relaciones_como_hijo = relationship(
        "RelacionRed",
        foreign_keys=(
            "RelacionRed.id_nodo_hijo"
        ),
        back_populates="nodo_hijo",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )