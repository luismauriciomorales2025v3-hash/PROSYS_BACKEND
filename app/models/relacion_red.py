from sqlalchemy import (
    Column,
    ForeignKey,
    Integer,
    UniqueConstraint,
)

from sqlalchemy.orm import relationship

from app.database import Base


class RelacionRed(Base):
    __tablename__ = "relacion_red"

    __table_args__ = (
        UniqueConstraint(
            "id_nodo_padre",
            "id_nodo_hijo",
            name=(
                "uq_relacion_red_"
                "padre_hijo"
            ),
        ),
    )

    id_relacion = Column(
        "id_realacionrd",
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    id_nodo_padre = Column(
        Integer,
        ForeignKey(
            "nodo_red.id_nodo_red",
            ondelete="CASCADE",
        ),
        nullable=False,
    )

    id_nodo_hijo = Column(
        Integer,
        ForeignKey(
            "nodo_red.id_nodo_red",
            ondelete="CASCADE",
        ),
        nullable=False,
    )

    nodo_padre = relationship(
        "NodoRed",
        foreign_keys=[
            id_nodo_padre
        ],
        back_populates=(
            "relaciones_como_padre"
        ),
    )

    nodo_hijo = relationship(
        "NodoRed",
        foreign_keys=[
            id_nodo_hijo
        ],
        back_populates=(
            "relaciones_como_hijo"
        ),
    )