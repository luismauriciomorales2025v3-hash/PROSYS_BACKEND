from sqlalchemy import (
    CheckConstraint,
    Column,
    DateTime,
    Integer,
    Numeric,
    String,
    UniqueConstraint,
    func,
)

from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship

from app.database import Base


class ModeloBayesiano(Base):
    __tablename__ = "modelo_bayesiano"

    __table_args__ = (
        UniqueConstraint(
            "nombre",
            "version",
            name="uq_modelo_nombre_version",
        ),
        CheckConstraint(
            "estado IN "
            "('CANDIDATO', 'ACTIVO', "
            "'INACTIVO', 'DESCARTADO')",
            name="ck_modelo_estado",
        ),
    )

    id_modelo = Column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    nombre = Column(
        String(120),
        nullable=False,
    )

    enfermedad = Column(
        String(80),
        nullable=False,
        index=True,
    )

    version = Column(
        String(20),
        nullable=False,
    )

    objetivo = Column(
        String(120),
        nullable=False,
        index=True,
    )

    tipo_modelo = Column(
        String(80),
        nullable=False,
        default="DiscreteBayesianNetwork",
    )

    estructura = Column(
        String(80),
        nullable=False,
        default="Naive Bayes",
    )

    estimador = Column(
        String(80),
        nullable=True,
    )

    prior = Column(
        String(30),
        nullable=True,
    )

    equivalent_sample_size = Column(
        Integer,
        nullable=True,
    )

    semilla_utilizada = Column(
        Integer,
        nullable=True,
    )

    proporcion_prueba = Column(
        Numeric(6, 4),
        nullable=True,
    )

    casos_entrenamiento = Column(
        Integer,
        nullable=True,
    )

    casos_prueba = Column(
        Integer,
        nullable=True,
    )

    pacientes_entrenamiento = Column(
        Integer,
        nullable=True,
    )

    pacientes_prueba = Column(
        Integer,
        nullable=True,
    )

    positivos_entrenamiento = Column(
        Integer,
        nullable=True,
    )

    positivos_prueba = Column(
        Integer,
        nullable=True,
    )

    umbral_experimental = Column(
        Numeric(8, 6),
        nullable=True,
    )

    metricas = Column(
        JSONB,
        nullable=False,
        default=dict,
    )

    comparacion_umbrales = Column(
        JSONB,
        nullable=False,
        default=dict,
    )

    configuracion = Column(
        JSONB,
        nullable=False,
        default=dict,
    )

    estado = Column(
        String(30),
        nullable=False,
        default="CANDIDATO",
    )

    fecha_entrenamiento = Column(
        DateTime,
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

    nodos = relationship(
        "NodoRed",
        back_populates="modelo",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
