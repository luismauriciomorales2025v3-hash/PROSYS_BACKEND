from sqlalchemy import (
    Column,
    Date,
    ForeignKey,
    Integer,
    String,
)
from sqlalchemy.orm import relationship

from app.database import Base


class Paciente(Base):
    __tablename__ = "paciente"

    id_paciente = Column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    nombres = Column(
        String(50),
        nullable=False,
    )

    apellidos = Column(
        String(50),
        nullable=False,
    )

    num_dni = Column(
        String(8),
        nullable=False,
        unique=True,
        index=True,
    )

    sexo = Column(
        String(1),
        nullable=False,
    )

    celular = Column(
        String(9),
        nullable=True,
    )

    fecha_nacim = Column(
        Date,
        nullable=False,
    )

    id_usuario = Column(
        Integer,
        ForeignKey("usuario.id_usuario"),
        nullable=False,
        index=True,
    )

    signos_vitales = relationship(
        "SignosVitales",
        back_populates="paciente",
    )

    consultas = relationship(
        "Consulta",
        back_populates="paciente",
    )

    antecedentes = relationship(
        "PacienteAntecedente",
        back_populates="paciente",
    )

    asignaciones_cluster = relationship(
        "PacienteCluster",
        back_populates="paciente",
    )

    clusters_medoid = relationship(
        "ClusterPerfil",
        back_populates="paciente_medoid",
    )