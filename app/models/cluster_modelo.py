"""Instantánea persistente del modelo de clustering vigente."""

from sqlalchemy import JSON, Column, DateTime, Integer
from sqlalchemy.dialects.postgresql import JSONB

from app.database import Base


class ClusterModelo(Base):
    __tablename__ = "cluster_modelo"

    id_modelo = Column(Integer, primary_key=True, autoincrement=True)
    fecha_entrenamiento = Column(DateTime, nullable=False, unique=True)
    pacientes_entrenamiento = Column(Integer, nullable=False)
    payload = Column(JSON().with_variant(JSONB, "postgresql"), nullable=False)
