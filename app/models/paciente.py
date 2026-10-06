from sqlalchemy import Column, ForeignKey, Integer, String, Boolean, Date
from sqlalchemy.orm import relationship

from app.database import Base


class Paciente(Base):
    __tablename__ = "paciente"

    # Columnas
    id_paciente = Column(Integer, primary_key=True)
    nombres = Column(String(50), nullable=True)
    apellidos = Column(String(50), nullable=True)
    num_dni = Column(String(8), nullable=True)
    sexo = Column(Boolean, nullable=True)
    celular = Column(String(9), nullable=True)
    fecha_nacim = Column(Date, nullable=True)

    # Llaves foráneas
    # (ninguna: esta tabla es el lado "uno")
    id_usuario = Column(Integer, ForeignKey("usuario.id_usuario"), unique=True)

    # Navegación entre tablas relacionadas
    signos_vitales = relationship("SignosVitales", back_populates="paciente")
    consultas = relationship("Consulta", back_populates="paciente")
    antecedentes = relationship("PacienteAntecedente", back_populates="paciente")
    asignaciones_cluster = relationship("PacienteCluster", back_populates="paciente")
    clusters_medoid = relationship("ClusterPerfil", back_populates="paciente_medoid")
