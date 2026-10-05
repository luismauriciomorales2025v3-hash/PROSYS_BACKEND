from sqlalchemy import Column, Integer, String, DateTime, ForeignKey
from sqlalchemy.orm import relationship

from app.database import Base


class ClusterPerfil(Base):
    __tablename__ = "cluster_perfil"

    # Columnas
    id_cluster = Column(Integer, primary_key=True)
    nombre_perfil = Column(String(60), nullable=False)
    fecha_actualizacion = Column(DateTime, nullable=False)

    # Llaves foráneas
    id_paciente_medoid = Column(Integer, ForeignKey("paciente.id_paciente"), nullable=False)

    # Navegación entre tablas relacionadas
    paciente_medoid = relationship("Paciente", back_populates="clusters_medoid")
    asignaciones = relationship("PacienteCluster", back_populates="cluster")