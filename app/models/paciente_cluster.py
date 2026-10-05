from sqlalchemy import Column, Integer, Date, ForeignKey
from sqlalchemy.orm import relationship

from app.database import Base


class PacienteCluster(Base):
    __tablename__ = "paciente_cluster"

    # Columnas
    id_asignacion = Column(Integer, primary_key=True)
    fecha_asignacion = Column(Date, nullable=False)

    # Llaves foráneas
    id_cluster = Column(Integer, ForeignKey("cluster_perfil.id_cluster"), nullable=False)
    id_paciente = Column(Integer, ForeignKey("paciente.id_paciente"), nullable=False)

    # Navegación entre tablas relacionadas
    cluster = relationship("ClusterPerfil", back_populates="asignaciones")
    paciente = relationship("Paciente", back_populates="asignaciones_cluster")