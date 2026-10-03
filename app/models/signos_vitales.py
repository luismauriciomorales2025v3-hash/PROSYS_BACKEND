
from sqlalchemy import Column, Date, ForeignKey, Integer, Numeric
from sqlalchemy.orm import relationship
from app.database import Base


class Signos_Vitales(Base):

    __tablename__  = "signos_vitales"
    id_signos = Column(Integer, primary_key=True, index=True)
    fecha_toma = Column(Date, nullable=False)
    saturacion_o2 = Column(Numeric(6,2), nullable=False)
    frec_respiratoria = Column(Integer, nullable=True)
    temperatura = Column(Numeric(6,0), nullable=True)

    """Llaves Foraneas"""
    id_paciente = Column(Integer, ForeignKey("paciente.id_paciente"), nullable=False)
    id_especialista = Column(Integer, ForeignKey("especialista.id_especialista"), nullable=False)

    """Navegación entre tablas relacionadas"""
    paciente = relationship("Paciente", back_populates="signos_vitales")
    especialista = relationship("Especialista", back_populates="signos_vitales")



    

    
