from sqlalchemy.orm import relationship
from sqlalchemy import Column, Integer, String

from app.database import Base


class Especialista(Base):
    __tablename__ = "especialista"

    id_especialista = Column(Integer, primary_key=True)
    nombres = Column(String(50), nullable=True)
    apellidos = Column(String(50), nullable=True)
    colegiatura = Column(String(20), nullable=True)
    num_dni = Column(String(8), nullable=True)
    celular = Column(String(9), nullable=True)

   
    """Lllaves Foraneas"""


    """Navegación entre tablas relacionadas"""


    signos_vitales = relationship("Signos_Vitales", back_populates="especialista")





 



