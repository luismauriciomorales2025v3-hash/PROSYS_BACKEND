from pydantic import BaseModel, ConfigDict
from datetime import datetime


class ClusterPerfilBase(BaseModel):

    nombre_perfil: str
    fecha_actualizacion: datetime
    id_paciente_medoid: int


# POST
class ClusterPerfilCreate(ClusterPerfilBase):
    pass


# GET
class ClusterPerfilResponse(ClusterPerfilBase):

    id_cluster: int

    model_config = ConfigDict(from_attributes=True)