from pydantic import BaseModel, ConfigDict


class DetalleConsultaBase(BaseModel):

    presente: bool
    id_consulta: int
    id_concepto: int


# POST
class DetalleConsultaCreate(DetalleConsultaBase):
    pass


# GET
class DetalleConsultaResponse(DetalleConsultaBase):

    id_detalle: int

    model_config = ConfigDict(from_attributes=True)