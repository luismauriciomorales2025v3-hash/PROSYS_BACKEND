"""Pruebas del flujo de consulta y asignación con datos totalmente sintéticos."""

import os
import unittest
from datetime import date, datetime
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session

os.environ["DATABASE_URL"] = "sqlite://"
os.environ["SECRET_KEY"] = "clave-local-para-pruebas-de-clustering"

from app.database import Base  # noqa: E402
from app.models import (  # noqa: E402
    ClusterModelo, ClusterPerfil, Consulta, DetalleConsulta, DiccionarioClinico, Especialista,
    Paciente, PacienteAntecedente, PacienteCluster, SignosVitales, Usuario,
)
from app.routers.consulta import crear_consulta_completa  # noqa: E402
from app.schemas.consulta import ConsultaCompletaRequest, DatosConsultaInput  # noqa: E402
from app.services import clustering_kmeans as clustering  # noqa: E402


TABLAS = (
    Usuario, Especialista, Paciente, Consulta, SignosVitales,
    DiccionarioClinico, DetalleConsulta, PacienteAntecedente,
    ClusterModelo, ClusterPerfil, PacienteCluster,
)


class PruebasFlujoClustering(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:")

        @event.listens_for(self.engine, "connect")
        def activar_fk(conexion, _):
            conexion.execute("PRAGMA foreign_keys=ON")

        Base.metadata.create_all(self.engine, tables=[modelo.__table__ for modelo in TABLAS])
        self.db = Session(self.engine)
        self.usuario = Usuario(id_usuario=1, email="casos@example.invalid", estado="aprobado")
        self.db.add(self.usuario)
        self.db.flush()
        self.db.add(Especialista(
            id_especialista=1, id_usuario=1, nombres="Prueba", apellidos="Sintetica",
            num_dni="99999999", celular="900000000",
        ))
        self.db.flush()

    def tearDown(self):
        self.db.close()
        self.engine.dispose()

    def agregar_caso(self, numero: int):
        perfil = numero % 2
        paciente = Paciente(
            nombres="Caso", apellidos="Sintetico", num_dni=f"{80000000 + numero:08d}",
            sexo="M" if perfil else "F", fecha_nacim=date(1980 if perfil else 2000, 1, 1),
            id_usuario=1,
        )
        self.db.add(paciente)
        self.db.flush()
        consulta = Consulta(
            id_paciente=paciente.id_paciente, id_especialista=1,
            fecha_hora=datetime(2026, 11, 1, 12, numero),
            diagnostico_principal="epoc" if perfil else "asma",
            diagnosticos_secundarios=[], evidencias_modelo={},
            resultado_probabilistico={}, datos_clinicos={},
        )
        self.db.add(consulta)
        self.db.flush()
        self.db.add(SignosVitales(
            id_paciente=paciente.id_paciente, id_especialista=1,
            id_consulta=consulta.id_consulta, fecha_toma=date(2026, 11, 1),
            saturacion_o2=90 if perfil else 97,
            frec_respiratoria=29 if perfil else 18,
            temperatura=38 if perfil else 37,
        ))
        self.db.flush()
        return paciente.id_paciente

    def test_consulta_guarda_sintoma_evaluado_ausente(self):
        paciente = Paciente(
            nombres="Caso", apellidos="Sintetico", num_dni="80000100",
            sexo="F", fecha_nacim=date(2000, 1, 1), id_usuario=1,
        )
        self.db.add(paciente)
        self.db.commit()
        solicitud = ConsultaCompletaRequest.model_validate({
            "id_paciente": paciente.id_paciente,
            "datos_consulta": {
                "signos_vitales": {"presion_sistolica": 120, "presion_diastolica": 80,
                                   "glucosa": 90, "temperatura": 37},
                "sintomas": [{"nombre": "Tos", "presente": False}],
            },
            "resultado_probabilistico": {"ranking_probabilistico": [], "resultados": {}},
            "conclusion_profesional": {
                "diagnostico_principal": "sin_conclusion", "concordancia": "insuficiente",
                "prioridad": "baja", "observaciones": "Caso sintetico de prueba.",
                "recomendaciones": "Continuar evaluacion de prueba.",
            },
        })
        crear_consulta_completa(solicitud, self.usuario, self.db)
        detalle = self.db.query(DetalleConsulta).one()
        self.assertFalse(detalle.presente)
        self.assertEqual(clustering.cargar_datos(self.db).sintomas[0, 0], 0)

    def test_asignacion_y_reentrenamiento_por_lote(self):
        ids = [self.agregar_caso(i) for i in range(10)]
        self.db.commit()
        with self.db.no_autoflush:
                primero = clustering.actualizar_clustering_tras_consulta(self.db, ids[-1])
                self.assertIsNotNone(primero)
                self.assertEqual(self.db.query(PacienteCluster).count(), 10)
                paciente = self.db.query(Paciente).filter(Paciente.id_paciente == ids[-1]).one()
                previo = clustering.previsualizar_cluster_desde_consulta(
                    self.db, paciente, DatosConsultaInput.model_validate({
                        "signos_vitales": {
                            "presion_sistolica": 120, "presion_diastolica": 80,
                            "glucosa": 90, "temperatura": 38,
                            "saturacion_o2": 90, "frecuencia_respiratoria": 29,
                        },
                    }),
                )
                self.assertEqual(self.db.query(PacienteCluster).count(), 10)
                miembros = self.db.query(PacienteCluster).filter(
                    PacienteCluster.id_cluster == previo["id_cluster"]
                ).count()
                esperado = miembros - int(
                    self.db.query(PacienteCluster).filter(
                        PacienteCluster.id_cluster == previo["id_cluster"],
                        PacienteCluster.id_paciente == paciente.id_paciente,
                    ).count() > 0
                )
                self.assertEqual(previo["tamano_cluster"], esperado)
                nuevo = self.agregar_caso(10)
                self.db.commit()
                clustering.actualizar_clustering_tras_consulta(self.db, nuevo)
                self.assertEqual(self.db.query(PacienteCluster).count(), 11)
                clustering.registrar_asignacion(self.db, nuevo)
                self.assertEqual(self.db.query(PacienteCluster).count(), 11)
                for numero in range(11, 30):
                    nuevo = self.agregar_caso(numero)
                    self.db.commit()
                    clustering.actualizar_clustering_tras_consulta(self.db, nuevo)
                self.assertEqual(len(clustering.cargar_datos(self.db).ids), 30)
                self.assertIsNotNone(clustering.obtener_perfil_paciente(self.db, nuevo))
                self.assertEqual(self.db.query(ClusterModelo).order_by(ClusterModelo.id_modelo.desc()).first().pacientes_entrenamiento, 30)
                self.assertEqual(self.db.query(PacienteCluster).count(), 60)
                with Session(self.engine) as otra_instancia:
                    self.assertEqual(
                        clustering._modelo_vigente(otra_instancia)["pacientes_entrenamiento"],
                        30,
                    )


if __name__ == "__main__":
    unittest.main()
