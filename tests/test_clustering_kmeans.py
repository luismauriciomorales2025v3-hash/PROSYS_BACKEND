"""Pruebas sintéticas del preprocesamiento y la vigencia del clustering."""

import os
import unittest
from datetime import datetime
from types import SimpleNamespace

import numpy as np
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

os.environ["DATABASE_URL"] = "sqlite://"

from app.services import clustering_kmeans as clustering  # noqa: E402


def datos_sinteticos(n: int = 10) -> clustering.DatosClustering:
    return clustering.DatosClustering(
        ids=list(range(1, n + 1)),
        edad=np.linspace(20, 65, n),
        sexo=np.array([0.0, 1.0] * (n // 2)),
        signos=np.column_stack((
            np.linspace(90, 99, n),
            np.linspace(16, 28, n),
            np.linspace(36, 39, n),
        )),
        sintomas=np.array([[1.0] if i < n // 2 else [np.nan] for i in range(n)]),
        antecedentes=np.zeros((n, 1)),
        nombres_sintomas=["tos"],
        nombres_antecedentes=["asma"],
        ids_sintomas=[101],
        ids_antecedentes=[201],
    )


class PruebasClustering(unittest.TestCase):
    def test_cargar_datos_distingue_ausente_y_no_evaluado(self):
        from app.models import (
            Consulta, DetalleConsulta, DiccionarioClinico, Paciente,
            PacienteAntecedente, SignosVitales,
        )

        class ConsultaFalsa:
            def __init__(self, filas):
                self.filas = filas

            def order_by(self, *args):
                return self

            def all(self):
                return self.filas

        class BaseFalsa:
            def __init__(self, filas):
                self.filas = filas

            def query(self, modelo):
                return ConsultaFalsa(self.filas[modelo])

        filas = {
            Paciente: [
                SimpleNamespace(id_paciente=1, fecha_nacim=None, sexo="M"),
                SimpleNamespace(id_paciente=2, fecha_nacim=None, sexo="F"),
                SimpleNamespace(id_paciente=3, fecha_nacim=None, sexo="F"),
            ],
            SignosVitales: [SimpleNamespace(
                id_paciente=3, id_consulta=None, fecha_toma=None, saturacion_o2=97,
                frec_respiratoria=18, temperatura=37,
            ), SimpleNamespace(
                id_paciente=1, id_consulta=10, fecha_toma=None, saturacion_o2=90,
                frec_respiratoria=30, temperatura=39,
            ), SimpleNamespace(
                id_paciente=1, id_consulta=11, fecha_toma=None, saturacion_o2=98,
                frec_respiratoria=18, temperatura=37,
            )],
            Consulta: [
                SimpleNamespace(id_paciente=1, id_consulta=10, fecha_hora=datetime(2026, 1, 1)),
                SimpleNamespace(id_paciente=1, id_consulta=11, fecha_hora=datetime(2026, 2, 1)),
                SimpleNamespace(id_paciente=2, id_consulta=12, fecha_hora=datetime(2026, 2, 1)),
            ],
            DiccionarioClinico: [
                SimpleNamespace(id_concepto=101, categoria="Síntoma", nombre="Tos"),
                SimpleNamespace(
                    id_concepto=201, categoria="ANTECEDENTE_RESPIRATORIO",
                    nombre="Antecedente de asma",
                ),
            ],
            DetalleConsulta: [
                SimpleNamespace(id_consulta=11, id_concepto=101, presente=True),
                SimpleNamespace(id_consulta=12, id_concepto=101, presente=False),
            ],
            PacienteAntecedente: [
                SimpleNamespace(id_pac_ant=1, id_paciente=1, id_concepto=201, id_consulta=10, estado="SI"),
                SimpleNamespace(id_pac_ant=2, id_paciente=1, id_concepto=201, id_consulta=11, estado="NO"),
                SimpleNamespace(id_pac_ant=3, id_paciente=2, id_concepto=201, id_consulta=12, estado="SI"),
            ],
        }
        datos = clustering.cargar_datos(BaseFalsa(filas))
        np.testing.assert_array_equal(datos.sexo, [1.0, 0.0, 0.0])
        self.assertEqual(datos.sintomas[0, 0], 1.0)
        self.assertEqual(datos.sintomas[1, 0], 0.0)
        self.assertTrue(np.isnan(datos.sintomas[2, 0]))
        self.assertEqual(datos.antecedentes[0, 0], 0.0)
        self.assertEqual(datos.antecedentes[1, 0], 1.0)
        self.assertEqual(datos.signos[0, 0], 98.0)
        self.assertTrue(np.isnan(datos.antecedentes[2, 0]))

        filas[DiccionarioClinico] = filas[DiccionarioClinico][1:]
        datos_sin_sintomas = clustering.cargar_datos(BaseFalsa(filas))
        self.assertEqual(datos_sin_sintomas.sintomas.shape, (3, 0))

    def test_sexo_y_sintomas_no_evaluados(self):
        self.assertEqual(clustering._codificar_sexo("F"), 0.0)
        self.assertEqual(clustering._codificar_sexo("M"), 1.0)
        self.assertTrue(np.isnan(clustering._codificar_sexo(None)))
        self.assertTrue(np.isnan(clustering._distancia_jaccard(
            np.array([[np.nan]]), np.array([[1.0]]),
        )[0, 0]))
        self.assertEqual(clustering._distancia_jaccard(
            np.array([[0.0]]), np.array([[1.0]]),
        )[0, 0], 1.0)

    def test_rangos_del_entrenamiento_se_reutilizan(self):
        datos = datos_sinteticos()
        rangos = clustering.ajustar_rangos(datos)
        nuevo = clustering._datos_paciente_nuevo({
            "edad": 80,
            "sexo": "M",
            "saturacion_o2": 95,
            "frec_respiratoria": 20,
            "temperatura": 37,
            "sintomas": {"101": None},
        }, datos)
        self.assertEqual(rangos["edad"], 45.0)
        self.assertTrue(np.isnan(nuevo.sintomas[0, 0]))
        distancia = clustering.distancia_gower(nuevo, datos, rangos)
        self.assertEqual(distancia.shape, (1, 10))
        self.assertTrue(np.all((distancia >= 0) & (distancia <= 1)))
        self.assertAlmostEqual(
            clustering._distancia_bloque_numerico(
                [np.array([70.0])], [False], [rangos["edad"]],
                [np.array([65.0])],
            )[0, 0],
            5.0 / 45.0,
        )

    def test_minimo_de_pacientes(self):
        with self.assertRaisesRegex(ValueError, "10 pacientes"):
            clustering.elegir_k(np.zeros((9, 9)))

    def test_persistencia_y_asignacion_vigente(self):
        from app.models import ClusterModelo, ClusterPerfil

        engine = create_engine("sqlite:///:memory:")
        with engine.begin() as conexion:
            conexion.execute(text("""
                CREATE TABLE cluster_modelo (
                    id_modelo INTEGER PRIMARY KEY AUTOINCREMENT,
                    fecha_entrenamiento DATETIME NOT NULL UNIQUE,
                    pacientes_entrenamiento INTEGER NOT NULL,
                    payload JSON NOT NULL
                )
            """))
            conexion.execute(text("""
                CREATE TABLE cluster_perfil (
                    id_cluster INTEGER PRIMARY KEY AUTOINCREMENT,
                    nombre_perfil VARCHAR(60) NOT NULL,
                    fecha_actualizacion DATETIME NOT NULL,
                    id_paciente_medoid INTEGER NOT NULL
                )
            """))
            conexion.execute(text("""
                CREATE TABLE paciente_cluster (
                    id_asignacion INTEGER PRIMARY KEY AUTOINCREMENT,
                    fecha_asignacion DATE NOT NULL,
                    id_cluster INTEGER NOT NULL,
                    id_paciente INTEGER NOT NULL
                )
            """))
            conexion.execute(text("""
                CREATE TABLE consulta (
                    id_consulta INTEGER PRIMARY KEY,
                    id_paciente INTEGER NOT NULL,
                    fecha_hora DATETIME,
                    diagnostico_principal VARCHAR(80)
                )
            """))
            conexion.execute(
                text("""
                    INSERT INTO consulta (
                        id_consulta, id_paciente, fecha_hora, diagnostico_principal
                    ) VALUES (:id, :paciente, :fecha, :diagnostico)
                """),
                [
                    {
                        "id": i,
                        "paciente": i,
                        "fecha": "2026-01-01 10:00:00",
                        "diagnostico": "asma",
                    }
                    for i in range(1, 11)
                ] + [
                    {
                        "id": 11,
                        "paciente": 1,
                        "fecha": "2026-02-01 10:00:00",
                        "diagnostico": "neumonia",
                    },
                    {
                        "id": 12,
                        "paciente": 2,
                        "fecha": "2026-02-01 10:00:00",
                        "diagnostico": "sin_conclusion",
                    },
                ],
            )

        datos = datos_sinteticos()
        rangos = clustering.ajustar_rangos(datos)
        with Session(engine) as db:
                etiquetas = np.array([0] * 5 + [1] * 5)
                clustering.guardar_resultados(db, datos, [0, 5], etiquetas, rangos)
                primero = clustering.obtener_asignacion_vigente(db, 1)
                self.assertIsNotNone(primero)
                self.assertEqual(db.query(ClusterModelo).first().payload["rangos"], rangos)

                clustering.guardar_resultados(db, datos, [1, 6], 1 - etiquetas, rangos)
                vigente = clustering.obtener_asignacion_vigente(db, 1)
                self.assertNotEqual(primero.id_cluster, vigente.id_cluster)
                self.assertEqual(
                    db.query(ClusterPerfil).count(), 4,
                )
                frecuentes, total = clustering._diagnosticos_frecuentes(db, vigente.id_cluster)
                self.assertEqual(total, 4)
                self.assertEqual(
                    {fila["diagnostico"]: fila["pacientes"] for fila in frecuentes},
                    {"asma": 3, "neumonia": 1},
                )
                resultado = clustering.clasificar_paciente(db, {
                    "edad": 25,
                    "sexo": "F",
                    "saturacion_o2": 92,
                    "frec_respiratoria": 18,
                    "temperatura": 37,
                    "sintomas": {101: True},
                    "antecedentes": {},
                })
                self.assertIn(resultado["id_cluster"], clustering._modelo_vigente(db)["ids_cluster"])
                self.assertEqual(resultado["tamano_cluster"], 5)
                self.assertGreater(resultado["pacientes_con_diagnostico"], 0)


if __name__ == "__main__":
    unittest.main()
