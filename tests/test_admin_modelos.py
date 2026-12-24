import json
import os
import re
import unittest
from unittest.mock import patch

os.environ.setdefault("DATABASE_URL", "sqlite://")
os.environ.setdefault("SECRET_KEY", "test-secret-key-prosys-solo-pruebas")

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@compiles(JSONB, "sqlite")
def _compilar_jsonb_en_sqlite(type_, compiler, **kw):
    return "JSON"


import app.models  # noqa: F401
from app.core.security import cifrar_password, crear_token
from app.database import Base, get_db
from app.main import app
from app.models.consulta import Consulta
from app.models.rol import Rol
from app.models.usuario import Usuario
from app.models.usuario_rol import UsuarioRol
from app.routers.admin_modelos import _calcular_metadata_archivo_pkl
from app.services.inferencia_bayesiana import cargar_modelo, inferir_enfermedad


CLAVES_ESPERADAS = [
    "neumonia",
    "insuficiencia_respiratoria",
    "epoc",
    "asma",
]


class AdminModelosTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        cls.TestingSessionLocal = sessionmaker(
            autocommit=False,
            autoflush=False,
            bind=cls.engine,
        )

    @classmethod
    def tearDownClass(cls):
        cls.engine.dispose()

    def setUp(self):
        Base.metadata.drop_all(bind=self.engine)
        Base.metadata.create_all(bind=self.engine)

        def override_get_db():
            db = self.TestingSessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)

        db = self.TestingSessionLocal()
        try:
            rol_admin = Rol(id_rol=1, nombre="admin", descripcion="Administrador")
            rol_esp = Rol(id_rol=2, nombre="especialista", descripcion="Especialista")
            db.add_all([rol_admin, rol_esp])

            self.admin = Usuario(
                email="admin@prosys.pe",
                password_hash=cifrar_password("AdminSegura123"),
                estado="aprobado",
            )
            self.especialista = Usuario(
                email="esp@prosys.pe",
                password_hash=cifrar_password("EspSegura123"),
                estado="aprobado",
            )
            db.add_all([self.admin, self.especialista])
            db.flush()

            db.add_all(
                [
                    UsuarioRol(id_usuario=self.admin.id_usuario, id_rol=1),
                    UsuarioRol(id_usuario=self.especialista.id_usuario, id_rol=2),
                ]
            )
            db.commit()
            db.refresh(self.admin)
            db.refresh(self.especialista)
        finally:
            db.close()

        self.headers_admin = {
            "Authorization": f"Bearer {crear_token(self.admin.id_usuario)}"
        }
        self.headers_esp = {
            "Authorization": f"Bearer {crear_token(self.especialista.id_usuario)}"
        }

    def tearDown(self):
        app.dependency_overrides.clear()

    def test_01_sin_jwt_retorna_401(self):
        self.assertEqual(self.client.get("/admin/modelos-probabilisticos").status_code, 401)
        self.assertEqual(
            self.client.get("/admin/modelos-probabilisticos/validacion").status_code, 401
        )
        self.assertEqual(
            self.client.get("/admin/modelos-probabilisticos/epoc").status_code, 401
        )
        self.assertEqual(
            self.client.get("/admin/modelos-probabilisticos/epoc/cpds/dx_epoc").status_code,
            401,
        )
        self.assertEqual(
            self.client.post(
                "/admin/modelos-probabilisticos/epoc/simular",
                json={"evidencias": {}},
            ).status_code,
            401,
        )

    def test_02_con_usuario_especialista_retorna_403(self):
        self.assertEqual(
            self.client.get(
                "/admin/modelos-probabilisticos", headers=self.headers_esp
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.get(
                "/admin/modelos-probabilisticos/validacion", headers=self.headers_esp
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.get(
                "/admin/modelos-probabilisticos/neumonia", headers=self.headers_esp
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.post(
                "/admin/modelos-probabilisticos/neumonia/simular",
                json={"evidencias": {"tos_cat": "SI"}},
                headers=self.headers_esp,
            ).status_code,
            403,
        )

    def test_03_con_usuario_admin_retorna_200(self):
        resp = self.client.get("/admin/modelos-probabilisticos", headers=self.headers_admin)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(
            self.client.get(
                "/admin/modelos-probabilisticos/validacion", headers=self.headers_admin
            ).status_code,
            200,
        )

    def test_04_listado_devuelve_cuatro_modelos_esperados(self):
        resp = self.client.get("/admin/modelos-probabilisticos", headers=self.headers_admin)
        self.assertEqual(resp.status_code, 200)
        datos = resp.json()
        self.assertEqual(len(datos), 4)
        self.assertEqual([item["clave"] for item in datos], CLAVES_ESPERADAS)
        for item in datos:
            self.assertTrue(item["validado"])
            self.assertGreater(item["nodos"], 0)
            self.assertGreater(item["aristas"], 0)

    def test_05_estructura_devuelve_nodos_reales_de_pkl(self):
        for clave in CLAVES_ESPERADAS:
            modelo_real = cargar_modelo(clave)
            resp = self.client.get(
                f"/admin/modelos-probabilisticos/{clave}",
                headers=self.headers_admin,
            )
            self.assertEqual(resp.status_code, 200)
            detalle = resp.json()
            nodos_api = [n["id"] for n in detalle["nodos"]]
            self.assertEqual(set(nodos_api), {str(n) for n in modelo_real.nodes()})
            self.assertEqual(detalle["numero_nodos"], len(modelo_real.nodes()))
            self.assertEqual(detalle["numero_cpds"], len(modelo_real.get_cpds()))

    def test_06_estructura_devuelve_aristas_reales_de_pkl(self):
        for clave in CLAVES_ESPERADAS:
            modelo_real = cargar_modelo(clave)
            resp = self.client.get(
                f"/admin/modelos-probabilisticos/{clave}",
                headers=self.headers_admin,
            )
            self.assertEqual(resp.status_code, 200)
            detalle = resp.json()
            aristas_api = {(a["origen"], a["destino"]) for a in detalle["aristas"]}
            aristas_reales = {(str(u), str(v)) for u, v in modelo_real.edges()}
            self.assertEqual(aristas_api, aristas_reales)
            self.assertEqual(detalle["numero_aristas"], len(aristas_reales))

    def test_07_validacion_devuelve_check_model_true(self):
        resp = self.client.get(
            "/admin/modelos-probabilisticos/validacion",
            headers=self.headers_admin,
        )
        self.assertEqual(resp.status_code, 200)
        datos = resp.json()
        self.assertTrue(datos["todos_validos"])
        self.assertEqual(len(datos["modelos"]), 4)
        for item in datos["modelos"]:
            self.assertTrue(item["archivos_presentes"])
            self.assertTrue(item["json_legibles"])
            self.assertTrue(item["pkl_cargado"])
            self.assertTrue(item["check_model"])
            self.assertTrue(item["cpds_coinciden_con_nodos"])
            self.assertIsNone(item["detalle_error"])

    def test_08_modelo_inexistente_devuelve_404(self):
        resp = self.client.get(
            "/admin/modelos-probabilisticos/tuberculosis",
            headers=self.headers_admin,
        )
        self.assertEqual(resp.status_code, 404)

    def test_09_cpd_nodo_existente_devuelve_estados_y_dimensiones_reales(self):
        modelo_epoc = cargar_modelo("epoc")
        cpd_real = modelo_epoc.get_cpds("spo2_cat")

        resp = self.client.get(
            "/admin/modelos-probabilisticos/epoc/cpds/spo2_cat",
            headers=self.headers_admin,
        )
        self.assertEqual(resp.status_code, 200)
        datos = resp.json()
        self.assertEqual(datos["variable"], "spo2_cat")
        self.assertEqual(datos["orden_ejes"], [str(v) for v in cpd_real.variables])
        self.assertEqual(datos["dimensiones"], list(cpd_real.values.shape))
        self.assertEqual(
            datos["filas_estados"],
            [str(s) for s in cpd_real.state_names["spo2_cat"]],
        )
        self.assertEqual(len(datos["columnas_tabla"]), 2)
        for col in datos["columnas_tabla"]:
            self.assertAlmostEqual(sum(col["probabilidades"]), 1.0, places=4)

    def test_10_cpd_nodo_inexistente_devuelve_404(self):
        resp = self.client.get(
            "/admin/modelos-probabilisticos/epoc/cpds/nodo_inventado",
            headers=self.headers_admin,
        )
        self.assertEqual(resp.status_code, 404)

    def test_11_simulacion_consistente_con_inferir_enfermedad(self):
        evidencias = {
            "grupo_edad": "60+",
            "sexo_cat": "M",
            "disnea_cat": "SI",
            "tos_cat": "SI",
            "spo2_cat": "90-94",
            "ant_epoc": "SI",
            "variable_inexistente": "X",
        }
        esperado = inferir_enfermedad("epoc", evidencias)

        resp = self.client.post(
            "/admin/modelos-probabilisticos/epoc/simular",
            json={"evidencias": evidencias},
            headers=self.headers_admin,
        )
        self.assertEqual(resp.status_code, 200)
        datos = resp.json()
        self.assertEqual(datos["enfermedad"], "epoc")
        self.assertAlmostEqual(
            datos["probabilidad_presencia"],
            esperado["probabilidades"]["presencia"],
            places=6,
        )
        self.assertAlmostEqual(
            datos["probabilidad_ausencia"],
            esperado["probabilidades"]["ausencia"],
            places=6,
        )
        self.assertEqual(datos["umbral_experimental"], esperado["umbral_experimental"])
        self.assertEqual(
            datos["senal_probabilistica_positiva"],
            esperado["senal_probabilistica_positiva"],
        )
        self.assertEqual(datos["evidencias_utilizadas"], esperado["evidencias_utilizadas"])
        self.assertEqual(datos["evidencias_descartadas"], esperado["evidencias_descartadas"])
        self.assertIn("Simulación administrativa", datos["avisos_simulacion"])

    def test_12_simulacion_no_crea_registros_en_consulta(self):
        db = self.TestingSessionLocal()
        try:
            conteo_inicial = db.query(Consulta).count()
        finally:
            db.close()

        resp = self.client.post(
            "/admin/modelos-probabilisticos/neumonia/simular",
            json={"evidencias": {"fiebre_cat": "SI", "tos_cat": "SI"}},
            headers=self.headers_admin,
        )
        self.assertEqual(resp.status_code, 200)

        db = self.TestingSessionLocal()
        try:
            conteo_final = db.query(Consulta).count()
        finally:
            db.close()

        self.assertEqual(conteo_inicial, 0)
        self.assertEqual(conteo_final, 0)

    def test_13_hash_sha256_presente_y_estable_con_cache(self):
        _calcular_metadata_archivo_pkl.cache_clear()

        resp_1 = self.client.get(
            "/admin/modelos-probabilisticos/asma",
            headers=self.headers_admin,
        )
        self.assertEqual(resp_1.status_code, 200)
        sha_1 = resp_1.json()["archivo_pkl"]["sha256"]
        self.assertRegex(sha_1, r"^[0-9a-f]{64}$")

        hits_antes = _calcular_metadata_archivo_pkl.cache_info().hits

        resp_2 = self.client.get(
            "/admin/modelos-probabilisticos/asma",
            headers=self.headers_admin,
        )
        self.assertEqual(resp_2.status_code, 200)
        sha_2 = resp_2.json()["archivo_pkl"]["sha256"]
        self.assertEqual(sha_1, sha_2)
        self.assertGreater(
            _calcular_metadata_archivo_pkl.cache_info().hits, hits_antes
        )

    def test_14_no_expone_rutas_absolutas_ni_secretos(self):
        respuestas = [
            self.client.get("/admin/modelos-probabilisticos", headers=self.headers_admin).json(),
            self.client.get(
                "/admin/modelos-probabilisticos/validacion", headers=self.headers_admin
            ).json(),
            self.client.get(
                "/admin/modelos-probabilisticos/neumonia", headers=self.headers_admin
            ).json(),
        ]
        texto = json.dumps(respuestas, ensure_ascii=False)
        self.assertNotIn("Users\\", texto)
        self.assertNotIn("Users/", texto)
        self.assertNotIn("C:\\", texto)
        self.assertNotIn("DATABASE_URL", texto)
        self.assertNotIn("SECRET_KEY", texto)
        self.assertIsNone(re.search(r"[A-Za-z]:\\\\", texto))

    def test_15_error_controlado_si_falta_pkl_sin_exponer_ruta_fisica(self):
        ruta_secreta = "C:\\Users\\demo_user\\Projects\\prosys_backend\\app\\modelos_bayesianos\\epoc\\modelo_epoc_v1.pkl"
        with patch(
            "app.routers.admin_modelos.cargar_modelo",
            side_effect=FileNotFoundError(f"No se encontró el archivo del modelo en: {ruta_secreta}"),
        ):
            resp = self.client.get(
                "/admin/modelos-probabilisticos/epoc",
                headers=self.headers_admin,
            )

        self.assertEqual(resp.status_code, 503)
        cuerpo = resp.text
        self.assertNotIn("C:\\", cuerpo)
        self.assertNotIn("demo_user", cuerpo)
        self.assertIn("epoc", cuerpo)


if __name__ == "__main__":
    unittest.main()
