import json
import os
import unittest
from pathlib import Path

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
from app.models.detalle_consulta import DetalleConsulta
from app.models.rol import Rol
from app.models.usuario import Usuario
from app.models.usuario_rol import UsuarioRol
from app.services.arquitectura_modelos_bayesianos import (
    RUTA_MODELOS_PREDETERMINADA,
    RUTA_RAIZ_BACKEND,
    calcular_sha256_archivo,
)
from app.services.generador_datos_sinteticos_respiratorios import (
    ESPECIFICACIONES_MODELOS_SINTETICOS,
    MODELOS_SINTETICOS_DOCE,
    RUTA_DATASETS_SINTETICOS_DEFECTO,
    RUTA_MODELOS_SINTETICOS_DEFECTO,
)
from app.services.inferencia_bayesiana import cargar_modelo
from app.services.inferencia_epidemiologica import (
    ESTADO_MODULO_EPIDEMIOLOGICO,
    MODELOS_CLINICOS_ADMITIDOS,
)
from app.services.inferencia_sintetica import obtener_modelo_bn_sintetico


SHA256_CLINICOS_ESPERADOS = {
    "asma": "111fa343f25997c63e1a39c8b791cf3cd01839fc4abaee01958dded1c715feb1",
    "epoc": "f4d74ace679514a12253b4c523d1ac7a21ce68a7761c409076c6c855d181bfaa",
    "insuficiencia_respiratoria": "b19033dda3262f6553e98a8fe90ffc4a8235f89ce1d962d9d6a5548517d57c17",
    "neumonia": "12dc0d10b5e695602f569f54780f097d724a39d19ac6f5fc8061497c8adbafd0",
}


class TestLimpiezaModelosObsoletos(unittest.TestCase):
    """Verifica la arquitectura limpia de exactamente 16 modelos (4 clínicos + 12 sintéticos)."""

    @classmethod
    def setUpClass(cls) -> None:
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
        Base.metadata.create_all(bind=cls.engine)

        with cls.TestingSessionLocal() as db:
            db.add_all(
                [
                    Rol(id_rol=1, nombre="administrador", descripcion="Administrador"),
                    Rol(id_rol=2, nombre="especialista", descripcion="Especialista"),
                ]
            )
            admin = Usuario(
                email="adm_limpieza@prosys.pe",
                password_hash=cifrar_password("AdmLimpieza123!"),
                estado="aprobado",
            )
            esp = Usuario(
                email="esp_limpieza@prosys.pe",
                password_hash=cifrar_password("EspLimpieza123!"),
                estado="aprobado",
            )
            db.add_all([admin, esp])
            db.flush()
            db.add_all(
                [
                    UsuarioRol(id_usuario=admin.id_usuario, id_rol=1),
                    UsuarioRol(id_usuario=esp.id_usuario, id_rol=2),
                ]
            )
            db.commit()
            cls.headers_admin = {"Authorization": f"Bearer {crear_token(admin.id_usuario)}"}
            cls.headers_esp = {"Authorization": f"Bearer {crear_token(esp.id_usuario)}"}

    def setUp(self) -> None:
        def _override_db():
            db = self.TestingSessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = _override_db
        self.client = TestClient(app)

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_01_cuatro_modelos_clinicos_y_hashes_intactos(self) -> None:
        self.assertEqual(len(MODELOS_CLINICOS_ADMITIDOS), 4)
        for modelo_id, sha_esperado in SHA256_CLINICOS_ESPERADOS.items():
            carpeta = RUTA_MODELOS_PREDETERMINADA / modelo_id
            ruta_pkl = carpeta / f"modelo_{modelo_id}_v1.pkl"
            self.assertTrue(carpeta.is_dir(), f"Falta carpeta clínica {modelo_id}")
            self.assertTrue(ruta_pkl.is_file(), f"Falta PKL clínico {modelo_id}")
            for meta in ("configuracion.json", "metricas.json", "comparacion_umbrales.json"):
                self.assertTrue((carpeta / meta).is_file(), f"Falta {meta} en {modelo_id}")
            self.assertEqual(calcular_sha256_archivo(ruta_pkl), sha_esperado)
            bn = cargar_modelo(modelo_id)
            self.assertTrue(bn.check_model())

    def test_02_doce_modelos_sinteticos_y_datasets_conservados(self) -> None:
        self.assertEqual(len(MODELOS_SINTETICOS_DOCE), 12)
        for modelo_id in MODELOS_SINTETICOS_DOCE:
            carpeta = RUTA_MODELOS_SINTETICOS_DEFECTO / modelo_id
            ruta_pkl = carpeta / f"modelo_{modelo_id}_sintetico_v1.pkl"
            ruta_sha = carpeta / "sha256.txt"
            ruta_ficha = carpeta / "ficha_modelo.json"
            self.assertTrue(carpeta.is_dir(), f"Falta carpeta sintética {modelo_id}")
            self.assertTrue(ruta_pkl.is_file(), f"Falta PKL sintético {modelo_id}")
            self.assertTrue(ruta_sha.is_file(), f"Falta sha256.txt sintético {modelo_id}")
            self.assertTrue(ruta_ficha.is_file(), f"Falta ficha_modelo.json en {modelo_id}")

            sha_txt = ruta_sha.read_text(encoding="utf-8").strip().split()[0].lower()
            self.assertEqual(calcular_sha256_archivo(ruta_pkl), sha_txt)

            ficha = json.loads(ruta_ficha.read_text(encoding="utf-8"))
            self.assertEqual(ficha["estado"], "EXPERIMENTAL_EN_MEJORA")
            self.assertEqual(ficha["origen_datos"], "SINTETICO")
            self.assertFalse(ficha["uso_clinico"])
            self.assertTrue(ficha["solo_administrador"])
            self.assertTrue(ficha["permite_simulacion"])
            self.assertFalse(ficha["ranking_clinico"])
            self.assertFalse(ficha["validacion_clinica"])

            bn = obtener_modelo_bn_sintetico(modelo_id)
            self.assertTrue(bn.check_model())

            dataset = RUTA_DATASETS_SINTETICOS_DEFECTO / f"cohorte_sintetica_{modelo_id}_v1.csv.gz"
            if RUTA_DATASETS_SINTETICOS_DEFECTO.exists():
                self.assertTrue(dataset.is_file(), f"Falta dataset sintético conservado: {dataset.name}")

    def test_03_carpetas_obsoletas_eliminadas_y_cero_referencias_en_app(self) -> None:
        ruta_app = RUTA_RAIZ_BACKEND / "app"
        self.assertFalse((ruta_app / "modelos_bayesianos_epidemiologicos").exists())
        self.assertFalse((ruta_app / "modelos_bayesianos_experimentales").exists())

        patrones_prohibidos = (
            "modelos_bayesianos_epidemiologicos",
            "modelos_bayesianos_experimentales",
            "DisenoConceptualAdmin",
            "DICCIONARIO_VARIABLES_EPIDEMIOLOGICAS",
        )
        for archivo_py in ruta_app.rglob("*.py"):
            contenido = archivo_py.read_text(encoding="utf-8")
            for patron in patrones_prohibidos:
                self.assertNotIn(
                    patron,
                    contenido,
                    f"Referencia obsoleta {patron!r} encontrada en {archivo_py.relative_to(RUTA_RAIZ_BACKEND)}",
                )

    def test_04_informes_historicos_marcados_historico_no_operativo(self) -> None:
        ruta_susalud = RUTA_RAIZ_BACKEND / "reports" / "susalud"
        ruta_entreno = RUTA_RAIZ_BACKEND / "reports" / "entrenamiento_epidemiologico"
        self.assertTrue(ruta_susalud.is_dir())
        self.assertTrue(ruta_entreno.is_dir())

        for carpeta in (ruta_susalud, ruta_entreno):
            nota_path = carpeta / "HISTORICO_NO_OPERATIVO.md"
            self.assertTrue(nota_path.is_file())
            self.assertIn("HISTORICO_NO_OPERATIVO", nota_path.read_text(encoding="utf-8"))

        auditoria_md = (ruta_susalud / "informe_auditoria.md").read_text(encoding="utf-8")
        self.assertIn("HISTORICO_NO_OPERATIVO", auditoria_md)

        entreno_md = (ruta_entreno / "informe_entrenamiento_epidemiologico.md").read_text(encoding="utf-8")
        self.assertIn("HISTORICO_NO_OPERATIVO", entreno_md)

        viabilidad = json.loads((ruta_susalud / "viabilidad_modelos.json").read_text(encoding="utf-8"))
        self.assertEqual(viabilidad.get("estado_documental"), "HISTORICO_NO_OPERATIVO")

        resumen = json.loads(
            (ruta_entreno / "resumen_entrenamiento_epidemiologico.json").read_text(encoding="utf-8")
        )
        self.assertEqual(resumen.get("estado_documental"), "HISTORICO_NO_OPERATIVO")

    def test_05_catalogo_admin_16_modelos_y_endpoints_explorador_y_retiro_epi(self) -> None:
        r_cat = self.client.get("/admin/modelos-probabilisticos/catalogo", headers=self.headers_admin)
        self.assertEqual(r_cat.status_code, 200)
        catalogo = r_cat.json()
        self.assertEqual(len(catalogo), 16)
        self.assertEqual(len({m["clave"] for m in catalogo}), 16)

        clinicos = [m for m in catalogo if m["tipo_categoria"] == "clinico"]
        sinteticos = [m for m in catalogo if m["tipo_categoria"] == "sintetico_experimental"]
        self.assertEqual(len(clinicos), 4)
        self.assertEqual(len(sinteticos), 12)
        self.assertEqual({m["clave"] for m in clinicos}, set(MODELOS_CLINICOS_ADMITIDOS))
        self.assertEqual({m["clave"] for m in sinteticos}, set(MODELOS_SINTETICOS_DOCE))

        # Inspección completa en explorador administrativo para los 16 modelos
        for item in catalogo:
            tipo = item["tipo_categoria"]
            clave = item["clave"]
            r_det = self.client.get(
                f"/admin/modelos-probabilisticos/catalogo/{tipo}/{clave}",
                headers=self.headers_admin,
            )
            self.assertEqual(r_det.status_code, 200, f"Fallo detalle {tipo}/{clave}")
            det = r_det.json()
            self.assertTrue(det["permite_cpd"])
            self.assertTrue(det["permite_simulacion"])

        # CPD + simulación sobre muestra clínica y muestra sintética
        self.assertEqual(
            self.client.get(
                "/admin/modelos-probabilisticos/catalogo/clinico/neumonia/cpds/grupo_edad",
                headers=self.headers_admin,
            ).status_code,
            200,
        )
        self.assertEqual(
            self.client.post(
                "/admin/modelos-probabilisticos/catalogo/clinico/neumonia/simular",
                headers=self.headers_admin,
                json={"evidencias": {"grupo_edad": "65+", "disnea_cat": "SI"}},
            ).status_code,
            200,
        )

        pred_syn = ESPECIFICACIONES_MODELOS_SINTETICOS["bronquitis_aguda"]["predictores"][1]
        self.assertEqual(
            self.client.get(
                f"/admin/modelos-probabilisticos/catalogo/sintetico_experimental/bronquitis_aguda/cpds/{pred_syn}",
                headers=self.headers_admin,
            ).status_code,
            200,
        )
        self.assertEqual(
            self.client.post(
                "/admin/modelos-probabilisticos/catalogo/sintetico_experimental/bronquitis_aguda/simular",
                headers=self.headers_admin,
                json={"evidencias": {"grupo_edad": "60-74"}},
            ).status_code,
            200,
        )

        # Endpoints epidemiológicos heredados retirados con 410 Gone
        for metodo, ruta, payload in (
            ("GET", "/epidemiologia/modelos", None),
            ("GET", "/epidemiologia/modelos/bronquitis_aguda", None),
            ("POST", "/epidemiologia/inferir", {"grupo_edad": "30-44", "sexo": "F", "mes": "11"}),
        ):
            res = self.client.request(metodo, ruta, headers=self.headers_esp, json=payload)
            self.assertEqual(res.status_code, 410)
            self.assertIn(ESTADO_MODULO_EPIDEMIOLOGICO, res.json()["detail"])

    def test_06_evaluacion_ampliada_consulta_ejecuta_16_modelos_separados(self) -> None:
        r_eval = self.client.post(
            "/diagnostico/evaluacion-ampliada",
            headers=self.headers_esp,
            json={"evidencias": {"grupo_edad": "65+", "disnea_cat": "SI", "spo2_cat": "<=91"}},
        )
        self.assertEqual(r_eval.status_code, 200, r_eval.text)
        body = r_eval.json()
        self.assertEqual(body["cobertura"]["clinicos_ejecutados"], 4)
        self.assertEqual(body["cobertura"]["experimentales_ejecutados"], 12)
        self.assertEqual(body["cobertura"]["total_modelos_ejecutados"], 16)
        self.assertEqual(len(body["clinicos"]), 4)
        self.assertEqual(len(body["experimentales_en_mejora"]), 12)
        self.assertEqual(body["errores_modelos"], [])

        claves_cli = {el["enfermedad"] for el in body["clinicos"]}
        claves_exp = {el["modelo_id"] for el in body["experimentales_en_mejora"]}
        self.assertEqual(claves_cli, set(MODELOS_CLINICOS_ADMITIDOS))
        self.assertEqual(claves_exp, set(MODELOS_SINTETICOS_DOCE))
        self.assertTrue(claves_cli.isdisjoint(claves_exp))

        with self.TestingSessionLocal() as db:
            self.assertEqual(db.query(Consulta).count(), 0)
            self.assertEqual(db.query(DetalleConsulta).count(), 0)
