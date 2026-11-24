from datetime import date
import hashlib
import os
from pathlib import Path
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
from app.models.especialista import Especialista
from app.models.paciente import Paciente
from app.models.rol import Rol
from app.models.usuario import Usuario
from app.models.usuario_rol import UsuarioRol
from app.services.generador_datos_sinteticos_respiratorios import (
    ESPECIFICACIONES_MODELOS_SINTETICOS,
    MODELOS_SINTETICOS_DOCE,
)
from app.services.inferencia_bayesiana import obtener_ruta_archivo_modelo
from app.services.inferencia_sintetica import (
    ADVERTENCIA_ESPECIALISTA_EXPERIMENTAL,
    BANNER_SINTETICO_ADMIN,
    MENSAJE_INFORMACION_INSUFICIENTE,
    evaluar_modelo_sintetico_consulta,
)


CLAVES_CLINICAS = {
    "neumonia",
    "insuficiencia_respiratoria",
    "epoc",
    "asma",
}

SHA256_CLINICOS_ESPERADOS = {
    "asma": "111fa343f25997c63e1a39c8b791cf3cd01839fc4abaee01958dded1c715feb1",
    "epoc": "f4d74ace679514a12253b4c523d1ac7a21ce68a7761c409076c6c855d181bfaa",
    "insuficiencia_respiratoria": "b19033dda3262f6553e98a8fe90ffc4a8235f89ce1d962d9d6a5548517d57c17",
    "neumonia": "12dc0d10b5e695602f569f54780f097d724a39d19ac6f5fc8061497c8adbafd0",
}


class EvaluacionAmpliadaConsultaTestCase(unittest.TestCase):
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
                email="admin_amp@prosys.pe",
                password_hash=cifrar_password("AdminAmp123"),
                estado="aprobado",
            )
            self.esp_user = Usuario(
                email="esp_amp@prosys.pe",
                password_hash=cifrar_password("EspAmp123"),
                estado="aprobado",
            )
            db.add_all([self.admin, self.esp_user])
            db.flush()

            db.add_all(
                [
                    UsuarioRol(id_usuario=self.admin.id_usuario, id_rol=1),
                    UsuarioRol(id_usuario=self.esp_user.id_usuario, id_rol=2),
                ]
            )
            self.especialista = Especialista(
                nombres="Elena",
                apellidos="Vargas",
                colegiatura="CMP 7788",
                num_dni="77889900",
                celular="987654321",
                id_usuario=self.esp_user.id_usuario,
            )
            db.add(self.especialista)
            db.flush()

            self.paciente = Paciente(
                nombres="Mario",
                apellidos="Quispe",
                num_dni="12345678",
                fecha_nacim=date(1960, 5, 10),
                sexo="M",
                celular="912345678",
                id_usuario=self.esp_user.id_usuario,
            )
            db.add(self.paciente)
            db.commit()
            db.refresh(self.paciente)

            self.token_admin = crear_token(self.admin.id_usuario)
            self.token_esp = crear_token(self.esp_user.id_usuario)
        finally:
            db.close()

    def tearDown(self):
        app.dependency_overrides.clear()

    def _headers_esp(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token_esp}"}

    def _headers_admin(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token_admin}"}

    def _evidencias_clinicas_base(self) -> dict[str, str]:
        return {
            "grupo_edad": "65+",
            "sexo_cat": "M",
            "disnea_cat": "SI",
            "fiebre_cat": "SI",
            "dolor_toracico_cat": "NO",
            "hipoxia_motivo_cat": "SI",
            "temperatura_cat": "36.1-38.0",
            "rr_cat": ">=25",
            "spo2_cat": "<=91",
            "fc_cat": "91-110",
            "ant_neumonia": "NO",
            "ant_insuficiencia_respiratoria": "NO",
            "ant_epoc": "SI",
            "ant_asma": "NO",
        }

    def test_01_evaluacion_ampliada_ejecuta_16_modelos_separados(self):
        payload = {
            "evidencias": self._evidencias_clinicas_base(),
            "datos_basicos": {
                "edad": 64,
                "sexo": "M",
                "temperatura": 38.7,
                "saturacion_o2": 90,
                "frecuencia_respiratoria": 26,
                "frecuencia_cardiaca": 108,
            },
            "evidencias_ampliadas": {
                "tos_mayor_2_semanas_cat": {"estado": "valor_registrado", "valor": "SI"},
                "hemoptisis_cat": {"estado": "valor_registrado", "valor": "SI"},
                "fiebre_cat": {"estado": "valor_registrado", "valor": "SI"},
                "sudoracion_nocturna_cat": {"estado": "valor_registrado", "valor": "SI"},
                "perdida_peso_cat": {"estado": "valor_registrado", "valor": "SI"},
                "contacto_tuberculosis_cat": {"estado": "valor_registrado", "valor": "SI"},
                "inmunosupresion_cat": {"estado": "no_presente", "valor": None},
                "baciloscopia_cat": {"estado": "valor_registrado", "valor": "POSITIVA"},
                "genexpert_cat": {"estado": "valor_registrado", "valor": "DETECTADO"},
                "radiografia_tuberculosis_cat": {"estado": "valor_registrado", "valor": "SUGESTIVA_TB"},
            },
        }

        resp = self.client.post(
            "/diagnostico/evaluacion-ampliada",
            json=payload,
            headers=self._headers_esp(),
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()

        # 1, 2, 3: Cobertura exacta 4 + 12 = 16
        self.assertEqual(data["cobertura"]["clinicos_ejecutados"], 4)
        self.assertEqual(data["cobertura"]["experimentales_ejecutados"], 12)
        self.assertEqual(data["cobertura"]["total_modelos_ejecutados"], 16)
        self.assertEqual(data["advertencia_especialista"], ADVERTENCIA_ESPECIALISTA_EXPERIMENTAL)

        # 4, 5, 6: Ranking clínico conserva exclusivamente los 4 modelos clínicos
        self.assertEqual(len(data["clinicos"]), 4)
        self.assertEqual({c["enfermedad"] for c in data["clinicos"]}, CLAVES_CLINICAS)
        ranking_clinico = data["evaluacion_clinica"]["ranking_probabilistico"]
        self.assertEqual(len(ranking_clinico), 4)
        self.assertEqual({r["enfermedad"] for r in ranking_clinico}, CLAVES_CLINICAS)
        self.assertEqual(
            {e["modelo_id"] for e in data["experimentales_en_mejora"]},
            set(MODELOS_SINTETICOS_DOCE),
        )
        for item in data["experimentales_en_mejora"]:
            self.assertEqual(item["estado"], "EXPERIMENTAL_EN_MEJORA")
            self.assertNotIn("sha256", item)
            self.assertNotIn("version_generador", item)
            self.assertNotIn("metricas_sinteticas", item)

        # TB tiene 11/11 variables válidas -> 100% interpretable
        tb = next(
            e for e in data["experimentales_en_mejora"] if e["modelo_id"] == "tuberculosis_pulmonar"
        )
        self.assertEqual(tb["completitud_evidencias"], 1.0)
        self.assertEqual(tb["completitud_porcentaje"], 100.0)
        self.assertTrue(tb["resultado_interpretable"])
        self.assertIsNotNone(tb["probabilidad"])

    def test_02_los_cuatro_modelos_originales_conservan_exactitud(self):
        evidencias = self._evidencias_clinicas_base()
        resp_orig = self.client.post("/diagnostico/inferir", json={"evidencias": evidencias}, headers=self._headers_esp())
        resp_amp = self.client.post(
            "/diagnostico/evaluacion-ampliada",
            json={"evidencias": evidencias},
            headers=self._headers_esp(),
        )
        self.assertEqual(resp_orig.status_code, 200)
        self.assertEqual(resp_amp.status_code, 200)

        orig = resp_orig.json()
        amp_clin = resp_amp.json()["evaluacion_clinica"]
        self.assertEqual(orig["ranking_probabilistico"], amp_clin["ranking_probabilistico"])
        for enf in CLAVES_CLINICAS:
            self.assertEqual(
                orig["resultados"][enf]["probabilidad_porcentaje"],
                amp_clin["resultados"][enf]["probabilidad_porcentaje"],
            )
            self.assertEqual(
                orig["resultados"][enf]["senal_probabilistica_positiva"],
                amp_clin["resultados"][enf]["senal_probabilistica_positiva"],
            )

    def test_03_faltantes_no_evaluado_y_no_disponible_nunca_se_convierten_en_no(self):
        res_vacio = evaluar_modelo_sintetico_consulta(
            "tuberculosis_pulmonar",
            {
                "grupo_edad": {"estado": "valor_registrado", "valor": "60-74"},
                "hemoptisis_cat": {"estado": "no_evaluado", "valor": None},
                "fiebre_cat": {"estado": "no_disponible", "valor": None},
                "genexpert_cat": {
                    "estado": "pendiente",
                    "valor": None,
                    "detalle": {"estadoEvaluacion": "solicitado", "resultadoClinico": "PENDIENTE"},
                },
                "tos_mayor_2_semanas_cat": "DESCONOCIDO",
            },
        )
        self.assertEqual(res_vacio["evidencias_utilizadas"], {"grupo_edad": "60-74"})
        self.assertIn("hemoptisis_cat", res_vacio["evidencias_faltantes"])
        self.assertIn("fiebre_cat", res_vacio["evidencias_faltantes"])
        self.assertIn("genexpert_cat", res_vacio["evidencias_faltantes"])
        self.assertIn("tos_mayor_2_semanas_cat", res_vacio["evidencias_faltantes"])
        self.assertNotIn("hemoptisis_cat", res_vacio["evidencias_utilizadas"])
        self.assertNotIn("fiebre_cat", res_vacio["evidencias_utilizadas"])
        self.assertNotIn("genexpert_cat", res_vacio["evidencias_utilizadas"])
        self.assertEqual(res_vacio["evidencias_descartadas"], [])

        # Únicamente 'no_presente' explícito se registra como ausencia clínica ('NO')
        res_no_pres = evaluar_modelo_sintetico_consulta(
            "tuberculosis_pulmonar",
            {
                "hemoptisis_cat": {"estado": "no_presente", "valor": None},
            },
        )
        self.assertEqual(res_no_pres["evidencias_utilizadas"].get("hemoptisis_cat"), "NO")

    def test_04_reglas_completitud_umbrales_y_mensaje_insuficiente(self):
        preds = list(ESPECIFICACIONES_MODELOS_SINTETICOS["tuberculosis_pulmonar"]["predictores"])
        # 11 predictores:
        # 4/11 = 0.3636 -> < 50% -> informacion_insuficiente, probabilidad None
        ev_4 = {"grupo_edad": "60-74", "tos_mayor_2_semanas_cat": "SI", "hemoptisis_cat": "NO", "fiebre_cat": "SI"}
        r_bajo = evaluar_modelo_sintetico_consulta("tuberculosis_pulmonar", ev_4)
        self.assertAlmostEqual(r_bajo["completitud_evidencias"], round(4 / len(preds), 4))
        self.assertEqual(r_bajo["nivel_completitud"], "informacion_insuficiente")
        self.assertFalse(r_bajo["resultado_interpretable"])
        self.assertIsNone(r_bajo["probabilidad"])
        self.assertIsNone(r_bajo["probabilidad_porcentaje"])
        self.assertIn(MENSAJE_INFORMACION_INSUFICIENTE, r_bajo["advertencias"])

        # 6/11 = 0.5455 -> 50%-79% -> incompleto, resultado_interpretable=False con probabilidad
        ev_6 = {
            **ev_4,
            "sudoracion_nocturna_cat": "SI",
            "perdida_peso_cat": "NO",
        }
        r_med = evaluar_modelo_sintetico_consulta("tuberculosis_pulmonar", ev_6)
        self.assertEqual(r_med["nivel_completitud"], "incompleto")
        self.assertFalse(r_med["resultado_interpretable"])
        self.assertIsNotNone(r_med["probabilidad"])

        # 9/11 = 0.8182 -> >= 80% -> interpretable, resultado_interpretable=True
        ev_9 = {
            **ev_6,
            "contacto_tuberculosis_cat": "SI",
            "inmunosupresion_cat": "NO",
            "baciloscopia_cat": "POSITIVA",
        }
        r_alto = evaluar_modelo_sintetico_consulta("tuberculosis_pulmonar", ev_9)
        self.assertEqual(r_alto["nivel_completitud"], "interpretable")
        self.assertTrue(r_alto["resultado_interpretable"])
        self.assertIsNotNone(r_alto["probabilidad"])

    def test_05_fallo_aislado_de_un_modelo_no_interrumpe_los_demas(self):
        with patch(
            "app.routers.diagnostico.inferir_enfermedad",
            side_effect=lambda enfermedad, evidencias: (
                (_ for _ in ()).throw(RuntimeError("Fallo simulado"))
                if enfermedad == "asma"
                else {
                    "enfermedad": enfermedad,
                    "nombre_modelo": f"modelo_{enfermedad}",
                    "version": "1.0.0",
                    "estado_modelo": "CANDIDATO",
                    "objetivo": f"dx_{enfermedad}",
                    "probabilidades": {"ausencia": 0.6, "presencia": 0.4},
                    "probabilidad_porcentaje": 40.0,
                    "umbral_experimental": 0.5,
                    "senal_probabilistica_positiva": False,
                    "cantidad_evidencias_utilizadas": 1,
                    "evidencias_utilizadas": {"grupo_edad": "65+"},
                    "evidencias_descartadas": [],
                    "metricas_referencia": {"roc_auc": 0.8},
                }
            ),
        ), patch(
            "app.services.inferencia_sintetica.evaluar_modelo_sintetico_consulta",
            side_effect=lambda modelo_id, evidencias_ampliadas, ruta_base=None: (
                (_ for _ in ()).throw(RuntimeError("Fallo sintético simulado"))
                if modelo_id == "sdra"
                else {
                    "modelo_id": modelo_id,
                    "nombre": modelo_id,
                    "probabilidad": None,
                    "probabilidad_porcentaje": None,
                    "estado": "EXPERIMENTAL_EN_MEJORA",
                    "evidencias_utilizadas": {},
                    "evidencias_faltantes": ["grupo_edad"],
                    "evidencias_descartadas": [],
                    "completitud_evidencias": 0.1,
                    "completitud_porcentaje": 10.0,
                    "nivel_completitud": "informacion_insuficiente",
                    "resultado_interpretable": False,
                    "advertencias": [MENSAJE_INFORMACION_INSUFICIENTE],
                    "explicacion_breve": "Prueba aislamiento.",
                }
            ),
        ):
            resp = self.client.post(
                "/diagnostico/evaluacion-ampliada",
                json={"evidencias": self._evidencias_clinicas_base()},
                headers=self._headers_esp(),
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["cobertura"]["clinicos_ejecutados"], 3)
        self.assertEqual(data["cobertura"]["experimentales_ejecutados"], 11)
        self.assertEqual(data["cobertura"]["total_modelos_ejecutados"], 14)
        self.assertEqual(len(data["errores_modelos"]), 2)
        self.assertEqual(len(data["experimentales_en_mejora"]), 12)

    def test_06_admin_ve_metadatos_sinteticos_completos_sin_fuga_en_consulta(self):
        resp_cat = self.client.get(
            "/admin/modelos-probabilisticos/catalogo?tipo=sintetico_experimental",
            headers=self._headers_admin(),
        )
        self.assertEqual(resp_cat.status_code, 200)
        items = resp_cat.json()
        self.assertEqual(len(items), 12)
        for it in items:
            self.assertEqual(it["estado"], "EXPERIMENTAL_EN_MEJORA")
            self.assertEqual(it["origen_datos"], "SINTETICO")
            self.assertFalse(it["uso_clinico_validado"])
            self.assertFalse(it["validacion_clinica"])
            self.assertEqual(it["cantidad_registros_sinteticos"], 20000)
            self.assertEqual(it["banner_sintetico"], BANNER_SINTETICO_ADMIN)
            self.assertTrue(bool(it["version_generador"]))

        resp_det = self.client.get(
            "/admin/modelos-probabilisticos/catalogo/sintetico_experimental/tuberculosis_pulmonar",
            headers=self._headers_admin(),
        )
        self.assertEqual(resp_det.status_code, 200)
        det = resp_det.json()
        self.assertEqual(det["origen_datos"], "SINTETICO")
        self.assertFalse(det["uso_clinico_validado"])
        self.assertEqual(det["cantidad_registros_sinteticos"], 20000)
        self.assertEqual(det["banner_sintetico"], BANNER_SINTETICO_ADMIN)
        self.assertIn("sha256", det["archivo_pkl"])

    def test_07_persistencia_separada_y_trazabilidad_conclusion(self):
        ev = self._evidencias_clinicas_base()
        eval_resp = self.client.post(
            "/diagnostico/evaluacion-ampliada",
            json={"evidencias": ev},
            headers=self._headers_esp(),
        ).json()

        # Aunque el payload clínico incluyera un intento malicioso experimental en ranking,
        # el backend filtra y solo preserva los 4 modelos clínicos principales.
        clinico_con_ruido = dict(eval_resp["evaluacion_clinica"])
        clinico_con_ruido["ranking_probabilistico"] = [
            {"enfermedad": "tuberculosis_pulmonar", "probabilidad_porcentaje": 99.9, "senal_probabilistica_positiva": True},
            *clinico_con_ruido["ranking_probabilistico"],
        ]

        guardar_payload = {
            "id_paciente": self.paciente.id_paciente,
            "datos_consulta": {
                "signos_vitales": {
                    "presion_sistolica": 120,
                    "presion_diastolica": 80,
                    "glucosa": 95.0,
                    "temperatura": 37.8,
                    "saturacion_o2": 90.0,
                    "frecuencia_cardiaca": 102,
                    "frecuencia_respiratoria": 25,
                },
                "antecedentes": {
                    "respiratorios": {
                        "neumonia": "NO",
                        "insuficiencia_respiratoria": "NO",
                        "epoc": "SI",
                        "asma": "NO",
                    }
                },
                "sintomas": [],
                "enfermedades": [],
                "variables_ampliadas": {
                    "hemoptisis_cat": {"estado": "no_evaluado", "valor": None},
                    "tos_cat": {"estado": "valor_registrado", "valor": "SI"},
                },
            },
            "evidencias_modelo": ev,
            "resultado_probabilistico": clinico_con_ruido,
            "resultados_clinicos": clinico_con_ruido,
            "resultados_experimentales": eval_resp["experimentales_en_mejora"],
            "conclusion_profesional": {
                "diagnostico_principal": "epoc",
                "diagnosticos_secundarios": ["neumonia"],
                "concordancia": "coincide",
                "prioridad": "alta",
                "observaciones": "Evaluación clínica integral del paciente con antecedentes.",
                "recomendaciones": "Control respiratorio ambulatorio y seguimiento estrecho.",
                "consulto_resultados_experimentales": True,
                "utilizo_resultados_experimentales": False,
                "modelos_experimentales_consultados": ["tuberculosis_pulmonar"],
            },
        }

        resp_save = self.client.post("/consultas/completa", json=guardar_payload, headers=self._headers_esp())
        self.assertEqual(resp_save.status_code, 201, resp_save.text)
        id_consulta = resp_save.json()["id_consulta"]

        resp_det = self.client.get(f"/consultas/{id_consulta}", headers=self._headers_esp())
        self.assertEqual(resp_det.status_code, 200)
        det = resp_det.json()

        self.assertEqual(
            len(det["resultados_clinicos"]["ranking_probabilistico"]),
            4,
        )
        self.assertNotIn(
            "tuberculosis_pulmonar",
            [r["enfermedad"] for r in det["resultados_clinicos"]["ranking_probabilistico"]],
        )
        self.assertEqual(len(det["resultados_experimentales"]), 12)
        for item in det["resultados_experimentales"]:
            self.assertFalse(item["es_diagnostico_confirmado"])
        self.assertTrue(det["conclusion_profesional"]["consulto_resultados_experimentales"])
        self.assertFalse(det["conclusion_profesional"]["utilizo_resultados_experimentales"])
        self.assertEqual(
            det["conclusion_profesional"]["modelos_experimentales_consultados"],
            ["tuberculosis_pulmonar"],
        )

    def test_08_integridad_sha256_modelos_clinicos_y_no_generacion_sintetica_en_consulta(self):
        for clave, sha_esperado in SHA256_CLINICOS_ESPERADOS.items():
            ruta = obtener_ruta_archivo_modelo(clave)
            self.assertTrue(Path(ruta).exists())
            sha_actual = hashlib.sha256(Path(ruta).read_bytes()).hexdigest().lower()
            self.assertEqual(sha_actual, sha_esperado)

        with patch(
            "app.services.generador_datos_sinteticos_respiratorios.generar_todas_las_cohortes_sinteticas",
            side_effect=AssertionError("No se deben generar datasets sintéticos durante consultas"),
        ), patch(
            "app.services.generador_datos_sinteticos_respiratorios.generar_cohorte_modelo_sintetico",
            side_effect=AssertionError("No se deben generar cohortes sintéticas durante consultas"),
        ):
            resp = self.client.post(
                "/diagnostico/evaluacion-ampliada",
                json={"evidencias": self._evidencias_clinicas_base()},
                headers=self._headers_esp(),
            )
            self.assertEqual(resp.status_code, 200)
