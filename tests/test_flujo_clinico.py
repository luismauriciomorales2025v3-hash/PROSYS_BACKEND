import os
import unittest
from datetime import date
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
from app.models.detalle_consulta import DetalleConsulta
from app.models.especialista import Especialista
from app.models.paciente import Paciente
from app.models.paciente_antecedente import PacienteAntecedente
from app.models.rol import Rol
from app.models.signos_vitales import SignosVitales
from app.models.usuario import Usuario
from app.models.usuario_rol import UsuarioRol
from app.services.inferencia_bayesiana import (
    _leer_json_cacheado,
    cargar_modelo,
    inferir_todas_las_enfermedades,
)


class FlujoClinicoTestCase(unittest.TestCase):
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
            rol_est = Rol(id_rol=4, nombre="estudiante", descripcion="Estudiante")
            db.add_all([rol_admin, rol_esp, rol_est])

            self.usuario_1 = Usuario(
                email="esp1@prosys.pe",
                password_hash=cifrar_password("ClaveSegura123"),
                estado="aprobado",
            )
            self.usuario_2 = Usuario(
                email="esp2@prosys.pe",
                password_hash=cifrar_password("ClaveSegura123"),
                estado="aprobado",
            )
            self.usuario_pendiente = Usuario(
                email="pendiente@prosys.pe",
                password_hash=cifrar_password("ClaveSegura123"),
                estado="pendiente",
            )
            self.usuario_admin = Usuario(
                email="admin@prosys.pe",
                password_hash=cifrar_password("ClaveSegura123"),
                estado="aprobado",
            )
            self.usuario_estudiante = Usuario(
                email="est@prosys.pe",
                password_hash=cifrar_password("ClaveSegura123"),
                estado="aprobado",
            )
            db.add_all([
                self.usuario_1,
                self.usuario_2,
                self.usuario_pendiente,
                self.usuario_admin,
                self.usuario_estudiante,
            ])
            db.flush()

            db.add_all([
                UsuarioRol(id_usuario=self.usuario_1.id_usuario, id_rol=2),
                UsuarioRol(id_usuario=self.usuario_2.id_usuario, id_rol=2),
                UsuarioRol(id_usuario=self.usuario_pendiente.id_usuario, id_rol=2),
                UsuarioRol(id_usuario=self.usuario_admin.id_usuario, id_rol=1),
                UsuarioRol(id_usuario=self.usuario_estudiante.id_usuario, id_rol=4),
            ])

            self.esp_1 = Especialista(
                nombres="Ana",
                apellidos="Mendoza",
                colegiatura="CMP 1001",
                num_dni="11111111",
                celular="911111111",
                id_usuario=self.usuario_1.id_usuario,
            )
            self.esp_2 = Especialista(
                nombres="Luis",
                apellidos="Torres",
                colegiatura="CMP 2002",
                num_dni="22222222",
                celular="922222222",
                id_usuario=self.usuario_2.id_usuario,
            )
            db.add_all([self.esp_1, self.esp_2])
            db.flush()

            self.paciente_1 = Paciente(
                nombres="Carlos",
                apellidos="Rojas",
                num_dni="44445555",
                sexo="M",
                celular="944445555",
                fecha_nacim=date(1996, 5, 10),
                id_usuario=self.usuario_1.id_usuario,
            )
            self.paciente_2 = Paciente(
                nombres="Lucía",
                apellidos="Vega",
                num_dni="66667777",
                sexo="F",
                celular="966667777",
                fecha_nacim=date(1975, 2, 20),
                id_usuario=self.usuario_2.id_usuario,
            )
            db.add_all([self.paciente_1, self.paciente_2])
            db.commit()
            db.refresh(self.usuario_1)
            db.refresh(self.usuario_2)
            db.refresh(self.usuario_pendiente)
            db.refresh(self.usuario_admin)
            db.refresh(self.usuario_estudiante)
            db.refresh(self.esp_1)
            db.refresh(self.esp_2)
            db.refresh(self.paciente_1)
            db.refresh(self.paciente_2)
        finally:
            db.close()

        self.headers_u1 = {"Authorization": f"Bearer {crear_token(self.usuario_1.id_usuario)}"}
        self.headers_u2 = {"Authorization": f"Bearer {crear_token(self.usuario_2.id_usuario)}"}
        self.headers_pend = {
            "Authorization": f"Bearer {crear_token(self.usuario_pendiente.id_usuario)}"
        }
        self.headers_admin = {
            "Authorization": f"Bearer {crear_token(self.usuario_admin.id_usuario)}"
        }
        self.headers_estudiante = {
            "Authorization": f"Bearer {crear_token(self.usuario_estudiante.id_usuario)}"
        }

    def tearDown(self):
        app.dependency_overrides.clear()

    def _evidencias_caso_prueba(self) -> dict:
        return {
            "grupo_edad": "18-39",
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

    def _payload_consulta_completa(self, id_paciente: int, respuesta_inferencia: dict) -> dict:
        return {
            "id_paciente": id_paciente,
            "datos_consulta": {
                "signos_vitales": {
                    "presion_sistolica": 120,
                    "presion_diastolica": 80,
                    "glucosa": 95,
                    "temperatura": 37.2,
                    "saturacion_o2": 89,
                    "frecuencia_cardiaca": 100,
                    "frecuencia_respiratoria": 27,
                },
                "antecedentes": {
                    "respiratorios": {
                        "neumonia": "NO",
                        "insuficiencia_respiratoria": "NO",
                        "epoc": "SI",
                        "asma": "NO",
                    },
                    "alergias": [{"agente": "Polen", "tipo": "ambiental", "severidad": "leve"}],
                    "cronicas": [{"nombre": "EPOC", "anio": 2021}],
                    "medicacion": [{"nombre": "Salbutamol"}],
                },
                "sintomas": [
                    {
                        "id": 3,
                        "nombre": "Disnea (dificultad para respirar)",
                        "categoria": "Respiratorio",
                        "presente": True,
                        "intensidad": "Severo",
                        "duracion_dias": 2,
                    },
                    {
                        "id": 11,
                        "nombre": "Fiebre",
                        "categoria": "Sistemico",
                        "presente": True,
                        "intensidad": "Moderado",
                        "duracion_dias": 2,
                    },
                ],
                "enfermedades": [
                    {
                        "id": 13,
                        "codigo": "J44",
                        "nombre": "EPOC",
                        "categoria": "Cronica",
                        "seleccionada": True,
                    }
                ],
            },
            "evidencias_modelo": self._evidencias_caso_prueba(),
            "resultado_probabilistico": respuesta_inferencia,
            "conclusion_profesional": {
                "diagnostico_principal": "insuficiencia_respiratoria",
                "diagnosticos_secundarios": ["neumonia", "epoc"],
                "concordancia": "coincide",
                "prioridad": "inmediata",
                "observaciones": "Paciente adulto con hipoxemia marcada y taquipnea severa.",
                "recomendaciones": "Soporte de oxígeno inmediato y monitoreo hospitalario.",
            },
        }

    def test_01_inferencia_requiere_jwt(self):
        resp = self.client.post("/diagnostico/inferir", json={"evidencias": self._evidencias_caso_prueba()})
        self.assertEqual(resp.status_code, 401)

    def test_02_usuario_no_aprobado_recibe_401(self):
        resp = self.client.post(
            "/diagnostico/inferir",
            headers=self.headers_pend,
            json={"evidencias": self._evidencias_caso_prueba()},
        )
        self.assertEqual(resp.status_code, 401)

    def test_03_consulta_completa_requiere_jwt(self):
        inferencia = inferir_todas_las_enfermedades(self._evidencias_caso_prueba())
        payload = self._payload_consulta_completa(self.paciente_1.id_paciente, inferencia)
        resp = self.client.post("/consultas/completa", json=payload)
        self.assertEqual(resp.status_code, 401)

    def test_04_especialista_puede_atender_paciente_activo_no_asignado_y_queda_responsable(self):
        inferencia = inferir_todas_las_enfermedades(self._evidencias_caso_prueba())
        # paciente_2 fue registrado por usuario_2; usuario_1 (especialista) debe poder atenderlo
        payload_otro_registrador = self._payload_consulta_completa(
            self.paciente_2.id_paciente,
            inferencia,
        )
        resp = self.client.post(
            "/consultas/completa",
            headers=self.headers_u1,
            json=payload_otro_registrador,
        )
        self.assertEqual(resp.status_code, 201)
        id_consulta = resp.json()["id_consulta"]
        self.assertEqual(resp.json()["id_paciente"], self.paciente_2.id_paciente)

        db = self.TestingSessionLocal()
        try:
            consulta_db = db.query(Consulta).filter(Consulta.id_consulta == id_consulta).first()
            self.assertIsNotNone(consulta_db)
            # El especialista autenticado queda registrado como responsable de la consulta
            self.assertEqual(consulta_db.id_especialista, self.esp_1.id_especialista)

            sv_db = db.query(SignosVitales).filter(SignosVitales.id_consulta == id_consulta).first()
            self.assertIsNotNone(sv_db)
            self.assertEqual(sv_db.id_especialista, self.esp_1.id_especialista)

            # La asignación/registro original del paciente no se altera
            pac_db = db.query(Paciente).filter(Paciente.id_paciente == self.paciente_2.id_paciente).first()
            self.assertEqual(pac_db.id_usuario, self.usuario_2.id_usuario)
        finally:
            db.close()

        # El especialista que registró la consulta puede verla en su historial y detalle
        resp_hist = self.client.get("/consultas", headers=self.headers_u1)
        self.assertEqual(resp_hist.status_code, 200)
        self.assertEqual([item["id_consulta"] for item in resp_hist.json()["items"]], [id_consulta])

        resp_det = self.client.get(f"/consultas/{id_consulta}", headers=self.headers_u1)
        self.assertEqual(resp_det.status_code, 200)
        self.assertEqual(resp_det.json()["especialista"]["id_especialista"], self.esp_1.id_especialista)

    def test_04b_usuario_sin_rol_especialista_no_puede_guardar_consulta(self):
        inferencia = inferir_todas_las_enfermedades(self._evidencias_caso_prueba())
        payload = self._payload_consulta_completa(self.paciente_1.id_paciente, inferencia)

        resp_est = self.client.post(
            "/consultas/completa",
            headers=self.headers_estudiante,
            json=payload,
        )
        self.assertEqual(resp_est.status_code, 403)

        resp_adm = self.client.post(
            "/consultas/completa",
            headers=self.headers_admin,
            json=payload,
        )
        self.assertEqual(resp_adm.status_code, 403)

    def test_04c_paciente_inexistente_o_inactivo_produce_404(self):
        inferencia = inferir_todas_las_enfermedades(self._evidencias_caso_prueba())

        # Paciente inexistente
        payload_inexistente = self._payload_consulta_completa(99999, inferencia)
        resp_inex = self.client.post(
            "/consultas/completa",
            headers=self.headers_u1,
            json=payload_inexistente,
        )
        self.assertEqual(resp_inex.status_code, 404)
        self.assertIn("no existe", resp_inex.json()["detail"].lower())

        # Paciente inactivo
        payload_inactivo = self._payload_consulta_completa(self.paciente_1.id_paciente, inferencia)
        with patch("app.routers.consulta._paciente_esta_activo", return_value=False):
            resp_inact = self.client.post(
                "/consultas/completa",
                headers=self.headers_u1,
                json=payload_inactivo,
            )
        self.assertEqual(resp_inact.status_code, 404)
        self.assertIn("no está activo", resp_inact.json()["detail"].lower())

    def test_05_flujo_completo_guardado_201_y_persistencia(self):
        resp_inf = self.client.post(
            "/diagnostico/inferir",
            headers=self.headers_u1,
            json={"evidencias": self._evidencias_caso_prueba()},
        )
        self.assertEqual(resp_inf.status_code, 200)
        inferencia = resp_inf.json()

        payload = self._payload_consulta_completa(self.paciente_1.id_paciente, inferencia)
        resp_post = self.client.post(
            "/consultas/completa",
            headers=self.headers_u1,
            json=payload,
        )
        self.assertEqual(resp_post.status_code, 201)
        body = resp_post.json()
        id_consulta = body["id_consulta"]
        self.assertEqual(body["id_paciente"], self.paciente_1.id_paciente)

        db = self.TestingSessionLocal()
        try:
            consulta_db = db.query(Consulta).filter(Consulta.id_consulta == id_consulta).first()
            self.assertIsNotNone(consulta_db)
            self.assertEqual(consulta_db.diagnostico_principal, "insuficiencia_respiratoria")
            self.assertEqual(consulta_db.prioridad, "inmediata")
            self.assertAlmostEqual(float(consulta_db.probabilidad_principal), 98.57, places=2)

            sv_db = db.query(SignosVitales).filter(SignosVitales.id_consulta == id_consulta).first()
            self.assertIsNotNone(sv_db)
            self.assertEqual(sv_db.presion_sistolica, 120)
            self.assertAlmostEqual(float(sv_db.temperatura), 37.2, places=1)

            detalles = db.query(DetalleConsulta).filter(DetalleConsulta.id_consulta == id_consulta).all()
            self.assertEqual(len(detalles), 3)  # 2 síntomas + 1 enfermedad

            antecedentes = (
                db.query(PacienteAntecedente)
                .filter(PacienteAntecedente.id_consulta == id_consulta)
                .all()
            )
            self.assertEqual(len(antecedentes), 7)  # 4 respiratorios + alergia + crónica + medicación
        finally:
            db.close()

        # Verificar última_consulta real en GET /pacientes/
        resp_pac = self.client.get("/pacientes/", headers=self.headers_u1)
        self.assertEqual(resp_pac.status_code, 200)
        self.assertIsNotNone(resp_pac.json()[0]["ultima_consulta"])

    def test_06_error_intermedio_produce_rollback(self):
        inferencia = inferir_todas_las_enfermedades(self._evidencias_caso_prueba())
        payload = self._payload_consulta_completa(self.paciente_1.id_paciente, inferencia)

        with patch(
            "app.routers.consulta._buscar_o_crear_concepto",
            side_effect=RuntimeError("Fallo simulado a mitad de transacción"),
        ):
            resp = self.client.post(
                "/consultas/completa",
                headers=self.headers_u1,
                json=payload,
            )

        self.assertEqual(resp.status_code, 500)
        db = self.TestingSessionLocal()
        try:
            self.assertEqual(db.query(Consulta).count(), 0)
            self.assertEqual(db.query(SignosVitales).count(), 0)
        finally:
            db.close()

    def test_07_y_08_historial_filtra_por_usuario_y_protege_detalle(self):
        inferencia = inferir_todas_las_enfermedades(self._evidencias_caso_prueba())

        r1 = self.client.post(
            "/consultas/completa",
            headers=self.headers_u1,
            json=self._payload_consulta_completa(self.paciente_1.id_paciente, inferencia),
        )
        r2 = self.client.post(
            "/consultas/completa",
            headers=self.headers_u2,
            json=self._payload_consulta_completa(self.paciente_2.id_paciente, inferencia),
        )
        id_c1 = r1.json()["id_consulta"]
        id_c2 = r2.json()["id_consulta"]

        hist_u1 = self.client.get("/consultas", headers=self.headers_u1)
        self.assertEqual(hist_u1.status_code, 200)
        items_u1 = hist_u1.json()["items"]
        self.assertEqual(len(items_u1), 1)
        self.assertEqual(items_u1[0]["id_consulta"], id_c1)

        det_propio = self.client.get(f"/consultas/{id_c1}", headers=self.headers_u1)
        self.assertEqual(det_propio.status_code, 200)
        det_json = det_propio.json()
        self.assertEqual(det_json["signos_vitales"]["temperatura"], 37.2)
        self.assertEqual(
            det_json["resultado_probabilistico"]["ranking_probabilistico"][0]["probabilidad_porcentaje"],
            98.57,
        )

        # Intentar ver consulta del usuario 2 usando token de usuario 1
        det_ajeno = self.client.get(f"/consultas/{id_c2}", headers=self.headers_u1)
        self.assertEqual(det_ajeno.status_code, 404)

    def test_09_cuatro_modelos_responden_y_advertencias_tecnicas(self):
        resp = self.client.post(
            "/diagnostico/inferir",
            headers=self.headers_u1,
            json={"evidencias": self._evidencias_caso_prueba()},
        )
        self.assertEqual(resp.status_code, 200)
        datos = resp.json()

        self.assertEqual(datos["cantidad_modelos_evaluados"], 4)
        self.assertEqual(datos["resultados"]["insuficiencia_respiratoria"]["probabilidad_porcentaje"], 98.57)
        self.assertEqual(datos["resultados"]["neumonia"]["probabilidad_porcentaje"], 98.4)
        self.assertEqual(datos["resultados"]["epoc"]["probabilidad_porcentaje"], 76.82)
        self.assertEqual(datos["resultados"]["asma"]["probabilidad_porcentaje"], 43.28)
        self.assertIn("advertencia_calibracion", datos["resultados"]["asma"])

        # Probar temperatura > 38.0 °C
        ev_febril = self._evidencias_caso_prueba()
        ev_febril["temperatura_cat"] = "DESCONOCIDO"
        ev_febril["temperatura_original_c"] = 38.8

        resp_febril = self.client.post(
            "/diagnostico/inferir",
            headers=self.headers_u1,
            json={"evidencias": ev_febril},
        )
        self.assertEqual(resp_febril.status_code, 200)
        datos_febril = resp_febril.json()
        descartadas_neum = datos_febril["resultados"]["neumonia"]["evidencias_descartadas"]
        self.assertTrue(any(d["variable"] == "temperatura_cat" for d in descartadas_neum))
        self.assertTrue(any("38.0" in adv for adv in datos_febril.get("advertencias_tecnicas", [])))

    def test_10_cache_lru_no_altera_resultados(self):
        cargar_modelo.cache_clear()
        _leer_json_cacheado.cache_clear()

        ev_1 = self._evidencias_caso_prueba()
        ev_2 = {
            "grupo_edad": "65+",
            "sexo_cat": "F",
            "disnea_cat": "NO",
            "fiebre_cat": "NO",
            "dolor_toracico_cat": "NO",
            "hipoxia_motivo_cat": "NO",
            "temperatura_cat": "35.1-36.0",
            "rr_cat": "12-20",
            "spo2_cat": ">=96",
            "fc_cat": "51-90",
            "ant_neumonia": "NO",
            "ant_insuficiencia_respiratoria": "NO",
            "ant_epoc": "NO",
            "ant_asma": "NO",
        }

        res_1_primero = inferir_todas_las_enfermedades(ev_1)
        res_2 = inferir_todas_las_enfermedades(ev_2)
        res_1_segundo = inferir_todas_las_enfermedades(ev_1)

        self.assertEqual(
            res_1_primero["ranking_probabilistico"],
            res_1_segundo["ranking_probabilistico"],
        )
        self.assertNotEqual(
            res_1_primero["ranking_probabilistico"],
            res_2["ranking_probabilistico"],
        )
        self.assertGreater(cargar_modelo.cache_info().hits, 0)
        self.assertGreater(_leer_json_cacheado.cache_info().hits, 0)


if __name__ == "__main__":
    unittest.main()
