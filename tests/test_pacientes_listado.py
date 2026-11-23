import logging
import os
import unittest
from datetime import date

os.environ.setdefault("DATABASE_URL", "sqlite://")
os.environ.setdefault("SECRET_KEY", "test-secret-key-prosys-solo-pruebas")

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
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
from app.models.paciente import Paciente
from app.models.rol import Rol
from app.models.usuario import Usuario
from app.models.usuario_rol import UsuarioRol


class TestPacientesListadoPorRol(unittest.TestCase):
    """Pruebas del listado institucional de pacientes, permisos por rol, búsqueda, auditoría y logs seguros."""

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

    def setUp(self) -> None:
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

        with self.TestingSessionLocal() as db:
            db.add_all(
                [
                    Rol(id_rol=1, nombre="admin", descripcion="Administrador"),
                    Rol(id_rol=2, nombre="especialista", descripcion="Especialista"),
                    Rol(id_rol=4, nombre="estudiante", descripcion="Estudiante"),
                    Rol(id_rol=9, nombre="invitado_desconocido", descripcion="Rol desconocido"),
                ]
            )

            self.u_admin = Usuario(
                id_usuario=1,
                email="admin_pac@prosys.pe",
                password_hash=cifrar_password("AdmPac123!"),
                estado="aprobado",
            )
            self.u_esp_rechazado = Usuario(
                id_usuario=6,
                email="esp_rechazado@prosys.pe",
                password_hash=cifrar_password("EspRech123!"),
                estado="rechazado",
            )
            self.u_esp_pendiente = Usuario(
                id_usuario=7,
                email="esp_pendiente@prosys.pe",
                password_hash=cifrar_password("EspPend123!"),
                estado="pendiente",
            )
            self.u_esp_con_datos = Usuario(
                id_usuario=8,
                email="esp_datos@prosys.pe",
                password_hash=cifrar_password("EspPac123!"),
                estado="aprobado",
            )
            self.u_esp_otro = Usuario(
                id_usuario=9,
                email="esp_otro@prosys.pe",
                password_hash=cifrar_password("EspOtro123!"),
                estado="aprobado",
            )
            self.u_esp_sin_datos = Usuario(
                id_usuario=10,
                email="esp_vacio@prosys.pe",
                password_hash=cifrar_password("EspVac123!"),
                estado="aprobado",
            )
            self.u_estudiante = Usuario(
                id_usuario=13,
                email="est_pac@prosys.pe",
                password_hash=cifrar_password("EstPac123!"),
                estado="aprobado",
            )
            self.u_desconocido = Usuario(
                id_usuario=14,
                email="desc_pac@prosys.pe",
                password_hash=cifrar_password("DescPac123!"),
                estado="aprobado",
            )
            db.add_all(
                [
                    self.u_admin,
                    self.u_esp_rechazado,
                    self.u_esp_pendiente,
                    self.u_esp_con_datos,
                    self.u_esp_otro,
                    self.u_esp_sin_datos,
                    self.u_estudiante,
                    self.u_desconocido,
                ]
            )
            db.flush()

            db.add_all(
                [
                    UsuarioRol(id_usuario=1, id_rol=1),
                    UsuarioRol(id_usuario=6, id_rol=2),
                    UsuarioRol(id_usuario=7, id_rol=2),
                    UsuarioRol(id_usuario=8, id_rol=2),
                    UsuarioRol(id_usuario=9, id_rol=2),
                    UsuarioRol(id_usuario=10, id_rol=2),
                    UsuarioRol(id_usuario=13, id_rol=4),
                    UsuarioRol(id_usuario=14, id_rol=9),
                ]
            )

            db.add_all(
                [
                    Paciente(
                        id_paciente=1,
                        nombres="Carlos",
                        apellidos="Zevallos",
                        num_dni="44445555",
                        sexo="M",
                        celular="944455555",
                        fecha_nacim=date(1988, 5, 10),
                        id_usuario=6,
                    ),
                    Paciente(
                        id_paciente=2,
                        nombres="Ana",
                        apellidos="Alvarez",
                        num_dni="11112222",
                        sexo="F",
                        celular="911122222",
                        fecha_nacim=date(1992, 3, 15),
                        id_usuario=8,
                    ),
                    Paciente(
                        id_paciente=3,
                        nombres="Beatriz",
                        apellidos="Mendoza",
                        num_dni="77778888",
                        sexo="F",
                        celular="977788888",
                        fecha_nacim=date(1979, 11, 20),
                        id_usuario=9,
                    ),
                ]
            )
            db.commit()

        self.token_admin = crear_token(1)
        self.h_admin = {"Authorization": f"Bearer {self.token_admin}"}
        self.h_esp_rechazado = {"Authorization": f"Bearer {crear_token(6)}"}
        self.h_esp_pendiente = {"Authorization": f"Bearer {crear_token(7)}"}
        self.h_esp_datos = {"Authorization": f"Bearer {crear_token(8)}"}
        self.h_esp_otro = {"Authorization": f"Bearer {crear_token(9)}"}
        self.h_esp_vacio = {"Authorization": f"Bearer {crear_token(10)}"}
        self.h_estudiante = {"Authorization": f"Bearer {crear_token(13)}"}
        self.h_desconocido = {"Authorization": f"Bearer {crear_token(14)}"}

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_01_administrador_recibe_los_3_pacientes_en_orden_estable_y_contrato_completo(self) -> None:
        # 1. Administrador recibe los 3 pacientes
        resp = self.client.get("/pacientes/", headers=self.h_admin)
        self.assertEqual(resp.status_code, 200)
        datos = resp.json()
        self.assertEqual(len(datos), 3)
        self.assertEqual(
            [(p["apellidos"], p["nombres"]) for p in datos],
            [("Alvarez", "Ana"), ("Mendoza", "Beatriz"), ("Zevallos", "Carlos")],
        )

        # 12. id_usuario permanece en la respuesta como información de auditoría
        campos_esperados = {
            "id_paciente",
            "nombres",
            "apellidos",
            "num_dni",
            "sexo",
            "celular",
            "fecha_nacim",
            "id_usuario",
        }
        for fila in datos:
            self.assertTrue(campos_esperados.issubset(set(fila.keys())))
        self.assertEqual({p["id_usuario"] for p in datos}, {6, 8, 9})

    def test_02_y_03_especialistas_aprobados_reciben_los_mismos_3_pacientes_institucionales(self) -> None:
        # 2. Especialista aprobado recibe los 3 pacientes (incluidos los registrados por id_usuario 6 y 9)
        r_esp1 = self.client.get("/pacientes/", headers=self.h_esp_datos)
        self.assertEqual(r_esp1.status_code, 200)
        lista_esp1 = r_esp1.json()
        self.assertEqual(len(lista_esp1), 3)
        self.assertEqual([p["id_paciente"] for p in lista_esp1], [2, 3, 1])

        # 3. Otro especialista aprobado recibe los mismos 3 pacientes
        r_esp2 = self.client.get("/pacientes/", headers=self.h_esp_otro)
        self.assertEqual(r_esp2.status_code, 200)
        lista_esp2 = r_esp2.json()
        self.assertEqual(len(lista_esp2), 3)
        self.assertEqual(lista_esp1, lista_esp2)

        # Especialista aprobado que aún no ha registrado pacientes propios también ve los 3 institucionales
        r_esp3 = self.client.get("/pacientes/", headers=self.h_esp_vacio)
        self.assertEqual(r_esp3.status_code, 200)
        self.assertEqual(r_esp3.json(), lista_esp1)

    def test_04_a_06_estudiante_rechazado_pendiente_y_rol_desconocido_no_acceden(self) -> None:
        # 4. Estudiante recibe 403
        r_est = self.client.get("/pacientes/", headers=self.h_estudiante)
        self.assertEqual(r_est.status_code, 403)
        self.assertEqual(self.client.get("/pacientes/1", headers=self.h_estudiante).status_code, 403)

        # Rol desconocido recibe 403
        r_desc = self.client.get("/pacientes/", headers=self.h_desconocido)
        self.assertEqual(r_desc.status_code, 403)

        # 5. Usuario rechazado no accede (401 en obtener_usuario_actual y 403 en login)
        r_rech = self.client.get("/pacientes/", headers=self.h_esp_rechazado)
        self.assertEqual(r_rech.status_code, 401)
        r_rech_det = self.client.get("/pacientes/1", headers=self.h_esp_rechazado)
        self.assertEqual(r_rech_det.status_code, 401)

        # 6. Usuario pendiente no accede (401 en obtener_usuario_actual y 403 en login)
        r_pend = self.client.get("/pacientes/", headers=self.h_esp_pendiente)
        self.assertEqual(r_pend.status_code, 401)
        r_pend_det = self.client.get("/pacientes/1", headers=self.h_esp_pendiente)
        self.assertEqual(r_pend_det.status_code, 401)

    def test_07_a_09_busqueda_por_nombre_dni_y_paginacion_para_especialista(self) -> None:
        # 7. Búsqueda por nombre funciona para especialista sobre cualquier paciente institucional
        r_nom = self.client.get("/pacientes/?buscar=Carlos", headers=self.h_esp_datos)
        self.assertEqual(r_nom.status_code, 200)
        self.assertEqual(len(r_nom.json()), 1)
        self.assertEqual(r_nom.json()[0]["num_dni"], "44445555")
        self.assertEqual(r_nom.json()[0]["id_usuario"], 6)

        r_full = self.client.get("/pacientes/?buscar=Beatriz+Mendoza", headers=self.h_esp_datos)
        self.assertEqual(r_full.status_code, 200)
        self.assertEqual(len(r_full.json()), 1)
        self.assertEqual(r_full.json()[0]["id_paciente"], 3)

        # 8. Búsqueda por DNI funciona para especialista sobre cualquier paciente institucional
        r_dni = self.client.get("/pacientes/?buscar=77778888", headers=self.h_esp_datos)
        self.assertEqual(r_dni.status_code, 200)
        self.assertEqual(len(r_dni.json()), 1)
        self.assertEqual(r_dni.json()[0]["apellidos"], "Mendoza")

        # 9. Paginación mantiene todos los pacientes disponibles
        r_default = self.client.get("/pacientes/", headers=self.h_esp_otro)
        self.assertEqual(r_default.status_code, 200)
        self.assertEqual(len(r_default.json()), 3)

        r_pag1 = self.client.get("/pacientes/?salto=0&limite=2", headers=self.h_esp_otro)
        r_pag2 = self.client.get("/pacientes/?salto=2&limite=2", headers=self.h_esp_otro)
        self.assertEqual(r_pag1.status_code, 200)
        self.assertEqual(r_pag2.status_code, 200)
        self.assertEqual(len(r_pag1.json()), 2)
        self.assertEqual(len(r_pag2.json()), 1)
        self.assertEqual(
            [p["id_paciente"] for p in r_pag1.json() + r_pag2.json()],
            [p["id_paciente"] for p in r_default.json()],
        )

    def test_10_a_12_post_guarda_id_usuario_creador_y_es_visible_para_otro_especialista(self) -> None:
        nuevo = {
            "nombres": "Diego",
            "apellidos": "Salazar",
            "num_dni": "88889999",
            "sexo": "M",
            "celular": "988899999",
            "fecha_nacim": "1990-08-14",
        }
        # 10. POST guarda el id_usuario del especialista creador (id_usuario = 10)
        r_post = self.client.post("/pacientes/", headers=self.h_esp_vacio, json=nuevo)
        self.assertEqual(r_post.status_code, 201)
        creado = r_post.json()
        self.assertEqual(creado["id_usuario"], 10)

        # 11. El paciente creado es visible para otro especialista aprobado (id_usuario = 8 y 9)
        r_list_otro = self.client.get("/pacientes/", headers=self.h_esp_datos)
        self.assertEqual(r_list_otro.status_code, 200)
        self.assertEqual(len(r_list_otro.json()), 4)
        pacs_por_dni = {p["num_dni"]: p for p in r_list_otro.json()}
        self.assertIn("88889999", pacs_por_dni)
        # 12. id_usuario permanece en la respuesta como información de auditoría
        self.assertEqual(pacs_por_dni["88889999"]["id_usuario"], 10)

    def test_13_get_detalle_permite_lectura_institucional(self) -> None:
        # 13. GET /pacientes/{id_paciente} permite lectura institucional para admin y cualquier especialista aprobado
        for headers in (self.h_admin, self.h_esp_datos, self.h_esp_otro, self.h_esp_vacio):
            for id_pac, id_creador in ((1, 6), (2, 8), (3, 9)):
                r_det = self.client.get(f"/pacientes/{id_pac}", headers=headers)
                self.assertEqual(r_det.status_code, 200)
                self.assertEqual(r_det.json()["id_paciente"], id_pac)
                self.assertEqual(r_det.json()["id_usuario"], id_creador)

        # Paciente inexistente devuelve 404
        r_404 = self.client.get("/pacientes/999", headers=self.h_esp_datos)
        self.assertEqual(r_404.status_code, 404)

    def test_14_put_y_delete_conservan_politica_restringida_al_creador_y_admin(self) -> None:
        # 14. PUT y DELETE conservan su política previa (restringidos al creador y admin)
        # Especialista id_usuario=8 NO puede editar ni eliminar el paciente 3 (registrado por id_usuario=9)
        r_put_ajeno = self.client.put(
            "/pacientes/3",
            headers=self.h_esp_datos,
            json={"celular": "955566677"},
        )
        self.assertEqual(r_put_ajeno.status_code, 404)

        r_del_ajeno = self.client.delete("/pacientes/3", headers=self.h_esp_datos)
        self.assertEqual(r_del_ajeno.status_code, 404)

        # Especialista creador (id_usuario=9) SÍ puede editar su propio paciente 3
        r_put_propio = self.client.put(
            "/pacientes/3",
            headers=self.h_esp_otro,
            json={"celular": "955566677"},
        )
        self.assertEqual(r_put_propio.status_code, 200)
        self.assertEqual(r_put_propio.json()["celular"], "955566677")

        # Administrador (id_usuario=1) SÍ puede editar y eliminar cualquier paciente (p. ej. paciente 1 de id_usuario=6)
        r_put_admin = self.client.put(
            "/pacientes/1",
            headers=self.h_admin,
            json={"celular": "966677788"},
        )
        self.assertEqual(r_put_admin.status_code, 200)
        self.assertEqual(r_put_admin.json()["celular"], "966677788")

        r_del_propio = self.client.delete("/pacientes/3", headers=self.h_esp_otro)
        self.assertEqual(r_del_propio.status_code, 204)

        r_del_admin = self.client.delete("/pacientes/1", headers=self.h_admin)
        self.assertEqual(r_del_admin.status_code, 204)

    def test_15_logs_diagnosticos_y_sql_no_contienen_datos_personales_ni_columnas_inexistentes(self) -> None:
        columnas_modelo = set(Paciente.__table__.columns.keys())
        for inexistente in ("estado", "activo", "id_especialista", "eliminado"):
            self.assertNotIn(inexistente, columnas_modelo)

        sentencias_sql: list[str] = []

        def capturar_sql(conn, cursor, statement, parameters, context, executemany):
            sentencias_sql.append(statement.lower())

        event.listen(self.engine, "before_cursor_execute", capturar_sql)
        try:
            with self.assertLogs("app.routers.pacientes", level=logging.INFO) as captura:
                self.assertEqual(self.client.get("/pacientes/", headers=self.h_admin).status_code, 200)
                self.assertEqual(self.client.get("/pacientes/", headers=self.h_esp_datos).status_code, 200)
                self.assertEqual(self.client.get("/pacientes/1", headers=self.h_esp_datos).status_code, 200)
        finally:
            event.remove(self.engine, "before_cursor_execute", capturar_sql)

        sql_paciente = [s for s in sentencias_sql if "from paciente" in s]
        self.assertGreater(len(sql_paciente), 0)
        for sql in sql_paciente:
            self.assertNotIn("paciente.estado", sql)
            self.assertNotIn("paciente.activo", sql)
            self.assertNotIn("paciente.id_especialista", sql)
            self.assertNotIn("paciente.eliminado", sql)

        texto_logs = "\n".join(captura.output)
        self.assertIn("operacion=listar_pacientes", texto_logs)
        self.assertIn("operacion=obtener_paciente", texto_logs)
        self.assertIn("rol=admin", texto_logs)
        self.assertIn("rol=especialista", texto_logs)
        self.assertIn("id_usuario=1", texto_logs)
        self.assertIn("id_usuario=8", texto_logs)
        self.assertIn("id_paciente=1", texto_logs)
        self.assertIn("devueltos=3", texto_logs)

        for dato_sensible in (
            "Carlos",
            "Zevallos",
            "Alvarez",
            "Beatriz",
            "Mendoza",
            "44445555",
            "11112222",
            "77778888",
            "944455555",
            self.token_admin,
            "AdmPac123!",
            "postgresql://",
        ):
            self.assertNotIn(dato_sensible, texto_logs)
