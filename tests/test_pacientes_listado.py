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
    """Pruebas del listado, permisos por rol, búsqueda, SQL sin columnas inexistentes y logs seguros."""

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
                        nombres="Carlos",
                        apellidos="Zevallos",
                        num_dni="44445555",
                        sexo="M",
                        celular="944455555",
                        fecha_nacim=date(1988, 5, 10),
                        id_usuario=8,
                    ),
                    Paciente(
                        nombres="Ana",
                        apellidos="Alvarez",
                        num_dni="11112222",
                        sexo="F",
                        celular="911122222",
                        fecha_nacim=date(1992, 3, 15),
                        id_usuario=8,
                    ),
                    Paciente(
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
        self.h_esp_datos = {"Authorization": f"Bearer {crear_token(8)}"}
        self.h_esp_otro = {"Authorization": f"Bearer {crear_token(9)}"}
        self.h_esp_vacio = {"Authorization": f"Bearer {crear_token(10)}"}
        self.h_estudiante = {"Authorization": f"Bearer {crear_token(13)}"}
        self.h_desconocido = {"Authorization": f"Bearer {crear_token(14)}"}

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_01_administrador_recibe_los_3_pacientes_en_orden_estable_y_contrato_completo(self) -> None:
        resp = self.client.get("/pacientes/", headers=self.h_admin)
        self.assertEqual(resp.status_code, 200)
        datos = resp.json()
        self.assertEqual(len(datos), 3)
        # ORDER BY apellidos, nombres, id_paciente
        self.assertEqual(
            [(p["apellidos"], p["nombres"]) for p in datos],
            [("Alvarez", "Ana"), ("Mendoza", "Beatriz"), ("Zevallos", "Carlos")],
        )

        # 10. Contrato esperado de columnas reales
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

    def test_02_a_04_especialista_ve_solo_sus_pacientes_vacio_y_no_ve_otros(self) -> None:
        # 2. Especialista recibe únicamente sus 2 pacientes (id_usuario = 8)
        r_propios = self.client.get("/pacientes/", headers=self.h_esp_datos)
        self.assertEqual(r_propios.status_code, 200)
        propios = r_propios.json()
        self.assertEqual(len(propios), 2)
        self.assertTrue(all(p["id_usuario"] == 8 for p in propios))

        # 4. Especialista no recibe pacientes de otro usuario (id_usuario = 9)
        self.assertNotIn("77778888", {p["num_dni"] for p in propios})

        r_otro = self.client.get("/pacientes/", headers=self.h_esp_otro)
        self.assertEqual(r_otro.status_code, 200)
        self.assertEqual(len(r_otro.json()), 1)
        self.assertEqual(r_otro.json()[0]["id_usuario"], 9)

        # 3. Especialista sin pacientes recibe [] correctamente
        r_vacio = self.client.get("/pacientes/", headers=self.h_esp_vacio)
        self.assertEqual(r_vacio.status_code, 200)
        self.assertEqual(r_vacio.json(), [])

    def test_05_y_06_estudiante_y_rol_desconocido_reciben_403(self) -> None:
        # 5. Estudiante recibe 403
        r_est = self.client.get("/pacientes/", headers=self.h_estudiante)
        self.assertEqual(r_est.status_code, 403)

        # 6. Rol desconocido recibe 403
        r_desc = self.client.get("/pacientes/", headers=self.h_desconocido)
        self.assertEqual(r_desc.status_code, 403)

    def test_07_a_09_no_se_consultan_columnas_inexistentes_en_sql(self) -> None:
        columnas_modelo = set(Paciente.__table__.columns.keys())
        for inexistente in ("estado", "activo", "id_especialista", "eliminado"):
            self.assertNotIn(inexistente, columnas_modelo)

        sentencias_sql: list[str] = []

        def capturar_sql(conn, cursor, statement, parameters, context, executemany):
            sentencias_sql.append(statement.lower())

        event.listen(self.engine, "before_cursor_execute", capturar_sql)
        try:
            self.assertEqual(self.client.get("/pacientes/", headers=self.h_admin).status_code, 200)
            self.assertEqual(self.client.get("/pacientes/", headers=self.h_esp_datos).status_code, 200)
            self.assertEqual(
                self.client.get("/pacientes/?buscar=Alvarez", headers=self.h_admin).status_code,
                200,
            )
        finally:
            event.remove(self.engine, "before_cursor_execute", capturar_sql)

        sql_paciente = [s for s in sentencias_sql if "from paciente" in s]
        self.assertGreater(len(sql_paciente), 0)
        for sql in sql_paciente:
            self.assertNotIn("paciente.estado", sql)
            self.assertNotIn("paciente.activo", sql)
            self.assertNotIn("paciente.id_especialista", sql)
            self.assertNotIn("paciente.eliminado", sql)

    def test_11_y_12_busqueda_por_nombre_y_por_dni(self) -> None:
        # 11. Búsqueda por nombre y apellido
        r_nom = self.client.get("/pacientes/?buscar=Carlos", headers=self.h_admin)
        self.assertEqual(r_nom.status_code, 200)
        self.assertEqual(len(r_nom.json()), 1)
        self.assertEqual(r_nom.json()[0]["num_dni"], "44445555")

        r_full = self.client.get("/pacientes/?buscar=Ana+Alvarez", headers=self.h_esp_datos)
        self.assertEqual(r_full.status_code, 200)
        self.assertEqual(len(r_full.json()), 1)
        self.assertEqual(r_full.json()[0]["nombres"], "Ana")

        # 12. Búsqueda por DNI
        r_dni = self.client.get("/pacientes/?buscar=77778888", headers=self.h_admin)
        self.assertEqual(r_dni.status_code, 200)
        self.assertEqual(len(r_dni.json()), 1)
        self.assertEqual(r_dni.json()[0]["apellidos"], "Mendoza")

        # Búsqueda por DNI de otro especialista no devuelve datos a especialista ajeno
        r_dni_ajeno = self.client.get("/pacientes/?buscar=77778888", headers=self.h_esp_datos)
        self.assertEqual(r_dni_ajeno.status_code, 200)
        self.assertEqual(r_dni_ajeno.json(), [])

    def test_13_crear_paciente_con_usuario_actual_permite_verlo_despues(self) -> None:
        nuevo = {
            "nombres": "Diego",
            "apellidos": "Salazar",
            "num_dni": "88889999",
            "sexo": "M",
            "celular": "988899999",
            "fecha_nacim": "1990-08-14",
        }
        r_post = self.client.post("/pacientes/", headers=self.h_esp_vacio, json=nuevo)
        self.assertEqual(r_post.status_code, 201)
        creado = r_post.json()
        self.assertEqual(creado["id_usuario"], 10)

        r_list = self.client.get("/pacientes/", headers=self.h_esp_vacio)
        self.assertEqual(r_list.status_code, 200)
        self.assertEqual(len(r_list.json()), 1)
        self.assertEqual(r_list.json()[0]["id_paciente"], creado["id_paciente"])
        self.assertEqual(r_list.json()[0]["num_dni"], "88889999")

    def test_14_logs_diagnosticos_no_contienen_datos_personales(self) -> None:
        with self.assertLogs("app.routers.pacientes", level=logging.INFO) as captura:
            r_adm = self.client.get("/pacientes/", headers=self.h_admin)
            self.assertEqual(r_adm.status_code, 200)

        texto_logs = "\n".join(captura.output)
        self.assertIn("rol=admin", texto_logs)
        self.assertIn("id_usuario=1", texto_logs)
        self.assertIn("tabla=paciente", texto_logs)
        self.assertIn("total_antes_filtro=3", texto_logs)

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

    def test_15_base_vacia_devuelve_lista_vacia(self) -> None:
        with self.TestingSessionLocal() as db:
            db.query(Paciente).delete()
            db.commit()

        r_adm = self.client.get("/pacientes/", headers=self.h_admin)
        self.assertEqual(r_adm.status_code, 200)
        self.assertEqual(r_adm.json(), [])

        r_esp = self.client.get("/pacientes/", headers=self.h_esp_datos)
        self.assertEqual(r_esp.status_code, 200)
        self.assertEqual(r_esp.json(), [])
