import os
import unittest

os.environ.setdefault("DATABASE_URL", "sqlite://")
os.environ.setdefault("SECRET_KEY", "test-secret-key-prosys-solo-pruebas")

from fastapi import HTTPException
from sqlalchemy import create_engine, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@compiles(JSONB, "sqlite")
def _compilar_jsonb(type_, compiler, **kw):
    return "JSON"


import app.models  # noqa: F401
from app.core.dependencies import exigir_admin_o_especialista
from app.core.security import cifrar_password
from app.database import Base
from app.models.rol import Rol
from app.models.usuario import Usuario
from app.models.usuario_rol import UsuarioRol
from app.routers.admin import crear_estudiante
from app.schemas.admin import CrearEstudianteRequest


class VistaEstudianteTestCase(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
        )
        Base.metadata.create_all(bind=self.engine)
        with self.engine.begin() as conexion:
            conexion.execute(text("""
                CREATE TRIGGER auditoria_accion_valida
                BEFORE INSERT ON auditoria
                WHEN NEW.accion NOT IN ('aprobado', 'rechazado')
                BEGIN SELECT RAISE(ABORT, 'accion no permitida'); END
            """))
        self.session_factory = sessionmaker(bind=self.engine)

    def tearDown(self):
        self.engine.dispose()

    def test_admin_crea_estudiante_sin_permisos_clinicos(self):
        with self.session_factory() as db:
            db.add(Rol(id_rol=1, nombre="admin", descripcion="Administrador"))
            admin = Usuario(
                email="admin@prosys.pe",
                password_hash=cifrar_password("ClaveSegura123"),
                estado="aprobado",
            )
            db.add(admin)
            db.flush()
            db.add(UsuarioRol(id_usuario=admin.id_usuario, id_rol=1))
            db.commit()

            respuesta = crear_estudiante(
                CrearEstudianteRequest(
                    email="alumno@prosys.pe",
                    password_temporal="ClaveTemporal123",
                ),
                admin,
                db,
            )
            self.assertEqual(respuesta.rol, "estudiante")
            self.assertEqual(respuesta.estado, "aprobado")
            self.assertIsNone(respuesta.nombres)

            estudiante = db.query(Usuario).filter(Usuario.email == "alumno@prosys.pe").one()
            with self.assertRaises(HTTPException) as error:
                exigir_admin_o_especialista(estudiante)
            self.assertEqual(error.exception.status_code, 403)
