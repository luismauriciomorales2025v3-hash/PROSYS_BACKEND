import os
import sys
from pathlib import Path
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
from app.models.rol import Rol
from app.models.usuario import Usuario
from app.models.usuario_rol import UsuarioRol
from app.services.arquitectura_modelos_bayesianos import (
    RUTA_MODELOS_PREDETERMINADA,
    RUTA_RAIZ_BACKEND,
    calcular_sha256_archivo,
)
from app.services.generador_datos_sinteticos_respiratorios import MODELOS_SINTETICOS_DOCE
from app.services.inferencia_epidemiologica import (
    ESTADO_MODULO_EPIDEMIOLOGICO,
    MODELOS_CLINICOS_ADMITIDOS,
)

SHA256_CLINICOS = {
    "asma": "111fa343f25997c63e1a39c8b791cf3cd01839fc4abaee01958dded1c715feb1",
    "epoc": "f4d74ace679514a12253b4c523d1ac7a21ce68a7761c409076c6c855d181bfaa",
    "insuficiencia_respiratoria": "b19033dda3262f6553e98a8fe90ffc4a8235f89ce1d962d9d6a5548517d57c17",
    "neumonia": "12dc0d10b5e695602f569f54780f097d724a39d19ac6f5fc8061497c8adbafd0",
}


def _crear_contexto_prueba():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def _override_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    with TestingSessionLocal() as db:
        rol_admin = Rol(id_rol=1, nombre="administrador", descripcion="Admin")
        rol_esp = Rol(id_rol=2, nombre="especialista", descripcion="Especialista")
        rol_otro = Rol(id_rol=3, nombre="auditor_externo", descripcion="Otro rol")
        db.add_all([rol_admin, rol_esp, rol_otro])

        u_admin = Usuario(email="adm_epi@prosys.pe", password_hash=cifrar_password("Adm12345!"), estado="aprobado")
        u_esp = Usuario(email="esp_epi@prosys.pe", password_hash=cifrar_password("Esp12345!"), estado="aprobado")
        u_pend = Usuario(email="pend_epi@prosys.pe", password_hash=cifrar_password("Pen12345!"), estado="pendiente")
        u_otro = Usuario(email="otro_epi@prosys.pe", password_hash=cifrar_password("Otr12345!"), estado="aprobado")
        db.add_all([u_admin, u_esp, u_pend, u_otro])
        db.flush()

        db.add_all([
            UsuarioRol(id_usuario=u_admin.id_usuario, id_rol=1),
            UsuarioRol(id_usuario=u_esp.id_usuario, id_rol=2),
            UsuarioRol(id_usuario=u_pend.id_usuario, id_rol=2),
            UsuarioRol(id_usuario=u_otro.id_usuario, id_rol=3),
        ])
        db.commit()

        tokens = {
            "admin": crear_token(u_admin.id_usuario),
            "esp": crear_token(u_esp.id_usuario),
            "pend": crear_token(u_pend.id_usuario),
            "otro": crear_token(u_otro.id_usuario),
        }

    app.dependency_overrides[get_db] = _override_db
    return TestClient(app), TestingSessionLocal, tokens


def test_01_a_16_integracion_epidemiologica_y_explorador_admin():
    cliente, SessionLocal, tokens = _crear_contexto_prueba()
    h_adm = {"Authorization": f"Bearer {tokens['admin']}"}
    h_esp = {"Authorization": f"Bearer {tokens['esp']}"}
    h_pend = {"Authorization": f"Bearer {tokens['pend']}"}
    h_otro = {"Authorization": f"Bearer {tokens['otro']}"}

    try:
        # 1. /diagnostico/inferir conserva exactamente los cuatro modelos clínicos
        r_clin = cliente.post(
            "/diagnostico/inferir",
            headers=h_esp,
            json={"evidencias": {"grupo_edad": "65+", "disnea_cat": "SI", "spo2_cat": "<=91"}},
        )
        assert r_clin.status_code == 200
        b_clin = r_clin.json()
        assert b_clin["cantidad_modelos_evaluados"] == 4
        assert set(b_clin["resultados"].keys()) == {"neumonia", "insuficiencia_respiratoria", "epoc", "asma"}
        assert {x["enfermedad"] for x in b_clin["ranking_probabilistico"]} == {"neumonia", "insuficiencia_respiratoria", "epoc", "asma"}

        # 2. Módulo epidemiológico heredado retirado (410 Gone HISTORICO_NO_OPERATIVO)
        with patch("joblib.load") as mock_load:
            r_epi_list = cliente.get("/epidemiologia/modelos", headers=h_esp)
            assert r_epi_list.status_code == 410
            assert ESTADO_MODULO_EPIDEMIOLOGICO in r_epi_list.json()["detail"]

            r_epi_det = cliente.get("/epidemiologia/modelos/cancer_pulmon", headers=h_adm)
            assert r_epi_det.status_code == 410
            assert ESTADO_MODULO_EPIDEMIOLOGICO in r_epi_det.json()["detail"]

            r_epi_inf = cliente.post(
                "/epidemiologia/inferir",
                headers=h_esp,
                json={"grupo_edad": "30-44", "sexo": "F", "mes": "11"},
            )
            assert r_epi_inf.status_code == 410
            assert ESTADO_MODULO_EPIDEMIOLOGICO in r_epi_inf.json()["detail"]
            mock_load.assert_not_called()

        # 3. Sin JWT -> 401
        assert cliente.get("/epidemiologia/modelos").status_code == 401
        assert cliente.post("/epidemiologia/inferir", json={"grupo_edad": "30-44", "sexo": "F", "mes": "11"}).status_code == 401

        # 4. Usuario no aprobado -> 401
        assert cliente.get("/epidemiologia/modelos", headers=h_pend).status_code == 401
        assert cliente.post("/epidemiologia/inferir", headers=h_pend, json={"grupo_edad": "30-44", "sexo": "F", "mes": "11"}).status_code == 401

        # 5. Rol no permitido -> 403
        assert cliente.get("/epidemiologia/modelos", headers=h_otro).status_code == 403
        assert cliente.post("/epidemiologia/inferir", headers=h_otro, json={"grupo_edad": "30-44", "sexo": "F", "mes": "11"}).status_code == 403

        # 6. Catálogo administrativo contiene exactamente 16 modelos vigentes (4 clínicos + 12 sintéticos)
        r_cat = cliente.get("/admin/modelos-probabilisticos/catalogo", headers=h_adm)
        assert r_cat.status_code == 200
        cat = r_cat.json()
        assert len(cat) == 16
        assert {item["tipo_categoria"] for item in cat} == {"clinico", "sintetico_experimental"}

        clinicos = [c for c in cat if c["tipo_categoria"] == "clinico"]
        sinteticos = [c for c in cat if c["tipo_categoria"] == "sintetico_experimental"]
        assert len(clinicos) == 4
        assert len(sinteticos) == 12
        assert {c["clave"] for c in clinicos} == set(MODELOS_CLINICOS_ADMITIDOS)
        assert {c["clave"] for c in sinteticos} == set(MODELOS_SINTETICOS_DOCE)
        assert len({c["clave"] for c in cat}) == 16

        # Filtros por categoría vigente funcionan; categorías obsoletas se rechazan (400)
        assert len(cliente.get("/admin/modelos-probabilisticos/catalogo?tipo=clinico", headers=h_adm).json()) == 4
        assert len(cliente.get("/admin/modelos-probabilisticos/catalogo?tipo=sintetico_experimental", headers=h_adm).json()) == 12
        for cat_obs in ("epidemiologico", "experimental", "bloqueado", "conceptual"):
            assert cliente.get(f"/admin/modelos-probabilisticos/catalogo?tipo={cat_obs}", headers=h_adm).status_code == 400
            assert cliente.get(f"/admin/modelos-probabilisticos/catalogo/{cat_obs}/influenza", headers=h_adm).status_code == 400
            assert cliente.get(f"/admin/modelos-probabilisticos/catalogo/{cat_obs}/influenza/cpds/grupo_edad", headers=h_adm).status_code == 400
            assert cliente.post(
                f"/admin/modelos-probabilisticos/catalogo/{cat_obs}/influenza/simular",
                headers=h_adm,
                json={"evidencias": {"grupo_edad": "60-74"}},
            ).status_code == 400

        # 7. Inspección, CPD y simulación sobre modelos vigentes (clínico y sintético)
        r_cli_det = cliente.get("/admin/modelos-probabilisticos/catalogo/clinico/neumonia", headers=h_adm)
        assert r_cli_det.status_code == 200
        assert r_cli_det.json()["uso_clinico"] is True
        assert r_cli_det.json()["ranking_clinico"] is True

        r_syn_det = cliente.get("/admin/modelos-probabilisticos/catalogo/sintetico_experimental/influenza", headers=h_adm)
        assert r_syn_det.status_code == 200
        syn_det = r_syn_det.json()
        assert syn_det["estado"] == "EXPERIMENTAL_EN_MEJORA"
        assert syn_det["origen_datos"] == "SINTETICO"
        assert syn_det["uso_clinico"] is False
        assert syn_det["permite_cpd"] is True
        assert syn_det["permite_simulacion"] is True

        r_syn_cpd = cliente.get("/admin/modelos-probabilisticos/catalogo/sintetico_experimental/influenza/cpds/grupo_edad", headers=h_adm)
        assert r_syn_cpd.status_code == 200
        assert r_syn_cpd.json()["variable"] == "grupo_edad"

        r_syn_sim = cliente.post(
            "/admin/modelos-probabilisticos/catalogo/sintetico_experimental/influenza/simular",
            headers=h_adm,
            json={"evidencias": {"grupo_edad": "60-74"}},
        )
        assert r_syn_sim.status_code == 200
        assert 0.0 < r_syn_sim.json()["probabilidad_presencia"] < 1.0

        # 8. Especialista NO puede inspeccionar ni simular modelos en el explorador administrativo
        assert cliente.get("/admin/modelos-probabilisticos/catalogo", headers=h_esp).status_code == 403
        assert cliente.get("/admin/modelos-probabilisticos/catalogo/sintetico_experimental/influenza", headers=h_esp).status_code == 403
        assert cliente.post(
            "/admin/modelos-probabilisticos/catalogo/sintetico_experimental/influenza/simular",
            headers=h_esp,
            json={"evidencias": {"grupo_edad": "60-74"}},
        ).status_code == 403

        # 9. Ninguna consulta o simulación administrativa crea filas en BD
        with SessionLocal() as db:
            assert db.query(Consulta).count() == 0
            assert db.query(DetalleConsulta).count() == 0

        # 10. Carpetas obsoletas retiradas del sistema y respuestas sin rutas locales absolutas
        assert not (RUTA_RAIZ_BACKEND / "app" / "modelos_bayesianos_epidemiologicos").exists()
        assert not (RUTA_RAIZ_BACKEND / "app" / "modelos_bayesianos_experimentales").exists()
        txt_cat = str(cat) + str(syn_det)
        assert "C:\\" not in txt_cat and "C:/" not in txt_cat and "Users\\" not in txt_cat and "Users/" not in txt_cat

        # 11. Cuatro modelos clínicos conservan SHA-256 e integridad
        for enf, sha_esp in SHA256_CLINICOS.items():
            assert calcular_sha256_archivo(RUTA_MODELOS_PREDETERMINADA / enf / f"modelo_{enf}_v1.pkl") == sha_esp

        # OpenAPI conserva rutas esperadas
        openapi_paths = set(app.openapi()["paths"].keys())
        assert {
            "/epidemiologia/modelos",
            "/epidemiologia/modelos/{modelo}",
            "/epidemiologia/inferir",
            "/admin/modelos-probabilisticos/catalogo",
        }.issubset(openapi_paths)
    finally:
        app.dependency_overrides.clear()
