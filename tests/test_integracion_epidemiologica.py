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
from app.services.inferencia_epidemiologica import (
    MODELOS_EPIDEMIOLOGICOS_ADMITIDOS,
    RUTA_MODELOS_EPIDEMIOLOGICOS_DEFECTO,
    RUTA_MODELOS_EXPERIMENTALES_DEFECTO,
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

        # 2. /epidemiologia/modelos devuelve exactamente los cuatro modelos operativos aprobados
        r_epi_list = cliente.get("/epidemiologia/modelos", headers=h_esp)
        assert r_epi_list.status_code == 200
        lista_epi = r_epi_list.json()
        assert len(lista_epi) == 4
        assert [m["modelo_id"] for m in lista_epi] == list(MODELOS_EPIDEMIOLOGICOS_ADMITIDOS)

        # 3. Sin JWT -> 401
        assert cliente.get("/epidemiologia/modelos").status_code == 401
        assert cliente.post("/epidemiologia/inferir", json={"grupo_edad": "30-44", "sexo": "F", "mes": "11"}).status_code == 401

        # 4. Usuario no aprobado -> 401
        assert cliente.get("/epidemiologia/modelos", headers=h_pend).status_code == 401
        assert cliente.post("/epidemiologia/inferir", headers=h_pend, json={"grupo_edad": "30-44", "sexo": "F", "mes": "11"}).status_code == 401

        # 5. Rol no permitido -> 403
        assert cliente.get("/epidemiologia/modelos", headers=h_otro).status_code == 403
        assert cliente.post("/epidemiologia/inferir", headers=h_otro, json={"grupo_edad": "30-44", "sexo": "F", "mes": "11"}).status_code == 403

        # 6, 7 y 8. Inferencia real, descarte de desconocidos y tratamiento especial de cáncer pulmonar
        r_inf = cliente.post(
            "/epidemiologia/inferir",
            headers=h_esp,
            json={
                "grupo_edad": "30-44",
                "sexo": "F",
                "mes": "ESTADO_DESCONOCIDO",
                "campo_extra": "INEXISTENTE",
            },
        )
        assert r_inf.status_code == 200
        b_inf = r_inf.json()
        assert b_inf["tipo_resultado"] == "EPIDEMIOLOGICO_EXPERIMENTAL"
        assert "no constituye diagnóstico" in b_inf["advertencia_general"].lower()
        assert len(b_inf["modelos"]) == 4

        por_id = {m["modelo_id"]: m for m in b_inf["modelos"]}
        for mid in MODELOS_EPIDEMIOLOGICOS_ADMITIDOS:
            m = por_id[mid]
            assert 0.0 < m["probabilidad"] < 1.0
            assert m["prevalencia_referencia"] > 0.0
            assert m["evidencias_utilizadas"] == {"grupo_edad": "30-44", "sexo": "F"}
            vars_desc = {e["variable"] for e in m["evidencias_descartadas"]}
            assert {"mes", "campo_extra"}.issubset(vars_desc)
            # No lenguaje clínico prohibido
            txt_m = str(m).lower()
            for prohib in ("diagnóstico confirmado", "enfermedad detectada", "condición principal detectada", "riesgo clínico"):
                assert prohib not in txt_m

        # 8. Cáncer pulmonar no devuelve umbral operativo ni señal positiva/negativa
        cancer = por_id["cancer_pulmon"]
        assert cancer["umbral_operativo"] is None
        assert cancer["estado_umbral"] == "PENDIENTE_REVISION"
        assert cancer["supera_umbral_experimental"] is None
        assert cancer["etiqueta_umbral"] is None

        # Detalle de cáncer también respeta umbral_operativo = None
        r_det_can = cliente.get("/epidemiologia/modelos/cancer_pulmon", headers=h_adm)
        assert r_det_can.status_code == 200
        assert r_det_can.json()["umbral_operativo"] is None
        assert r_det_can.json()["estado_umbral"] == "PENDIENTE_REVISION"

        # 9 y 10. No se crean consultas ni detalles en BD / Supabase tras inferir o simular
        with SessionLocal() as db:
            assert db.query(Consulta).count() == 0
            assert db.query(DetalleConsulta).count() == 0

        # 11. Experimentales, bloqueados y conceptual NO aparecen en endpoint operativo
        for prohibido_op in ("fibrosis_pulmonar", "influenza", "embolia_pulmonar", "sdra", "paro_respiratorio"):
            assert cliente.get(f"/epidemiologia/modelos/{prohibido_op}", headers=h_adm).status_code == 404

        # 12. Administrador puede inspeccionar los 16 modelos y simular experimentales
        r_cat = cliente.get("/admin/modelos-probabilisticos/catalogo", headers=h_adm)
        assert r_cat.status_code == 200
        cat = r_cat.json()
        assert len(cat) == 16
        assert {c["clave"] for c in cat if c["tipo_categoria"] == "experimental"} == {
            "fibrosis_pulmonar",
            "influenza",
            "bronquiectasias",
            "tuberculosis_pulmonar",
            "derrame_pleural",
        }

        r_exp_det = cliente.get("/admin/modelos-probabilisticos/catalogo/experimental/influenza", headers=h_adm)
        assert r_exp_det.status_code == 200
        assert r_exp_det.json()["permite_simulacion"] is True

        r_exp_sim = cliente.post(
            "/admin/modelos-probabilisticos/catalogo/experimental/influenza/simular",
            headers=h_adm,
            json={"evidencias": {"grupo_edad": "0-11", "sexo": "M", "mes": "09"}},
        )
        assert r_exp_sim.status_code == 200
        assert 0.0 < r_exp_sim.json()["probabilidad_presencia"] < 1.0

        # Bloqueados permiten CPD/estructura, pero rechazan simulación (400)
        r_bloq_det = cliente.get("/admin/modelos-probabilisticos/catalogo/bloqueado/embolia_pulmonar", headers=h_adm)
        assert r_bloq_det.status_code == 200
        assert r_bloq_det.json()["permite_cpd"] is True
        assert r_bloq_det.json()["permite_simulacion"] is False
        assert cliente.post(
            "/admin/modelos-probabilisticos/catalogo/bloqueado/embolia_pulmonar/simular",
            headers=h_adm,
            json={"evidencias": {"grupo_edad": "60-74"}},
        ).status_code == 400

        # 13. Especialista NO puede inspeccionar ni simular modelos administrativos/experimentales
        assert cliente.get("/admin/modelos-probabilisticos/catalogo", headers=h_esp).status_code == 403
        assert cliente.get("/admin/modelos-probabilisticos/catalogo/experimental/influenza", headers=h_esp).status_code == 403
        assert cliente.post(
            "/admin/modelos-probabilisticos/catalogo/experimental/influenza/simular",
            headers=h_esp,
            json={"evidencias": {"grupo_edad": "0-11"}},
        ).status_code == 403

        # 14. Paro respiratorio no intenta cargar PKL (y rechaza CPD/simulador)
        with patch("app.services.inferencia_epidemiologica.joblib.load") as mock_load:
            r_paro = cliente.get("/admin/modelos-probabilisticos/catalogo/conceptual/paro_respiratorio", headers=h_adm)
            assert r_paro.status_code == 200
            b_paro = r_paro.json()
            assert b_paro["tiene_pkl"] is False
            assert b_paro["permite_cpd"] is False
            assert b_paro["permite_simulacion"] is False
            assert b_paro["diseno_conceptual"]["pacientes_reales"] == 2
            mock_load.assert_not_called()

        assert cliente.get(
            "/admin/modelos-probabilisticos/catalogo/conceptual/paro_respiratorio/cpds/dx_paro_respiratorio",
            headers=h_adm,
        ).status_code == 400
        assert cliente.post(
            "/admin/modelos-probabilisticos/catalogo/conceptual/paro_respiratorio/simular",
            headers=h_adm,
            json={"evidencias": {}},
        ).status_code == 400
        assert list((RUTA_MODELOS_EXPERIMENTALES_DEFECTO / "paro_respiratorio").glob("*.pkl")) == []

        # 15. Hash SHA-256 coincide con sha256.txt y sin rutas absolutas en respuestas
        for mid in MODELOS_EPIDEMIOLOGICOS_ADMITIDOS:
            r_det = cliente.get(f"/epidemiologia/modelos/{mid}", headers=h_adm)
            assert r_det.status_code == 200
            det = r_det.json()
            assert det["archivo_pkl"]["sha256_coincide_txt"] is True
            txt_det = str(det)
            assert "C:\\" not in txt_det and "C:/" not in txt_det and "luism" not in txt_det

        # 16. Cuatro modelos clínicos conservan SHA-256 e integridad
        for enf, sha_esp in SHA256_CLINICOS.items():
            assert calcular_sha256_archivo(RUTA_MODELOS_PREDETERMINADA / enf / f"modelo_{enf}_v1.pkl") == sha_esp

        # OpenAPI contiene rutas requeridas
        openapi_paths = set(app.openapi()["paths"].keys())
        assert {
            "/epidemiologia/modelos",
            "/epidemiologia/modelos/{modelo}",
            "/epidemiologia/inferir",
        }.issubset(openapi_paths)
    finally:
        app.dependency_overrides.clear()
