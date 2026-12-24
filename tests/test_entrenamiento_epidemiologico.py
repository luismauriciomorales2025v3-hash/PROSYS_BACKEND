import gzip
import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault("DATABASE_URL", "sqlite://")
os.environ.setdefault("SECRET_KEY", "test-secret-key-prosys-solo-pruebas")

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pgmpy.inference import VariableElimination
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
from app.models.rol import Rol
from app.models.usuario import Usuario
from app.models.usuario_rol import UsuarioRol
from app.services.arquitectura_modelos_bayesianos import (
    RUTA_MODELOS_PREDETERMINADA,
    RUTA_RAIZ_BACKEND,
    calcular_sha256_archivo,
)
from app.services.cohorte_susalud import COLUMNAS_COHORTE_CANONICA, COLUMNAS_ETIQUETAS_DOCE
from app.services.entrenamiento_epidemiologico import (
    MODELOS_CLINICOS_INTACTOS,
    PREDICTORES_BASE,
    RUTA_MODELOS_EPIDEMIOLOGICOS_DEFECTO,
    RUTA_MODELOS_EXPERIMENTALES_DEFECTO,
    RUTA_PARTICIONES_SUSALUD_DEFECTO,
    RUTA_REPORTES_ENTRENAMIENTO_DEFECTO,
    ajustar_regla_categorias_raras,
    aplicar_regla_categorias,
    capturar_estado_modelos_clinicos,
    comparar_estado_modelos_clinicos,
    ejecutar_entrenamiento_epidemiologico,
    entrenar_y_seleccionar_variante,
    evaluar_umbrales_en_validacion,
    inferir_evidencia_epidemiologica,
    seleccionar_prestacion_indice_por_paciente,
)

SHA256_CLINICOS = {
    "asma": "111fa343f25997c63e1a39c8b791cf3cd01839fc4abaee01958dded1c715feb1",
    "epoc": "f4d74ace679514a12253b4c523d1ac7a21ce68a7761c409076c6c855d181bfaa",
    "insuficiencia_respiratoria": "b19033dda3262f6553e98a8fe90ffc4a8235f89ce1d962d9d6a5548517d57c17",
    "neumonia": "12dc0d10b5e695602f569f54780f097d724a39d19ac6f5fc8061497c8adbafd0",
}


def _crear_cohorte_sintetica_completa(path_gz: Path, n_pacientes: int = 120) -> None:
    """Genera cohorte sintética aislada en tmp_path con múltiples prestaciones por paciente."""
    rng = np.random.default_rng(42)
    grupos_edad = ["0-11", "18-29", "30-44", "45-59", "60-74", "75+"]
    sexos = ["F", "M"]
    meses = ["09", "10", "11"]
    lotes = [
        ("PCM_BD_atenciones_tedef_2025_septiembre.csv", "2025-09", "09"),
        ("PCM_BD_atenciones_tedef_2025_octubre_v2.csv", "2025-10", "10"),
        ("PCM_BD_atenciones_tedef_2025_noviembre.csv", "2025-11", "11"),
        ("PCM_BD_atenciones_tedef_2025_diciembre_v2.csv", "2025-10", "10"),
    ]
    deps = ["LAMBAYEQUE", "AREQUIPA", "LIMA", "JUNIN"]

    filas = []
    for p_i in range(n_pacientes):
        pac_hash = f"HASH_PAC_TEST_{p_i:05d}"
        n_visitas = 1 if p_i % 3 != 0 else 2
        edad = grupos_edad[p_i % len(grupos_edad)]
        sexo = sexos[p_i % 2]
        dep = deps[p_i % len(deps)]
        for v_j in range(n_visitas):
            fuente, periodo, mes_str = lotes[(p_i + v_j) % len(lotes)]
            dia = 5 + ((p_i + v_j) % 20)
            fec = f"{periodo}-{dia:02d}"
            row = {col: "" for col in COLUMNAS_COHORTE_CANONICA}
            row.update(
                {
                    "paciente_hash": pac_hash,
                    "prestacion_id": f"202509_{p_i}_{v_j}",
                    "fecha_prestacion": fec,
                    "periodo": periodo,
                    "anio": "2025",
                    "mes": mes_str,
                    "edad": "35",
                    "grupo_edad": edad,
                    "sexo": sexo,
                    "departamento_afiliado": dep,
                    "departamento_ipress": "LIMA",
                    "tipo_afiliacion": "REGULAR",
                    "tipo_cobertura": "AMBULATORIO",
                    "subtipo_cobertura": "100",
                    "tipo_profesional": "MEDICO",
                    "codigo_cie10_original": "Z00.0",
                    "codigo_cie10_normalizado": "Z00.0",
                    "fuente_archivo": fuente,
                    "tipo_hospitalizacion": "DESCONOCIDO",
                    "tipo_egreso": "DESCONOCIDO",
                }
            )
            for col_dx in COLUMNAS_ETIQUETAS_DOCE:
                row[col_dx] = "0"
            # Señal fuerte por edad para bronquitis y distribución mínima para los demás
            if p_i < 24 and (edad in ("0-11", "30-44") or v_j == 1):
                row["dx_bronquitis_aguda"] = "1"
            if 24 <= p_i < 42:
                row["dx_laringitis_aguda"] = "1"
            if 42 <= p_i < 54:
                row["dx_covid_19"] = "1"
            if 54 <= p_i < 66:
                row["dx_fibrosis_pulmonar"] = "1"
            if 66 <= p_i < 78:
                row["dx_cancer_pulmon"] = "1"
            if 78 <= p_i < 88:
                row["dx_influenza"] = "1"
            if 88 <= p_i < 96:
                row["dx_bronquiectasias"] = "1"
            if 96 <= p_i < 104:
                row["dx_tuberculosis_pulmonar"] = "1"
            if 104 <= p_i < 112:
                row["dx_derrame_pleural"] = "1"
            if 112 <= p_i < 116:
                row["dx_embolia_pulmonar"] = "1"
            if 116 <= p_i < 119:
                row["dx_sdra"] = "1"
            if p_i == 119 and v_j == 0:
                row["dx_paro_respiratorio"] = "1"
            filas.append(row)

    df = pd.DataFrame(filas)[list(COLUMNAS_COHORTE_CANONICA)]
    path_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path_gz, "wt", encoding="utf-8") as f:
        df.to_csv(f, index=False, lineterminator="\n")


def test_01_seleccion_prestacion_indice_y_no_positivo_como_negativo():
    df = pd.DataFrame(
        [
            {"paciente_hash": "P1", "prestacion_id": "1", "fecha_prestacion": "2025-09-01", "periodo": "2025-09", "dx_cancer_pulmon": "0"},
            {"paciente_hash": "P1", "prestacion_id": "2", "fecha_prestacion": "2025-10-10", "periodo": "2025-10", "dx_cancer_pulmon": "1"},
            {"paciente_hash": "P1", "prestacion_id": "3", "fecha_prestacion": "2025-11-12", "periodo": "2025-11", "dx_cancer_pulmon": "1"},
            {"paciente_hash": "P2", "prestacion_id": "4", "fecha_prestacion": "2025-09-03", "periodo": "2025-09", "dx_cancer_pulmon": "0"},
            {"paciente_hash": "P2", "prestacion_id": "5", "fecha_prestacion": "2025-10-03", "periodo": "2025-10", "dx_cancer_pulmon": "0"},
        ]
    )
    res = seleccionar_prestacion_indice_por_paciente(df, "dx_cancer_pulmon")
    assert len(res) == 2
    p1 = res.loc[res["paciente_hash"] == "P1"].iloc[0]
    p2 = res.loc[res["paciente_hash"] == "P2"].iloc[0]
    # P1 entra únicamente con su primera positiva cronológica (2025-10-10), nunca con la negativa previa
    assert p1["fecha_prestacion"] == "2025-10-10"
    assert p1["dx_cancer_pulmon"] == "1"
    # P2 siempre negativo -> entra con su primera negativa cronológica (2025-09-03)
    assert p2["fecha_prestacion"] == "2025-09-03"
    assert p2["dx_cancer_pulmon"] == "0"


def test_02_umbral_seleccionado_sin_consultar_test():
    y_val = np.array([0, 0, 0, 1, 1, 0, 1, 0, 0, 1], dtype=np.int8)
    p_val = np.array([0.05, 0.1, 0.12, 0.8, 0.7, 0.2, 0.65, 0.08, 0.15, 0.75])
    u1 = evaluar_umbrales_en_validacion(y_val, p_val, permitir_umbral_operativo=True)
    # Evaluar nuevamente con misma validación debe producir umbral idéntico; test ni siquiera es parámetro de la función
    u2 = evaluar_umbrales_en_validacion(y_val, p_val, permitir_umbral_operativo=True)
    assert u1["umbral_seleccionado"] == u2["umbral_seleccionado"]
    assert u1["tipo_umbral"] == "UMBRAL_EPIDEMIOLOGICO_EXPERIMENTAL"

    u_bloq = evaluar_umbrales_en_validacion(y_val, p_val, permitir_umbral_operativo=False)
    assert u_bloq["umbral_seleccionado"] is None


def test_03_pipeline_aislado_determinista_cpd_inferencia_parcial_y_privacidad(tmp_path: Path):
    cohort_gz = tmp_path / "cohorte_sintetica.csv.gz"
    _crear_cohorte_sintetica_completa(cohort_gz, n_pacientes=120)

    out_1 = tmp_path / "run1"
    out_2 = tmp_path / "run2"

    res_1 = ejecutar_entrenamiento_epidemiologico(
        cohort_path=cohort_gz,
        partitions_dir=out_1 / "particiones",
        epi_dir=out_1 / "epi",
        exp_dir=out_1 / "exp",
        reports_dir=out_1 / "reports",
        seed=42,
        n_bootstrap=25,
        chunksize=50,
        force=True,
    )
    res_2 = ejecutar_entrenamiento_epidemiologico(
        cohort_path=cohort_gz,
        partitions_dir=out_2 / "particiones",
        epi_dir=out_2 / "epi",
        exp_dir=out_2 / "exp",
        reports_dir=out_2 / "reports",
        seed=42,
        n_bootstrap=25,
        chunksize=50,
        force=True,
    )

    assert res_1["codigo_salida"] == 0
    assert res_1["regresion_clinica"]["regresion_aprobada"] is True

    # Partición sin fuga por paciente
    part = res_1["resumen"]["particion"]
    assert part["interseccion_train_val"] == 0
    assert part["interseccion_train_test"] == 0
    assert part["interseccion_val_test"] == 0

    df_tr = pd.read_csv(out_1 / "particiones" / "pacientes_train.csv.gz", dtype=str)
    df_va = pd.read_csv(out_1 / "particiones" / "pacientes_validation.csv.gz", dtype=str)
    df_te = pd.read_csv(out_1 / "particiones" / "pacientes_test.csv.gz", dtype=str)
    assert set(df_tr["paciente_hash"]).isdisjoint(set(df_va["paciente_hash"]))
    assert set(df_tr["paciente_hash"]).isdisjoint(set(df_te["paciente_hash"]))
    assert set(df_va["paciente_hash"]).isdisjoint(set(df_te["paciente_hash"]))

    # Determinismo de métricas y partición con semilla 42
    assert (
        res_1["resumen"]["modelos"]["bronquitis_aguda"]["metricas_test"]["pr_auc"]
        == res_2["resumen"]["modelos"]["bronquitis_aguda"]["metricas_test"]["pr_auc"]
    )
    assert part["archivos"]["train"]["sha256"] == res_2["resumen"]["particion"]["archivos"]["train"]["sha256"]

    # paro_respiratorio sin PKL ni datos sintéticos
    paro_dir = out_1 / "exp" / "paro_respiratorio"
    assert list(paro_dir.glob("*.pkl")) == []
    diseno = json.loads((paro_dir / "diseno_tecnico.json").read_text(encoding="utf-8"))
    assert diseno["pkl_creado"] is False
    assert diseno["datos_sinteticos_generados"] is False

    # Cargar un PKL generado (de epi o exp) con joblib, verificar CPDs y check_model()
    pkls_bro = list((out_1 / "epi" / "bronquitis_aguda").glob("*.pkl")) + list(
        (out_1 / "exp" / "bronquitis_aguda").glob("*.pkl")
    )
    assert len(pkls_bro) == 1
    carpeta_bro = pkls_bro[0].parent
    bn_bro = joblib.load(pkls_bro[0])
    assert bn_bro.check_model() is True
    for cpd in bn_bro.get_cpds():
        vals = np.asarray(cpd.values, dtype=float)
        # Cada columna CPD suma 1.0 y no tiene ceros ni unos extremos (BDeu)
        assert np.all(vals > 0.0) and np.all(vals < 1.0)
        assert np.allclose(vals.sum(axis=0), 1.0, atol=1e-6)

    # Inferencia parcial con evidencias parciales y descarte de estado desconocido
    conf_bro = json.loads((carpeta_bro / "configuracion.json").read_text(encoding="utf-8"))
    inf_parcial = inferir_evidencia_epidemiologica(
        modelo=bn_bro,
        target="dx_bronquitis_aguda",
        evidencias={
            "grupo_edad": "0-11",
            "mes": "ESTADO_INEXISTENTE_99",
            "variable_ficticia": "X",
        },
        regla_categorias=conf_bro["regla_categorias"],
    )
    assert 0.0 < inf_parcial["probabilidad_presencia"] < 1.0
    assert inf_parcial["evidencias_utilizadas"] == {"grupo_edad": "0-11"}
    assert "mes" in inf_parcial["evidencias_descartadas"]
    assert "variable_ficticia" in inf_parcial["evidencias_descartadas"]

    # Privacidad: ningún artifacto ni reporte contiene HASH_PAC_TEST ni rutas absolutas
    for raiz_check in (out_1 / "epi", out_1 / "exp", out_1 / "reports"):
        for fpath in raiz_check.rglob("*"):
            if fpath.is_file() and fpath.suffix in (".json", ".csv", ".md", ".txt"):
                txt = fpath.read_text(encoding="utf-8")
                assert "HASH_PAC_TEST_" not in txt, f"Hash expuesto en {fpath.name}"
                assert str(tmp_path) not in txt, f"Ruta absoluta en {fpath.name}"
    man_part_txt = (out_1 / "particiones" / "manifest_particion.json").read_text(encoding="utf-8")
    assert "HASH_PAC_TEST_" not in man_part_txt
    assert str(tmp_path) not in man_part_txt


def test_04_artefactos_reales_y_regresion_cuatro_modelos_clinicos():
    # Verificar que los 4 PKL clínicos v1 no fueron modificados
    pkls_clin = sorted(RUTA_MODELOS_PREDETERMINADA.rglob("*.pkl"))
    assert len(pkls_clin) == 4
    for enf, sha_esp in SHA256_CLINICOS.items():
        ruta = RUTA_MODELOS_PREDETERMINADA / enf / f"modelo_{enf}_v1.pkl"
        assert calcular_sha256_archivo(ruta) == sha_esp
        assert joblib.load(ruta).check_model() is True

    # Particiones reales materializadas e ignoradas por Git con cero intersección
    man_part_path = RUTA_PARTICIONES_SUSALUD_DEFECTO / "manifest_particion.json"
    if man_part_path.exists():
        man_part = json.loads(man_part_path.read_text(encoding="utf-8"))
        assert man_part["interseccion_train_val"] == 0
        assert man_part["interseccion_train_test"] == 0
        assert man_part["interseccion_val_test"] == 0
        assert man_part["pacientes_train"] + man_part["pacientes_validation"] + man_part["pacientes_test"] == 728386

    for nombre_p in ("pacientes_train.csv.gz", "pacientes_validation.csv.gz", "pacientes_test.csv.gz"):
        ruta_p = RUTA_PARTICIONES_SUSALUD_DEFECTO / nombre_p
        if man_part_path.exists():
            assert ruta_p.exists()
        proc_ign = subprocess.run(
            ["git", "check-ignore", f"app/datasets/procesados/susalud/particiones/{nombre_p}"],
            cwd=str(RUTA_RAIZ_BACKEND),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_ign.returncode == 0

    # Verificar regresión clínica real guardada y resumen global
    reg_path = RUTA_REPORTES_ENTRENAMIENTO_DEFECTO / "regresion_modelos_clinicos.json"
    resumen_path = RUTA_REPORTES_ENTRENAMIENTO_DEFECTO / "resumen_entrenamiento_epidemiologico.json"
    assert reg_path.exists()
    assert resumen_path.exists()
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    assert reg["regresion_aprobada"] is True
    assert reg["sha256_identicos"] is True
    assert reg["max_abs_diff_global"] <= 1e-12

    # Carpetas obsoletas retiradas; informes históricos marcados como HISTORICO_NO_OPERATIVO
    raiz_backend = RUTA_REPORTES_ENTRENAMIENTO_DEFECTO.parents[1]
    assert not (raiz_backend / "app" / "modelos_bayesianos_epidemiologicos").exists()
    assert not (raiz_backend / "app" / "modelos_bayesianos_experimentales").exists()
    assert (RUTA_REPORTES_ENTRENAMIENTO_DEFECTO / "HISTORICO_NO_OPERATIVO.md").exists()

    # Privacidad estricta sobre reportes históricos conservados
    for carpeta in (RUTA_REPORTES_ENTRENAMIENTO_DEFECTO,):
        if not carpeta.exists():
            continue
        for fpath in carpeta.rglob("*"):
            if fpath.is_file() and fpath.suffix in (".json", ".csv", ".md", ".txt"):
                txt = fpath.read_text(encoding="utf-8")
                assert "C:\\" not in txt and "C:/" not in txt
                assert "Users\\" not in txt and "Users/" not in txt
                assert "NUMERO_DOC" not in txt
                assert "VNUMDOCIDEN" not in txt

    # Verificar endpoint clínico /diagnostico/inferir intacto (4 modelos clínicos únicamente)
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def _override_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    with TestingSessionLocal() as db:
        rol_esp = Rol(id_rol=2, nombre="especialista", descripcion="Especialista")
        db.add(rol_esp)
        usr = Usuario(email="esp_epi_test@prosys.pe", password_hash=cifrar_password("Esp12345!"), estado="aprobado")
        db.add(usr)
        db.flush()
        db.add(UsuarioRol(id_usuario=usr.id_usuario, id_rol=rol_esp.id_rol))
        db.commit()
        token = crear_token(usr.id_usuario)

    app.dependency_overrides[get_db] = _override_db
    try:
        cliente = TestClient(app)
        resp = cliente.post(
            "/diagnostico/inferir",
            headers={"Authorization": f"Bearer {token}"},
            json={"evidencias": {"grupo_edad": "65+", "disnea_cat": "SI", "spo2_cat": "<=91"}},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["cantidad_modelos_evaluados"] == 4
        assert set(body["resultados"].keys()) == set(MODELOS_CLINICOS_INTACTOS)
    finally:
        app.dependency_overrides.clear()

    # Flujos clínicos del Frontend mantienen separación estricta respecto a epidemiología SUSALUD
    frontend_dir = Path(os.getenv("PROSYS_FRONTEND_DIR", str(RUTA_RAIZ_BACKEND.parent / "Prosys_FRONTEND" / "Prosys_FRONTEND")))
    if frontend_dir.exists():
        proc_fe = subprocess.run(["git", "status", "--short"], cwd=str(frontend_dir), capture_output=True, text=True, check=False)
        for linea in proc_fe.stdout.splitlines():
            assert "utils/evidencias-bayesianas" not in linea, f"Archivo clínico base modificado en Frontend: {linea}"
        for carpeta_rel in (
            "src/app/pages/registro-consulta",
            "src/app/pages/diagnostico",
            "src/app/pages/diagnostico-conclusion",
            "src/app/pages/historial",
        ):
            carpeta = frontend_dir / carpeta_rel
            if not carpeta.exists():
                continue
            for fpath in carpeta.rglob("*"):
                if fpath.is_file() and fpath.suffix in (".ts", ".html"):
                    contenido = fpath.read_text(encoding="utf-8")
                    assert "EpidemiologiaService" not in contenido and "/epidemiologia" not in contenido, (
                        f"Módulo clínico mezcla flujo epidemiológico SUSALUD: {fpath.name}"
                    )
