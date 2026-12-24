import gzip
import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault("DATABASE_URL", "sqlite://")
os.environ.setdefault("SECRET_KEY", "test-secret-key-prosys-solo-pruebas")

import joblib
import pandas as pd
import pytest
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
from app.models.build_respiratory_cohort import main as cli_fase2b_main
from app.models.rol import Rol
from app.models.usuario import Usuario
from app.models.usuario_rol import UsuarioRol
from app.services.arquitectura_modelos_bayesianos import (
    RUTA_CATALOGO_PREDETERMINADO,
    RUTA_DATASET_PREDETERMINADA,
    RUTA_MODELOS_PREDETERMINADA,
    RUTA_RAIZ_BACKEND,
    calcular_sha256_archivo,
)
from app.services.constructor_cohorte_respiratoria import (
    ESTADOS_TEMPERATURA_V1,
    ESTADOS_TEMPERATURA_V2,
    MOTIVO_BLOQUEO_FUENTES,
    RUTA_REPORTES_FASE2B_PREDETERMINADA,
    VARIABLES_PROBABLEMENTE_AUSENTES,
    TransformadorCategoriasClinicas,
    construir_cohorte_respiratoria_fase2b,
    prevalidar_cohorte_fase2b,
)
from app.services.inferencia_bayesiana import (
    inferir_enfermedad,
    inferir_todas_las_enfermedades,
)
from app.services.integracion_datos_clinicos import (
    GeneradorEtiquetasRespiratorias,
    NormalizadorCodigoCIE10,
)


SHA256_V1_ESPERADO = "95335605a9d7775a4784c04c5c4d61329d57d5e98166d2b7732705c8811f379f"
SHA256_PKLS_ESPERADOS = {
    "asma": "111fa343f25997c63e1a39c8b791cf3cd01839fc4abaee01958dded1c715feb1",
    "epoc": "f4d74ace679514a12253b4c523d1ac7a21ce68a7761c409076c6c855d181bfaa",
    "insuficiencia_respiratoria": "b19033dda3262f6553e98a8fe90ffc4a8235f89ce1d962d9d6a5548517d57c17",
    "neumonia": "12dc0d10b5e695602f569f54780f097d724a39d19ac6f5fc8061497c8adbafd0",
}
MODELOS_PRESERVADOS = ("neumonia", "insuficiencia_respiratoria", "epoc", "asma")
CANDIDATOS_NUEVOS = (
    "bronquitis_aguda",
    "influenza",
    "covid_19",
    "tuberculosis_pulmonar",
    "bronquiectasias",
    "derrame_pleural",
    "fibrosis_pulmonar",
    "embolia_pulmonar",
    "cancer_pulmon",
    "sdra",
    "laringitis_aguda",
    "paro_respiratorio",
)


def _cargar_catalogo() -> dict:
    return json.loads(RUTA_CATALOGO_PREDETERMINADO.read_text(encoding="utf-8"))


def _escribir_gz(ruta: Path, df: pd.DataFrame) -> Path:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(ruta, "wt", encoding="utf-8", newline="") as f:
        df.to_csv(f, index=False)
    return ruta


def _crear_fuentes_validas_pequenas(base: Path) -> dict[str, Path]:
    hosp = base / "data_tmp" / "hosp"
    ed = base / "data_tmp" / "ed"
    patients = pd.DataFrame(
        [
            {"subject_id": 50001, "gender": "M", "anchor_age": 62, "anchor_year": 2020},
            {"subject_id": 50002, "gender": "F", "anchor_age": 48, "anchor_year": 2020},
        ]
    )
    admissions = pd.DataFrame(
        [
            {
                "subject_id": 50001,
                "hadm_id": 60001,
                "admittime": "2020-05-01 09:00:00",
                "dischtime": "2020-05-03 12:00:00",
            },
            {
                "subject_id": 50001,
                "hadm_id": 60002,
                "admittime": "2022-03-01 11:00:00",
                "dischtime": "2022-03-04 14:00:00",
            },
            {
                "subject_id": 50002,
                "hadm_id": 60003,
                "admittime": "2022-04-10 10:00:00",
                "dischtime": "2022-04-12 12:00:00",
            },
        ]
    )
    edstays = pd.DataFrame(
        [
            {
                "subject_id": 50001,
                "hadm_id": 60002,
                "stay_id": 70001,
                "intime": "2022-03-01 10:00:00",
                "outtime": "2022-03-01 16:00:00",
                "gender": "M",
            },
            {
                "subject_id": 50002,
                "hadm_id": 60003,
                "stay_id": 70002,
                "intime": "2022-04-10 09:00:00",
                "outtime": "2022-04-10 14:00:00",
                "gender": "F",
            },
        ]
    )
    triage = pd.DataFrame(
        [
            {
                "subject_id": 50001,
                "stay_id": 70001,
                "temperature": 102.2,
                "heartrate": 108,
                "resprate": 24,
                "o2sat": 92,
                "sbp": 115,
                "dbp": 72,
                "chiefcomplaint": "Cough and dyspnea",
            },
            {
                "subject_id": 50002,
                "stay_id": 70002,
                "temperature": 98.6,
                "heartrate": 84,
                "resprate": 18,
                "o2sat": 98,
                "sbp": 122,
                "dbp": 76,
                "chiefcomplaint": "Cough",
            },
        ]
    )
    diagnoses = pd.DataFrame(
        [
            {"subject_id": 50001, "hadm_id": 60001, "icd_code": "J44.1", "icd_version": 10},
            {"subject_id": 50001, "hadm_id": 60002, "icd_code": "J20.9", "icd_version": 10},
            {"subject_id": 50001, "hadm_id": 60002, "icd_code": "I26.9", "icd_version": 10},
            {"subject_id": 50002, "hadm_id": 60003, "icd_code": "486", "icd_version": 9},
        ]
    )
    dictionary = pd.DataFrame(
        [
            {"icd_code": "J44.1", "icd_version": 10, "long_title": "COPD exacerbation"},
            {"icd_code": "J20.9", "icd_version": 10, "long_title": "Acute bronchitis"},
            {"icd_code": "I26.9", "icd_version": 10, "long_title": "Pulmonary embolism"},
        ]
    )
    return {
        "patients": _escribir_gz(hosp / "patients.csv.gz", patients),
        "admissions": _escribir_gz(hosp / "admissions.csv.gz", admissions),
        "diagnoses": _escribir_gz(hosp / "diagnoses_icd.csv.gz", diagnoses),
        "dictionary": _escribir_gz(hosp / "d_icd_diagnoses.csv.gz", dictionary),
        "edstays": _escribir_gz(ed / "edstays.csv.gz", edstays),
        "triage": _escribir_gz(ed / "triage.csv.gz", triage),
        "vitalsign": None,
    }


def _cliente_prueba() -> tuple[TestClient, str, str]:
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
        rol_adm = Rol(id_rol=1, nombre="admin", descripcion="Administrador")
        rol_esp = Rol(id_rol=2, nombre="especialista", descripcion="Especialista")
        db.add_all([rol_adm, rol_esp])
        db.flush()

        usr_adm = Usuario(
            email="admin_2b@test.local",
            password_hash=cifrar_password("Admin1234!"),
            estado="aprobado",
        )
        usr_esp = Usuario(
            email="esp_2b@test.local",
            password_hash=cifrar_password("Esp123456!"),
            estado="aprobado",
        )
        db.add_all([usr_adm, usr_esp])
        db.flush()

        db.add_all(
            [
                UsuarioRol(id_usuario=usr_adm.id_usuario, id_rol=rol_adm.id_rol),
                UsuarioRol(id_usuario=usr_esp.id_usuario, id_rol=rol_esp.id_rol),
            ]
        )
        db.commit()
        token_adm = crear_token(usr_adm.id_usuario)
        token_esp = crear_token(usr_esp.id_usuario)

    app.dependency_overrides[get_db] = _override_db
    return TestClient(app), token_adm, token_esp


# --- FASE J (1 a 5): Catálogo y PKLs ---
def test_01_a_05_catalogo_estructura_preservados_candidatos_y_pkls():
    cat = _cargar_catalogo()
    assert cat["nombre_catalogo"] == "Condiciones respiratorias y cardiorrespiratorias priorizadas"
    assert set(cat["capitulos_cie10_incluidos"].keys()) == {"A", "C", "I", "J", "R", "U"}

    enfermedades = cat["enfermedades"]
    # 1. Catálogo total == 16
    assert len(enfermedades) == 16

    # 2. Preservados == 4 y 3. Candidatos == 12
    preservados = {k: v for k, v in enfermedades.items() if v.get("tipo") == "preservado"}
    candidatos = {k: v for k, v in enfermedades.items() if v.get("tipo") == "candidato"}
    assert set(preservados.keys()) == set(MODELOS_PRESERVADOS)
    assert set(candidatos.keys()) == set(CANDIDATOS_NUEVOS)

    campos_minimos = {
        "modelo_id",
        "nombre",
        "familia_cie10",
        "codigos_incluidos",
        "etiqueta_objetivo",
        "tipo",
        "estado",
        "conteos_disponibles",
        "entrenable",
        "poblacion_objetivo",
        "variables_esenciales",
        "fuentes_requeridas",
        "limitaciones",
    }
    for k, v in enfermedades.items():
        assert campos_minimos.issubset(v.keys()), f"Faltan campos mínimos en {k}"
        assert v["modelo_id"] == k
        assert v["conteos_disponibles"] is False
        assert v["entrenable"] == "NO_DETERMINADO"

    for k, v in preservados.items():
        assert v["estado"] == "PRESERVADO_FASE1"
        assert "artefactos_v1_preservados" in v
        for ruta_rel in v["artefactos_v1_preservados"].values():
            assert (RUTA_RAIZ_BACKEND / ruta_rel).exists()

    for k, v in candidatos.items():
        assert v["estado"] == "BLOQUEADO_POR_FUENTE"
        assert "artefactos_v1_preservados" not in v
        assert ".pkl" not in json.dumps(v)

    # 4. PKL clínicos existentes en app/modelos_bayesianos == 4 (sin contaminación de modelos epidemiológicos)
    pkls_en_modelos = sorted(RUTA_MODELOS_PREDETERMINADA.rglob("*.pkl"))
    assert len(pkls_en_modelos) == 4
    assert sorted(p.parent.name for p in pkls_en_modelos) == [
        "asma",
        "epoc",
        "insuficiencia_respiratoria",
        "neumonia",
    ]


# --- FASE J (6 y 7): Bloqueo efectivo en inferencia clínica y simulación administrativa ---
def test_06_y_07_candidatos_bloqueados_fuera_de_inferencia_y_simulacion():
    cliente, token_adm, token_esp = _cliente_prueba()
    try:
        # 6. POST /diagnostico/inferir solo evalúa los 4 modelos preservados
        resp_inf = cliente.post(
            "/diagnostico/inferir",
            headers={"Authorization": f"Bearer {token_esp}"},
            json={"evidencias": {"grupo_edad": "65+", "disnea_cat": "SI", "spo2_cat": "<=91"}},
        )
        assert resp_inf.status_code == 200
        body = resp_inf.json()
        assert body["cantidad_modelos_evaluados"] == 4
        assert set(body["resultados"].keys()) == set(MODELOS_PRESERVADOS)
        ranking_ids = {item["enfermedad"] for item in body["ranking_probabilistico"]}
        assert ranking_ids == set(MODELOS_PRESERVADOS)
        assert not (ranking_ids & set(CANDIDATOS_NUEVOS))

        # 7. Ningún candidato bloqueado entra en simulación ni listado administrativo de PKL
        resp_list = cliente.get(
            "/admin/modelos-probabilisticos",
            headers={"Authorization": f"Bearer {token_adm}"},
        )
        assert resp_list.status_code == 200
        claves_admin = {item["clave"] for item in resp_list.json()}
        assert claves_admin == set(MODELOS_PRESERVADOS)

        for cand_id in CANDIDATOS_NUEVOS:
            resp_sim = cliente.post(
                f"/admin/modelos-probabilisticos/{cand_id}/simular",
                headers={"Authorization": f"Bearer {token_adm}"},
                json={"evidencias": {"grupo_edad": "40-64"}},
            )
            assert resp_sim.status_code == 404
    finally:
        app.dependency_overrides.clear()


# --- FASE B: Coincidencia positiva y negativa exacta por código para los 12 candidatos ---
@pytest.mark.parametrize(
    ("candidato", "codigo_pos", "codigo_neg"),
    [
        ("bronquitis_aguda", "J20.9", "J40"),
        ("influenza", "J10.1", "J06.9"),
        ("covid_19", "U07.1", "U07.0"),
        ("tuberculosis_pulmonar", "A15.0", "A17.0"),
        ("bronquiectasias", "J47.1", "J42"),
        ("derrame_pleural", "J90", "J93.0"),
        ("fibrosis_pulmonar", "J84.10", "J84.0"),
        ("embolia_pulmonar", "I26.9", "Z86.711"),
        ("cancer_pulmon", "C34.9", "Z85.118"),
        ("sdra", "J80", "P22.0"),
        ("laringitis_aguda", "J04.0", "J37.0"),
        ("paro_respiratorio", "R09.2", "R09.02"),
    ],
)
def test_fase_b_coincidencia_positiva_y_negativa_cie10_12_candidatos(
    candidato: str, codigo_pos: str, codigo_neg: str
):
    norm = NormalizadorCodigoCIE10(_cargar_catalogo())
    reg_pos = norm.normalizar_registro_codigo(codigo_pos, 10)
    reg_neg = norm.normalizar_registro_codigo(codigo_neg, 10)
    assert reg_pos["es_icd10_valido"] is True
    assert norm.evaluar_codigo_para_enfermedad(reg_pos["codigo_compacto"], 10, candidato)["coincide"] is True
    assert norm.evaluar_codigo_para_enfermedad(reg_neg["codigo_compacto"], 10, candidato)["coincide"] is False


# --- FASE J (8 y 9): Representación de conteos bloqueados como null/false ---
def test_08_y_09_conteos_ausentes_null_y_conteos_disponibles_false(tmp_path: Path):
    out_csv = tmp_path / "no_existe" / "prosys_cohorte_respiratoria_v2.csv"
    rep_dir = tmp_path / "rep_bloqueado"
    rc = cli_fase2b_main(
        [
            "--patients", str(tmp_path / "missing_patients.csv.gz"),
            "--admissions", str(tmp_path / "missing_admissions.csv.gz"),
            "--diagnoses", str(tmp_path / "missing_diagnoses.csv.gz"),
            "--dictionary", str(tmp_path / "missing_dict.csv.gz"),
            "--edstays", str(tmp_path / "missing_edstays.csv.gz"),
            "--triage", str(tmp_path / "missing_triage.csv.gz"),
            "--vitalsign", str(tmp_path / "missing_vitalsign.csv.gz"),
            "--output", str(out_csv),
            "--reports-dir", str(rep_dir),
            "--force",
        ]
    )
    assert rc == 2
    assert not out_csv.exists()

    tam = json.loads((rep_dir / "tamaño_cohorte.json").read_text(encoding="utf-8"))
    assert tam["estado_general"] == "BLOQUEADO_POR_FUENTE"
    assert tam["conteos_disponibles"] is False
    assert tam["motivo_bloqueo"] == MOTIVO_BLOQUEO_FUENTES
    assert tam["pacientes_unicos"] is None
    assert tam["atenciones_unicas"] is None

    rank = json.loads((rep_dir / "ranking_modelos.json").read_text(encoding="utf-8"))
    assert rank["conteos_disponibles"] is False
    assert rank["modelos_entrenables"] is None
    assert len(rank["ranking"]) == 16
    for item in rank["ranking"]:
        assert item["posicion"] is None
        assert item["positivos"] is None
        assert item["negativos"] is None
        assert item["desconocidos"] is None
        assert item["pacientes_unicos"] is None
        assert item["atenciones_unicas"] is None
        assert item["conteos_disponibles"] is False
        assert item["entrenable"] == "NO_DETERMINADO"

    dist = json.loads((rep_dir / "distribucion_diagnosticos.json").read_text(encoding="utf-8"))
    assert dist["conteos_disponibles"] is False
    assert dist["icd10_encontrados"] is None
    assert dist["filas_icd9_separadas"] is None

    csv_raw = pd.read_csv(rep_dir / "pacientes_por_modelo.csv", dtype=str, keep_default_na=False)
    assert len(csv_raw) == 16
    assert set(csv_raw["conteos_disponibles"]) == {"false"}
    assert set(csv_raw["positivos"]) == {""}
    assert set(csv_raw["negativos"]) == {""}
    assert set(csv_raw["pacientes_unicos"]) == {""}

    # Fase H: matriz de variables con cobertura_real null y olas I
    cal = json.loads((rep_dir / "calidad_variables.json").read_text(encoding="utf-8"))
    assert cal["conteos_disponibles"] is False
    assert len(cal["matriz_disponibilidad_variables"]) > 0
    assert all(m["cobertura_real"] is None for m in cal["matriz_disponibilidad_variables"])
    assert len(cal["variables_probablemente_ausentes"]) == len(VARIABLES_PROBABLEMENTE_AUSENTES) == 15

    olas = rank["orden_evaluacion_futura_olas"]
    assert olas["OLA_1"] == ["bronquitis_aguda", "influenza", "covid_19", "laringitis_aguda"]
    assert olas["OLA_2"] == ["bronquiectasias", "fibrosis_pulmonar", "tuberculosis_pulmonar", "cancer_pulmon"]
    assert olas["OLA_3"] == ["derrame_pleural", "embolia_pulmonar", "sdra", "paro_respiratorio"]


# --- FASE J (10 a 15): ICD-9 -> NA, ICD-10 múltiples etiquetas, joins y antecedentes temporales ---
def test_10_a_15_etiquetas_icd9_na_multietiqueta_joins_y_antecedentes(tmp_path: Path):
    fuentes = _crear_fuentes_validas_pequenas(tmp_path)
    out_csv = tmp_path / "out" / "prosys_cohorte_respiratoria_v2.csv"
    rep_dir = tmp_path / "rep"
    res = construir_cohorte_respiratoria_fase2b(
        patients_path=fuentes["patients"],
        admissions_path=fuentes["admissions"],
        diagnoses_path=fuentes["diagnoses"],
        dictionary_path=fuentes["dictionary"],
        edstays_path=fuentes["edstays"],
        triage_path=fuentes["triage"],
        vitalsign_path=fuentes["vitalsign"],
        output_path=out_csv,
        reports_dir=rep_dir,
        force=True,
    )
    assert res["estado_general"] == "COMPLETADO_CON_DATOS_REALES"
    df = pd.read_csv(out_csv, keep_default_na=True, na_values=["NA"])

    # 13. Separación por subject_id y stay_id (1 fila por stay_id)
    assert df["stay_id"].is_unique
    assert len(df) == 2

    # 11 y 12. ICD-10 produce múltiples etiquetas positivas independientes en una misma atención
    fila_1 = df.loc[df["stay_id"] == 70001].iloc[0]
    assert fila_1["dx_bronquitis_aguda"] == 1
    assert fila_1["dx_embolia_pulmonar"] == 1
    # 14. No fuga entre admisiones (J44.1 estuvo en admisión previa 60001, NO en 60002)
    assert fila_1["dx_epoc"] == 0
    # 15. Antecedente previo con tiempo anterior (< intime)
    assert fila_1["ant_epoc"] == "SI"

    # 10. ICD-9 produce etiqueta NA (no negativo)
    fila_2 = df.loc[df["stay_id"] == 70002].iloc[0]
    assert pd.isna(fila_2["dx_neumonia"])
    assert pd.isna(fila_2["dx_bronquitis_aguda"])

    # Fase F: verificar todos los campos exigidos en el manifiesto reproducible
    manifiesto = json.loads((tmp_path / "out" / "prosys_cohorte_respiratoria_v2_manifest.json").read_text(encoding="utf-8"))
    claves_manifiesto = {
        "fecha_generacion_utc",
        "version_constructor",
        "semilla",
        "parametros",
        "sha256_fuentes",
        "filas_leidas_por_tabla",
        "filas_filtradas",
        "cobertura_joins",
        "total_pacientes",
        "total_atenciones",
        "columnas_generadas",
        "version_reglas_sintomaticas",
        "version_categorias_clinicas",
        "catalogo_ruta_relativa",
        "catalogo_sha256",
        "estado_construccion",
        "ruta_salida_relativa",
        "sha256_salida_csv",
        "ningun_modelo_entrenado_ni_activado",
    }
    assert claves_manifiesto.issubset(manifiesto.keys())
    assert manifiesto["ningun_modelo_entrenado_ni_activado"] is True


# --- FASE J (16) y FASE G: Separación v1 vs v2 e inferencia de referencia intacta ---
def test_16_separacion_v1_v2_y_resultados_referencia_modelos_v1():
    # Temperatura v2 vs v1 permanecen estrictamente separadas
    assert TransformadorCategoriasClinicas.categorizar_temperatura(38.5, "v2") == "FIEBRE"
    assert TransformadorCategoriasClinicas.categorizar_temperatura(38.5, "v1") == "DESCONOCIDO"
    assert TransformadorCategoriasClinicas.categorizar_temperatura(37.0, "v2") == "NORMAL"
    assert TransformadorCategoriasClinicas.categorizar_temperatura(37.0, "v1") == "36.1-38.0"

    # Los estados v2 nunca se envían directamente a v1 (extraer_evidencias_compatibles_v1 los bloquea)
    fila_v2 = {
        "grupo_edad": "65+",
        "fiebre_cat": "SI",
        "dolor_toracico_cat": "NO",
        "temperatura_cat": "FIEBRE_ALTA",
        "temperatura_cat_v1": "DESCONOCIDO",
        "rr_cat": ">=25",
        "spo2_cat": "<=91",
        "ant_neumonia": "NO",
    }
    ev_v1 = TransformadorCategoriasClinicas.extraer_evidencias_compatibles_v1(fila_v2)
    assert ev_v1["temperatura_cat"] in ESTADOS_TEMPERATURA_V1
    assert ev_v1["temperatura_cat"] not in (set(ESTADOS_TEMPERATURA_V2) - {"DESCONOCIDO"})

    # Comprobar estados aceptados por CPD del PKL de neumonía
    modelo_neu = joblib.load(RUTA_MODELOS_PREDETERMINADA / "neumonia" / "modelo_neumonia_v1.pkl")
    estados_cpd = set(modelo_neu.get_cpds("temperatura_cat").state_names["temperatura_cat"])
    assert estados_cpd == set(ESTADOS_TEMPERATURA_V1)
    assert estados_cpd.isdisjoint(set(ESTADOS_TEMPERATURA_V2) - {"DESCONOCIDO"})

    # Verificar que los 4 modelos v1 producen exactamente sus valores de referencia
    caso_ref = {
        "grupo_edad": "65+",
        "sexo_cat": "M",
        "tos_cat": "SI",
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
    r = inferir_todas_las_enfermedades(caso_ref)
    esperado = {"neumonia": 96.71, "insuficiencia_respiratoria": 97.84, "epoc": 87.95, "asma": 17.11}
    for eid, val in esperado.items():
        assert r["resultados"][eid]["probabilidad_porcentaje"] == pytest.approx(val, abs=0.01)

    # Enviar temperatura v2 "FIEBRE_ALTA" directo a inferir_enfermedad debe descartarse en evidencias_descartadas
    r_v2_prot = inferir_enfermedad("neumonia", {**caso_ref, "temperatura_cat": "FIEBRE_ALTA"})
    assert "temperatura_cat" not in r_v2_prot["evidencias_utilizadas"]
    assert any(d["variable"] == "temperatura_cat" for d in r_v2_prot["evidencias_descartadas"])


# --- FASE J (17 y 18): Integridad SHA-256 exacta de dataset v1 y 4 PKLs ---
def test_17_y_18_sha256_dataset_v1_y_cuatro_pkls_intactos():
    for modelo_id, sha_esp in SHA256_PKLS_ESPERADOS.items():
        ruta_pkl = RUTA_MODELOS_PREDETERMINADA / modelo_id / f"modelo_{modelo_id}_v1.pkl"
        assert ruta_pkl.exists()
        assert calcular_sha256_archivo(ruta_pkl) == sha_esp
        modelo = joblib.load(ruta_pkl)
        assert modelo.check_model() is True
    if not RUTA_DATASET_PREDETERMINADA.exists():
        pytest.skip("Dataset base prosys_dataset_final_v1.csv excluido del repositorio público (4 PKLs verificados).")
    assert calcular_sha256_archivo(RUTA_DATASET_PREDETERMINADA) == SHA256_V1_ESPERADO


# --- FASE J (19, 20 y 25) + FASE E: validate-only y códigos de salida ---
def test_19_20_25_validate_only_y_codigos_salida(tmp_path: Path):
    fuentes = _crear_fuentes_validas_pequenas(tmp_path)
    out_csv = tmp_path / "cohorte_out.csv"
    rep_dir = tmp_path / "rep_val"

    # A. Fuentes válidas en --validate-only -> código 0 y NO escribe dataset ni manifest ni PKL
    rc_ok = cli_fase2b_main(
        [
            "--validate-only",
            "--patients", str(fuentes["patients"]),
            "--admissions", str(fuentes["admissions"]),
            "--diagnoses", str(fuentes["diagnoses"]),
            "--dictionary", str(fuentes["dictionary"]),
            "--edstays", str(fuentes["edstays"]),
            "--triage", str(fuentes["triage"]),
            "--vitalsign", str(tmp_path / "optional_vitalsign_absent.csv.gz"),
            "--output", str(out_csv),
            "--reports-dir", str(rep_dir),
            "--workspace-dir", str(tmp_path),
        ]
    )
    assert rc_ok == 0
    assert not out_csv.exists()
    assert not (tmp_path / "cohorte_out_manifest.json").exists()
    assert len(list(tmp_path.rglob("*.pkl"))) == 0
    rep_json = json.loads((rep_dir / "prevalidacion_fuentes.json").read_text(encoding="utf-8"))
    assert rep_json["estado_general"] == "FUENTES_VALIDAS"
    assert rep_json["cohorte_construida"] is False

    # B. Archivo HTML disfrazado como .csv.gz -> código distinto (3)
    bad_dir = tmp_path / "bad_html"
    fuentes_html = _crear_fuentes_validas_pequenas(bad_dir)
    with gzip.open(fuentes_html["patients"], "wt", encoding="utf-8") as f:
        f.write("<!DOCTYPE html><html><body>Login required</body></html>")
    rc_html = cli_fase2b_main(
        [
            "--validate-only",
            "--patients", str(fuentes_html["patients"]),
            "--admissions", str(fuentes_html["admissions"]),
            "--diagnoses", str(fuentes_html["diagnoses"]),
            "--dictionary", str(fuentes_html["dictionary"]),
            "--edstays", str(fuentes_html["edstays"]),
            "--triage", str(fuentes_html["triage"]),
            "--vitalsign", str(bad_dir / "optional_vitalsign_absent.csv.gz"),
            "--output", str(bad_dir / "out.csv"),
            "--reports-dir", str(bad_dir / "rep"),
            "--workspace-dir", str(bad_dir),
        ]
    )
    assert rc_html == 3

    # C. Archivo vacío / corrupto -> código 3
    empty_dir = tmp_path / "bad_empty"
    fuentes_empty = _crear_fuentes_validas_pequenas(empty_dir)
    fuentes_empty["triage"].write_bytes(b"")
    rc_empty = cli_fase2b_main(
        [
            "--validate-only",
            "--patients", str(fuentes_empty["patients"]),
            "--admissions", str(fuentes_empty["admissions"]),
            "--diagnoses", str(fuentes_empty["diagnoses"]),
            "--dictionary", str(fuentes_empty["dictionary"]),
            "--edstays", str(fuentes_empty["edstays"]),
            "--triage", str(fuentes_empty["triage"]),
            "--vitalsign", str(empty_dir / "optional_vitalsign_absent.csv.gz"),
            "--output", str(empty_dir / "out.csv"),
            "--reports-dir", str(empty_dir / "rep"),
            "--workspace-dir", str(empty_dir),
        ]
    )
    assert rc_empty == 3

    # D. Ruta fuera del workspace permitido -> código 3
    rep_fuera = prevalidar_cohorte_fase2b(
        patients_path=fuentes["patients"],
        admissions_path=fuentes["admissions"],
        diagnoses_path=fuentes["diagnoses"],
        dictionary_path=fuentes["dictionary"],
        edstays_path=fuentes["edstays"],
        triage_path=fuentes["triage"],
        vitalsign_path=fuentes["vitalsign"],
        output_path=out_csv,
        reports_dir=rep_dir,
        workspace_permitido=tmp_path / "solo_subcarpeta",
    )
    assert rep_fuera["codigo_salida"] == 3
    assert len(rep_fuera["errores_seguridad"]) >= 1

    # E. Falta de fuentes -> código 2 en ambos modos y NO crea cohorte
    rc_miss_val = cli_fase2b_main(
        [
            "--validate-only",
            "--patients", str(tmp_path / "no_pat.csv.gz"),
            "--admissions", str(tmp_path / "no_adm.csv.gz"),
            "--diagnoses", str(tmp_path / "no_dx.csv.gz"),
            "--dictionary", str(tmp_path / "no_dict.csv.gz"),
            "--edstays", str(tmp_path / "no_ed.csv.gz"),
            "--triage", str(tmp_path / "no_tri.csv.gz"),
            "--vitalsign", str(tmp_path / "no_vs.csv.gz"),
            "--output", str(tmp_path / "miss_out.csv"),
            "--reports-dir", str(tmp_path / "miss_rep"),
            "--workspace-dir", str(tmp_path),
        ]
    )
    assert rc_miss_val == 2
    assert not (tmp_path / "miss_out.csv").exists()

    rc_miss_build = cli_fase2b_main(
        [
            "--patients", str(tmp_path / "no_pat.csv.gz"),
            "--admissions", str(tmp_path / "no_adm.csv.gz"),
            "--diagnoses", str(tmp_path / "no_dx.csv.gz"),
            "--dictionary", str(tmp_path / "no_dict.csv.gz"),
            "--edstays", str(tmp_path / "no_ed.csv.gz"),
            "--triage", str(tmp_path / "no_tri.csv.gz"),
            "--vitalsign", str(tmp_path / "no_vs.csv.gz"),
            "--output", str(tmp_path / "miss_out2.csv"),
            "--reports-dir", str(tmp_path / "miss_rep2"),
            "--force",
        ]
    )
    assert rc_miss_build == 2
    assert not (tmp_path / "miss_out2.csv").exists()


# --- FASE J (21): data/mimic ignorado pero data/mimic/README.md versionable ---
def test_21_gitignore_protege_mimic_y_cohorte_v2():
    gitignore_txt = (RUTA_RAIZ_BACKEND / ".gitignore").read_text(encoding="utf-8")
    assert "data/mimic/*" in gitignore_txt
    assert "data/mimic/**" in gitignore_txt
    assert "!data/mimic/README.md" in gitignore_txt
    assert "app/datasets/procesados/prosys_cohorte_respiratoria_v2.csv" in gitignore_txt
    assert "app/datasets/procesados/prosys_cohorte_respiratoria_v2_manifest.json" in gitignore_txt
    assert (RUTA_RAIZ_BACKEND / "data" / "mimic" / "README.md").exists()

    proc_csv = subprocess.run(
        ["git", "check-ignore", "data/mimic/hosp/patients.csv.gz"],
        cwd=str(RUTA_RAIZ_BACKEND),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_csv.returncode == 0

    proc_readme = subprocess.run(
        ["git", "check-ignore", "data/mimic/README.md"],
        cwd=str(RUTA_RAIZ_BACKEND),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_readme.returncode == 1


# --- FASE J (22, 23, 24): Cero rutas absolutas, cero IDs individuales, cero datos sintéticos en reportes reales ---
def test_22_23_24_privacidad_rutas_ids_y_cero_sinteticos_en_reportes_reales(tmp_path: Path):
    # A. Ningún reporte real actual en reports/fase2b contiene datos sintéticos, rutas absolutas o conteos falsos
    raiz_str = str(RUTA_RAIZ_BACKEND)
    assert RUTA_REPORTES_FASE2B_PREDETERMINADA.exists()
    for archivo in RUTA_REPORTES_FASE2B_PREDETERMINADA.iterdir():
        txt = archivo.read_text(encoding="utf-8")
        assert raiz_str not in txt
        assert "C:\\Users\\" not in txt
        assert "C:/Users/" not in txt
        assert "/home/" not in txt

    tam_real = json.loads((RUTA_REPORTES_FASE2B_PREDETERMINADA / "tamaño_cohorte.json").read_text(encoding="utf-8"))
    assert tam_real["estado_general"] == "BLOQUEADO_POR_FUENTE"
    assert tam_real["conteos_disponibles"] is False
    assert tam_real["pacientes_unicos"] is None
    assert not (RUTA_RAIZ_BACKEND / "app" / "datasets" / "procesados" / "prosys_cohorte_respiratoria_v2.csv").exists()

    # B. En ejecución con fuentes en ruta fuera del workspace backend, no expone rutas absolutas ni IDs en reportes
    fuentes = _crear_fuentes_validas_pequenas(tmp_path)
    out_csv = tmp_path / "priv" / "v2.csv"
    rep_dir = tmp_path / "priv" / "rep"
    construir_cohorte_respiratoria_fase2b(
        patients_path=fuentes["patients"],
        admissions_path=fuentes["admissions"],
        diagnoses_path=fuentes["diagnoses"],
        dictionary_path=fuentes["dictionary"],
        edstays_path=fuentes["edstays"],
        triage_path=fuentes["triage"],
        vitalsign_path=fuentes["vitalsign"],
        output_path=out_csv,
        reports_dir=rep_dir,
        force=True,
        comando_usado=f"python -m app.models.build_respiratory_cohort --patients {fuentes['patients']}",
    )
    ids_privados = {"50001", "50002", "60001", "60002", "60003", "70001", "70002"}
    for archivo in rep_dir.iterdir():
        txt = archivo.read_text(encoding="utf-8")
        assert str(tmp_path) not in txt
        assert "C:\\Users\\" not in txt
        assert "C:/Users/" not in txt
        for pid in ids_privados:
            assert pid not in txt, f"ID individual {pid} expuesto en {archivo.name}"
    man_txt = (tmp_path / "priv" / "v2_manifest.json").read_text(encoding="utf-8")
    assert str(tmp_path) not in man_txt
    assert "C:\\Users\\" not in man_txt
    assert "C:/Users/" not in man_txt
