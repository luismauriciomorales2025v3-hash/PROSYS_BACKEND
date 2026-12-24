import gzip
import json
from pathlib import Path

import pandas as pd
import pytest

from app.models.build_respiratory_cohort import main as cli_fase2b_main
from app.services.arquitectura_modelos_bayesianos import (
    RUTA_CATALOGO_PREDETERMINADO,
    RUTA_DATASET_PREDETERMINADA,
    RUTA_MODELOS_PREDETERMINADA,
    calcular_sha256_archivo,
)
from app.services.constructor_cohorte_respiratoria import (
    COLUMNAS_CALIDAD_VITALES_2B,
    ExtractorSintomasTriaje,
    TransformadorCategoriasClinicas,
    construir_cohorte_respiratoria_fase2b,
)
from app.services.integracion_datos_clinicos import COLUMNAS_METADATOS_EPISODIO_V2

SHA256_V1_ESPERADO = "95335605a9d7775a4784c04c5c4d61329d57d5e98166d2b7732705c8811f379f"
MODELOS_EXISTENTES = ("asma", "epoc", "insuficiencia_respiratoria", "neumonia")


def _escribir_csv_gz(ruta: Path, df: pd.DataFrame) -> Path:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(ruta, "wt", encoding="utf-8", newline="") as f:
        df.to_csv(f, index=False)
    return ruta


def _crear_fuentes_mimic_base(tmp_path: Path) -> dict[str, Path]:
    """Crea un conjunto pequeño pero realista de tablas MIMIC-IV y MIMIC-IV-ED en .csv.gz."""
    hosp = tmp_path / "mimic" / "hosp"
    ed = tmp_path / "mimic" / "ed"

    patients = pd.DataFrame(
        [
            # Adulto con 2 visitas (1 previa con EPOC, 1 actual con neumonía + derrame pleural)
            {"subject_id": 910001, "gender": "M", "anchor_age": 60, "anchor_year": 2020},
            # Adulto con visita sin hadm_id (ambulatoria en ED) con tos
            {"subject_id": 910002, "gender": "F", "anchor_age": 42, "anchor_year": 2020},
            # Pediátrico (12 años en 2022) -> debe excluirse con --adult-only
            {"subject_id": 910003, "gender": "M", "anchor_age": 10, "anchor_year": 2020},
            # Adulto con admisión con código ICD-9 solamente -> etiquetas NA
            {"subject_id": 910004, "gender": "F", "anchor_age": 55, "anchor_year": 2020},
            # Adulto con diagnóstico no respiratorio y sin síntomas -> excluido de cohorte
            {"subject_id": 910005, "gender": "M", "anchor_age": 35, "anchor_year": 2020},
            # Adulto con admisión futura con asma (no debe filtrarse como antecedente de visita previa)
            {"subject_id": 910006, "gender": "F", "anchor_age": 50, "anchor_year": 2020},
        ]
    )

    admissions = pd.DataFrame(
        [
            {
                "subject_id": 910001,
                "hadm_id": 820001,
                "admittime": "2021-01-10 08:00:00",
                "dischtime": "2021-01-15 12:00:00",
            },
            {
                "subject_id": 910001,
                "hadm_id": 820002,
                "admittime": "2022-03-01 11:00:00",
                "dischtime": "2022-03-05 14:00:00",
            },
            {
                "subject_id": 910003,
                "hadm_id": 820003,
                "admittime": "2022-04-01 09:00:00",
                "dischtime": "2022-04-03 10:00:00",
            },
            {
                "subject_id": 910004,
                "hadm_id": 820004,
                "admittime": "2022-05-01 09:00:00",
                "dischtime": "2022-05-04 10:00:00",
            },
            {
                "subject_id": 910005,
                "hadm_id": 820005,
                "admittime": "2022-06-01 09:00:00",
                "dischtime": "2022-06-02 10:00:00",
            },
            {
                "subject_id": 910006,
                "hadm_id": 820006,
                "admittime": "2022-07-01 10:00:00",
                "dischtime": "2022-07-03 10:00:00",
            },
            {
                "subject_id": 910006,
                "hadm_id": 820007,
                "admittime": "2023-02-01 10:00:00",
                "dischtime": "2023-02-04 10:00:00",
            },
        ]
    )

    edstays = pd.DataFrame(
        [
            # stay 730001: visita actual de 910001 (duplicada a propósito para probar 1 fila por stay_id)
            {
                "subject_id": 910001,
                "hadm_id": 820002,
                "stay_id": 730001,
                "intime": "2022-03-01 10:00:00",
                "outtime": "2022-03-01 16:00:00",
                "gender": "M",
            },
            {
                "subject_id": 910001,
                "hadm_id": 820002,
                "stay_id": 730001,
                "intime": "2022-03-01 10:00:00",
                "outtime": "2022-03-01 16:00:00",
                "gender": "M",
            },
            # stay 730002: visita sin hadm_id
            {
                "subject_id": 910002,
                "hadm_id": None,
                "stay_id": 730002,
                "intime": "2022-03-10 08:00:00",
                "outtime": "2022-03-10 12:00:00",
                "gender": "F",
            },
            # stay 730003: pediátrico
            {
                "subject_id": 910003,
                "hadm_id": 820003,
                "stay_id": 730003,
                "intime": "2022-04-01 08:30:00",
                "outtime": "2022-04-01 12:00:00",
                "gender": "M",
            },
            # stay 730004: ICD-9 solamente pero con disnea
            {
                "subject_id": 910004,
                "hadm_id": 820004,
                "stay_id": 730004,
                "intime": "2022-05-01 08:00:00",
                "outtime": "2022-05-01 14:00:00",
                "gender": "F",
            },
            # stay 730005: no respiratorio y sin síntomas ni signos respiratorios -> excluido
            {
                "subject_id": 910005,
                "hadm_id": 820005,
                "stay_id": 730005,
                "intime": "2022-06-01 08:00:00",
                "outtime": "2022-06-01 11:00:00",
                "gender": "M",
            },
            # stay 730006: visita de 910006 en 2022 (tiene admisión FUTURA 820007 en 2023 con asma)
            {
                "subject_id": 910006,
                "hadm_id": 820006,
                "stay_id": 730006,
                "intime": "2022-07-01 09:00:00",
                "outtime": "2022-07-01 13:00:00",
                "gender": "F",
            },
        ]
    )

    triage = pd.DataFrame(
        [
            # stay 730001: falta o2sat y resprate en triage (se completarán desde vitalsign); temperature en triage (101.3 F = 38.5 C) tiene prioridad
            {
                "subject_id": 910001,
                "stay_id": 730001,
                "temperature": 101.3,
                "heartrate": 108,
                "resprate": None,
                "o2sat": None,
                "sbp": 118,
                "dbp": 74,
                "chiefcomplaint": "Cough, shortness of breath, denies chest pain",
            },
            # stay 730002: signos completos en triage
            {
                "subject_id": 910002,
                "stay_id": 730002,
                "temperature": 98.6,
                "heartrate": 82,
                "resprate": 18,
                "o2sat": 98,
                "sbp": 122,
                "dbp": 76,
                "chiefcomplaint": "Productive cough, no fever",
            },
            # stay 730003: pediátrico
            {
                "subject_id": 910003,
                "stay_id": 730003,
                "temperature": 100.4,
                "heartrate": 110,
                "resprate": 24,
                "o2sat": 95,
                "sbp": 105,
                "dbp": 68,
                "chiefcomplaint": "Fever and cough",
            },
            # stay 730004: sin o2sat en triage, solo habrá un registro vitalsign FUERA de ventana (> outtime)
            {
                "subject_id": 910004,
                "stay_id": 730004,
                "temperature": 99.0,
                "heartrate": 92,
                "resprate": 22,
                "o2sat": None,
                "sbp": 130,
                "dbp": 82,
                "chiefcomplaint": "Dyspnea",
            },
            # stay 730005: normal no respiratorio
            {
                "subject_id": 910005,
                "stay_id": 730005,
                "temperature": 98.4,
                "heartrate": 72,
                "resprate": 16,
                "o2sat": 99,
                "sbp": 120,
                "dbp": 78,
                "chiefcomplaint": "Ankle sprain",
            },
            # stay 730006: con tos
            {
                "subject_id": 910006,
                "stay_id": 730006,
                "temperature": 98.8,
                "heartrate": 88,
                "resprate": 20,
                "o2sat": 97,
                "sbp": 126,
                "dbp": 80,
                "chiefcomplaint": "Cough and chest pain",
            },
        ]
    )

    vitalsign = pd.DataFrame(
        [
            # stay 730001: registro tardío (10:45) y temprano (10:15) desordenados + uno fuera de outtime (18:00)
            {
                "subject_id": 910001,
                "stay_id": 730001,
                "charttime": "2022-03-01 10:45:00",
                "temperature": 98.6,  # NO debe sobrescribir triage (101.3)
                "heartrate": 90,
                "resprate": 16,  # más tardío -> debe elegir 10:15 (26)
                "o2sat": 99,  # más tardío -> debe elegir 10:15 (90)
                "sbp": 120,
                "dbp": 75,
            },
            {
                "subject_id": 910001,
                "stay_id": 730001,
                "charttime": "2022-03-01 10:15:00",
                "temperature": 97.5,  # NO debe sobrescribir triage
                "heartrate": 100,
                "resprate": 26,  # Primer registro temporal válido (>=25)
                "o2sat": 90,  # Primer registro temporal válido (<=91)
                "sbp": 115,
                "dbp": 70,
            },
            {
                "subject_id": 910001,
                "stay_id": 730001,
                "charttime": "2022-03-01 18:00:00",  # Posterior a outtime (16:00) -> FUGA TEMPORAL descartada
                "temperature": 104.0,
                "heartrate": 140,
                "resprate": 35,
                "o2sat": 82,
                "sbp": 80,
                "dbp": 50,
            },
            # stay 730004: solo registro posterior a outtime (14:00) -> debe descartarse por fuga temporal
            {
                "subject_id": 910004,
                "stay_id": 730004,
                "charttime": "2022-05-01 16:30:00",
                "temperature": 103.0,
                "heartrate": 125,
                "resprate": 30,
                "o2sat": 88,
                "sbp": 95,
                "dbp": 60,
            },
        ]
    )

    diagnoses = pd.DataFrame(
        [
            # Admisión PREVIA 820001 de 910001: EPOC (J441) -> solo antecedente de stay 730001, NO dx de 820002
            {"subject_id": 910001, "hadm_id": 820001, "seq_num": 1, "icd_code": "J441", "icd_version": 10},
            # Admisión ACTUAL 820002 de 910001: múltiples diagnósticos (Neumonía J189 + Derrame pleural J90 + Insuficiencia resp J9601)
            {"subject_id": 910001, "hadm_id": 820002, "seq_num": 1, "icd_code": "J189", "icd_version": 10},
            {"subject_id": 910001, "hadm_id": 820002, "seq_num": 2, "icd_code": "J90", "icd_version": 10},
            {"subject_id": 910001, "hadm_id": 820002, "seq_num": 3, "icd_code": "J9601", "icd_version": 10},
            # Admisión pediátrica 820003: Neumonía
            {"subject_id": 910003, "hadm_id": 820003, "seq_num": 1, "icd_code": "J189", "icd_version": 10},
            # Admisión 820004: solo ICD-9 (486) -> debe separarse sin conversión automática
            {"subject_id": 910004, "hadm_id": 820004, "seq_num": 1, "icd_code": "486", "icd_version": 9},
            # Admisión 820005: no respiratorio (S93409A)
            {"subject_id": 910005, "hadm_id": 820005, "seq_num": 1, "icd_code": "S93409A", "icd_version": 10},
            # Admisión 820006 de 910006: Bronquitis aguda (J209)
            {"subject_id": 910006, "hadm_id": 820006, "seq_num": 1, "icd_code": "J209", "icd_version": 10},
            # Admisión FUTURA 820007 de 910006 (año 2023): Asma (J45909) -> NO debe aparecer como antecedente en 730006 (2022)
            {"subject_id": 910006, "hadm_id": 820007, "seq_num": 1, "icd_code": "J45909", "icd_version": 10},
        ]
    )

    dictionary = pd.DataFrame(
        [
            {"icd_code": "J441", "icd_version": 10, "long_title": "COPD with acute exacerbation"},
            {"icd_code": "J189", "icd_version": 10, "long_title": "Pneumonia, unspecified organism"},
            {"icd_code": "J90", "icd_version": 10, "long_title": "Pleural effusion, not elsewhere classified"},
            {"icd_code": "J9601", "icd_version": 10, "long_title": "Acute respiratory failure with hypoxia"},
            {"icd_code": "J209", "icd_version": 10, "long_title": "Acute bronchitis, unspecified"},
            {"icd_code": "J45909", "icd_version": 10, "long_title": "Unspecified asthma, uncomplicated"},
        ]
    )

    return {
        "patients": _escribir_csv_gz(hosp / "patients.csv.gz", patients),
        "admissions": _escribir_csv_gz(hosp / "admissions.csv.gz", admissions),
        "diagnoses": _escribir_csv_gz(hosp / "diagnoses_icd.csv.gz", diagnoses),
        "dictionary": _escribir_csv_gz(hosp / "d_icd_diagnoses.csv.gz", dictionary),
        "edstays": _escribir_csv_gz(ed / "edstays.csv.gz", edstays),
        "triage": _escribir_csv_gz(ed / "triage.csv.gz", triage),
        "vitalsign": _escribir_csv_gz(ed / "vitalsign.csv.gz", vitalsign),
    }


def _crear_fuentes_cohorte_ampliada(tmp_path: Path, n_pos: int = 26, n_neg: int = 26) -> dict[str, Path]:
    """Crea cohorte sintética ampliada con pacientes repetidos para validar split por subject_id."""
    hosp = tmp_path / "mimic_big" / "hosp"
    ed = tmp_path / "mimic_big" / "ed"

    pats, adms, stays, tri, dxs = [], [], [], [], []
    stay_counter = 500000
    hadm_counter = 600000

    for idx in range(n_pos + n_neg):
        sid = 400000 + idx
        es_pos = idx < n_pos
        pats.append(
            {
                "subject_id": sid,
                "gender": "M" if idx % 2 == 0 else "F",
                "anchor_age": 35 + (idx % 45),
                "anchor_year": 2020,
            }
        )
        # Cada paciente tiene 2 visitas en los primeros 10 para probar 0 intersección de pacientes en split
        n_visitas = 2 if (idx % 5 == 0) else 1
        for v in range(n_visitas):
            stay_counter += 1
            hadm_counter += 1
            mes = 1 + v
            adms.append(
                {
                    "subject_id": sid,
                    "hadm_id": hadm_counter,
                    "admittime": f"2022-0{mes}-10 09:00:00",
                    "dischtime": f"2022-0{mes}-12 12:00:00",
                }
            )
            stays.append(
                {
                    "subject_id": sid,
                    "hadm_id": hadm_counter,
                    "stay_id": stay_counter,
                    "intime": f"2022-0{mes}-10 08:00:00",
                    "outtime": f"2022-0{mes}-10 13:00:00",
                    "gender": "M" if idx % 2 == 0 else "F",
                }
            )
            tri.append(
                {
                    "subject_id": sid,
                    "stay_id": stay_counter,
                    "temperature": 100.8 if es_pos else 98.4,
                    "heartrate": 104 if es_pos else 80,
                    "resprate": 24 if es_pos else 19,
                    "o2sat": 92 if es_pos else 97,
                    "sbp": 116 if es_pos else 128,
                    "dbp": 72,
                    "chiefcomplaint": "Shortness of breath, cough" if es_pos else "Cough, denies fever",
                }
            )
            dxs.append(
                {
                    "subject_id": sid,
                    "hadm_id": hadm_counter,
                    "seq_num": 1,
                    "icd_code": "J90" if es_pos else "J069",
                    "icd_version": 10,
                }
            )

    dictionary = pd.DataFrame(
        [
            {"icd_code": "J90", "icd_version": 10, "long_title": "Pleural effusion"},
            {"icd_code": "J069", "icd_version": 10, "long_title": "Acute upper respiratory infection"},
        ]
    )

    return {
        "patients": _escribir_csv_gz(hosp / "patients.csv.gz", pd.DataFrame(pats)),
        "admissions": _escribir_csv_gz(hosp / "admissions.csv.gz", pd.DataFrame(adms)),
        "diagnoses": _escribir_csv_gz(hosp / "diagnoses_icd.csv.gz", pd.DataFrame(dxs)),
        "dictionary": _escribir_csv_gz(hosp / "d_icd_diagnoses.csv.gz", dictionary),
        "edstays": _escribir_csv_gz(ed / "edstays.csv.gz", pd.DataFrame(stays)),
        "triage": _escribir_csv_gz(ed / "triage.csv.gz", pd.DataFrame(tri)),
        "vitalsign": None,
    }


def _ejecutar_pipeline(fuentes: dict[str, Path | None], tmp_path: Path, **kwargs) -> tuple[dict, pd.DataFrame, Path]:
    out_csv = kwargs.pop("output_path", tmp_path / "out" / "prosys_cohorte_respiratoria_v2.csv")
    rep_dir = kwargs.pop("reports_dir", tmp_path / "reports_2b")
    res = construir_cohorte_respiratoria_fase2b(
        patients_path=fuentes["patients"],
        admissions_path=fuentes["admissions"],
        diagnoses_path=fuentes["diagnoses"],
        dictionary_path=fuentes["dictionary"],
        edstays_path=fuentes["edstays"],
        triage_path=fuentes["triage"],
        vitalsign_path=fuentes["vitalsign"],
        catalogo_path=RUTA_CATALOGO_PREDETERMINADO,
        output_path=out_csv,
        reports_dir=rep_dir,
        force=True,
        **kwargs,
    )
    df = pd.read_csv(out_csv, keep_default_na=True, na_values=["NA"])
    return res, df, rep_dir


# 1. Relación edstays-patients
def test_01_relacion_edstays_patients_edad_y_adult_only(tmp_path: Path):
    fuentes = _crear_fuentes_mimic_base(tmp_path)
    res_adult, df_adult, _ = _ejecutar_pipeline(fuentes, tmp_path / "adult", adult_only=True)
    assert res_adult["tamano_cohorte"]["excluidos_pediatricos"] == 1
    assert 730003 not in df_adult["stay_id"].tolist()
    # subject 910001: anchor_age=60 en 2020, intime=2022 -> edad_atencion=62 -> 40-64 (compatible con v1)
    fila_1 = df_adult.loc[df_adult["stay_id"] == 730001].iloc[0]
    assert fila_1["edad_atencion"] == 62
    assert fila_1["grupo_edad"] == "40-64"
    assert fila_1["sexo_cat"] == "M"

    res_all, df_all, _ = _ejecutar_pipeline(fuentes, tmp_path / "all", adult_only=False)
    assert res_all["tamano_cohorte"]["excluidos_pediatricos"] == 0
    assert 730003 in df_all["stay_id"].tolist()


# 2. Relación edstays-admissions
def test_02_relacion_edstays_admissions_con_y_sin_hadm_id(tmp_path: Path):
    fuentes = _crear_fuentes_mimic_base(tmp_path)
    res, df, _ = _ejecutar_pipeline(fuentes, tmp_path)
    assert res["tamano_cohorte"]["atenciones_con_hadm_id"] >= 3
    assert res["tamano_cohorte"]["atenciones_sin_hadm_id"] == 1
    assert 730002 in df["stay_id"].tolist()
    fila_sin_hadm = df.loc[df["stay_id"] == 730002].iloc[0]
    assert pd.isna(fila_sin_hadm["hadm_id"])
    assert pd.isna(fila_sin_hadm["admittime"])
    fila_con_hadm = df.loc[df["stay_id"] == 730001].iloc[0]
    assert int(fila_con_hadm["hadm_id"]) == 820002
    assert pd.notna(fila_con_hadm["admittime"])


# 3. Relación con diagnoses_icd por (subject_id, hadm_id) sin cruzar admisiones ni convertir ICD-9
def test_03_relacion_diagnoses_icd_estricta_por_subject_y_hadm_sin_icd9(tmp_path: Path):
    fuentes = _crear_fuentes_mimic_base(tmp_path)
    _, df, rep_dir = _ejecutar_pipeline(fuentes, tmp_path)
    # 910001 tuvo EPOC en admisión PREVIA 820001, pero NO en 820002 -> dx_epoc en 730001 debe ser 0
    fila_1 = df.loc[df["stay_id"] == 730001].iloc[0]
    assert fila_1["dx_epoc"] == 0
    assert fila_1["dx_neumonia"] == 1
    # 910004 tuvo solo código ICD-9 (486) -> no convertido a ICD-10 -> dx_neumonia es NA
    fila_4 = df.loc[df["stay_id"] == 730004].iloc[0]
    assert pd.isna(fila_4["dx_neumonia"])
    dist = json.loads((rep_dir / "distribucion_diagnosticos.json").read_text(encoding="utf-8"))
    assert dist["filas_icd9_separadas"] == 1


# 4. Selección del primer signo vital temporal válido desde vitalsign
def test_04_seleccion_primer_signo_vital_temporal_valido_vitalsign(tmp_path: Path):
    fuentes = _crear_fuentes_mimic_base(tmp_path)
    _, df, _ = _ejecutar_pipeline(fuentes, tmp_path)
    fila_1 = df.loc[df["stay_id"] == 730001].iloc[0]
    # Debe tomar el registro de 10:15 (resprate=26, o2sat=90), NO el de 10:45 (16, 99)
    assert fila_1["resprate"] == 26
    assert fila_1["o2sat"] == 90
    assert fila_1["rr_cat"] == ">=25"
    assert fila_1["spo2_cat"] == "<=91"
    assert fila_1["fuente_signos_vitales"] == "triage+vitalsign"
    assert fila_1["tiempo_desde_ingreso_min"] == 15.0


# 5. Prioridad de triage sobre vitalsign
def test_05_prioridad_triage_sobre_vitalsign(tmp_path: Path):
    fuentes = _crear_fuentes_mimic_base(tmp_path)
    _, df, _ = _ejecutar_pipeline(fuentes, tmp_path)
    fila_1 = df.loc[df["stay_id"] == 730001].iloc[0]
    # Triage tenía 101.3 °F (normalizado a 38.5 °C -> FIEBRE) y heartrate=108; vitalsign tenía 97.5 °F (36.39 °C) y 100
    assert fila_1["temperature"] == pytest.approx(38.5)
    assert fila_1["temperatura_cat"] == "FIEBRE"
    assert fila_1["heartrate"] == 108


# 6. Ausencia de fuga temporal (vitalsign posterior a outtime y antecedentes de admisiones futuras)
def test_06_ausencia_fuga_temporal_vitalsign_y_antecedentes(tmp_path: Path):
    fuentes = _crear_fuentes_mimic_base(tmp_path)
    res, df, _ = _ejecutar_pipeline(fuentes, tmp_path)
    # stay 730004 solo tenía vitalsign posterior a outtime (16:30 > 14:00) -> debe ser descartado
    fila_4 = df.loc[df["stay_id"] == 730004].iloc[0]
    assert pd.isna(fila_4["o2sat"])
    assert fila_4["spo2_cat"] == "DESCONOCIDO"
    assert res["auditoria_temporal"]["filas_vitalsign_descartadas_fuera_ventana_futura"] >= 2

    # Antecedente previo legítimo: 910001 en 730001 (2022) sí tiene antecedente de EPOC de 2021 (820001)
    fila_1 = df.loc[df["stay_id"] == 730001].iloc[0]
    assert fila_1["ant_epoc"] == "SI"
    # Antecedente FUTURO prohibido: 910006 en 730006 (2022) tiene asma en 2023 (820007) -> NO debe filtrarse
    fila_6 = df.loc[df["stay_id"] == 730006].iloc[0]
    assert fila_6["ant_asma"] == "NO"


# 7. Una fila por stay_id garantizada
def test_07_una_fila_por_stay_id_garantizada(tmp_path: Path):
    fuentes = _crear_fuentes_mimic_base(tmp_path)
    res, df, _ = _ejecutar_pipeline(fuentes, tmp_path)
    assert res["tamano_cohorte"]["duplicados_stay_id_eliminados"] == 1
    assert df["stay_id"].is_unique
    assert len(df) == df["stay_id"].nunique()


# 8. Múltiples diagnósticos CIE-10 por episodio
def test_08_multiples_diagnosticos_cie10_por_episodio(tmp_path: Path):
    fuentes = _crear_fuentes_mimic_base(tmp_path)
    _, df, _ = _ejecutar_pipeline(fuentes, tmp_path)
    filas_1 = df.loc[df["stay_id"] == 730001]
    assert len(filas_1) == 1
    fila = filas_1.iloc[0]
    assert fila["dx_neumonia"] == 1
    assert fila["dx_derrame_pleural"] == 1
    assert fila["dx_insuficiencia_respiratoria"] == 1
    assert fila["dx_bronquitis_aguda"] == 0


# 9. Etiquetas tri-estado (1, 0, NA)
def test_09_etiquetas_triestado_1_0_NA_preservadas(tmp_path: Path):
    fuentes = _crear_fuentes_mimic_base(tmp_path)
    out_csv = tmp_path / "out" / "tri.csv"
    _, df, _ = _ejecutar_pipeline(fuentes, tmp_path, output_path=out_csv)
    # 730001: dx_neumonia=1, dx_asma=0; 730002 (sin hadm_id): dx_neumonia=NA
    assert df.loc[df["stay_id"] == 730001, "dx_neumonia"].iloc[0] == 1
    assert df.loc[df["stay_id"] == 730001, "dx_asma"].iloc[0] == 0
    assert pd.isna(df.loc[df["stay_id"] == 730002, "dx_neumonia"].iloc[0])
    # Verificar representación literal "NA" en el CSV generado
    df_raw = pd.read_csv(out_csv, dtype=str, keep_default_na=False)
    assert df_raw.loc[df_raw["stay_id"] == "730002", "dx_neumonia"].iloc[0] == "NA"


# 10. Procesamiento por chunks idéntico
def test_10_procesamiento_por_chunks_identico(tmp_path: Path):
    fuentes = _crear_fuentes_mimic_base(tmp_path)
    res_small, df_small, _ = _ejecutar_pipeline(fuentes, tmp_path / "c2", chunksize=2)
    res_big, df_big, _ = _ejecutar_pipeline(fuentes, tmp_path / "c50k", chunksize=50000)
    assert res_small["sha256_csv"] == res_big["sha256_csv"]
    pd.testing.assert_frame_equal(df_small, df_big)


# 11. Transformación de temperatura (v2 + compatibilidad v1 + °F -> °C)
def test_11_transformacion_temperatura_v2_y_compatibilidad_v1():
    t = TransformadorCategoriasClinicas.categorizar_temperatura
    assert t(35.4, "v2") == "HIPOTERMIA"
    assert t(95.9, "v2") == "HIPOTERMIA"  # 35.5 °C
    assert t(36.8, "v2") == "NORMAL"
    assert t(98.6, "v2") == "NORMAL"  # 37.0 °C
    assert t(37.7, "v2") == "FEBRICULA"
    assert t(38.4, "v2") == "FIEBRE"
    assert t(102.5, "v2") == "FIEBRE_ALTA"  # 39.17 °C
    assert t(None, "v2") == "DESCONOCIDO"
    assert t(150.0, "v2") == "DESCONOCIDO"
    # Compatibilidad con v1 (rangos históricos del dataset v1)
    assert t(35.5, "v1") == "35.1-36.0"
    assert t(37.0, "v1") == "36.1-38.0"
    assert t(39.3, "v1") == "DESCONOCIDO"


# 12. Transformación de frecuencia respiratoria
def test_12_transformacion_frecuencia_respiratoria_rr_cat():
    rr = TransformadorCategoriasClinicas.categorizar_rr
    assert rr(10) == "<=11"
    assert rr(18) == "12-20"
    assert rr(22) == "21-24"
    assert rr(28) == ">=25"
    assert rr(None) == "DESCONOCIDO"
    assert rr(0) == "DESCONOCIDO"


# 13. Transformación de saturación de oxígeno
def test_13_transformacion_saturacion_spo2_cat():
    sp = TransformadorCategoriasClinicas.categorizar_spo2
    assert sp(89) == "<=91"
    assert sp(92) == "92-93"
    assert sp(95) == "94-95"
    assert sp(98) == ">=96"
    assert sp(None) == "DESCONOCIDO"
    assert sp(105) == "DESCONOCIDO"


# 14. Reglas de síntomas (límites de palabra y exclusión de acrónimos ambiguos)
def test_14_reglas_sintomas_limites_palabra_y_sin_acronimos_ambiguos():
    ext = ExtractorSintomasTriaje()
    r1 = ext.extraer_fila("Productive cough, SOB, febrile, pleuritic chest pain, low o2 sat")
    assert r1["tos_cat"] == "SI"
    assert r1["esputo_motivo_cat"] == "SI"
    assert r1["disnea_cat"] == "SI"
    assert r1["fiebre_cat"] == "SI"
    assert r1["dolor_toracico_cat"] == "SI"
    assert r1["hipoxia_motivo_cat"] == "SI"

    # Palabras parciales o acrónimos ambiguos (PE / ILI) no deben disparar falsos positivos
    r2 = ext.extraer_fila("PE follow-up, ILI check, pediatric specialist utility")
    assert all(v != "SI" for v in r2.values())

    # Vacío o nulo -> DESCONOCIDO en todas las variables sintomáticas
    r3 = ext.extraer_fila(None)
    assert all(v == "DESCONOCIDO" for v in r3.values())


# 15. Manejo de negaciones en chiefcomplaint
def test_15_manejo_negaciones_en_chiefcomplaint():
    ext = ExtractorSintomasTriaje()
    r = ext.extraer_fila("Denies fever, no cough, without chest pain; shortness of breath")
    assert r["fiebre_cat"] == "NO"
    assert r["tos_cat"] == "NO"
    assert r["dolor_toracico_cat"] == "NO"
    assert r["disnea_cat"] == "SI"


# 16. Exclusión de identificadores como predictores y cero IDs en reportes
def test_16_exclusion_identificadores_predictores_y_privacidad_reportes(tmp_path: Path):
    fuentes = _crear_fuentes_mimic_base(tmp_path)
    res, _, rep_dir = _ejecutar_pipeline(fuentes, tmp_path)
    prohibidos = {"subject_id", "hadm_id", "stay_id", "caso_id", "chiefcomplaint"} | COLUMNAS_METADATOS_EPISODIO_V2 | COLUMNAS_CALIDAD_VITALES_2B
    for item in res["ranking"]:
        assert not (set(item["variables_seleccionadas"]) & prohibidos)

    # Ningún reporte en reports/fase2b/ debe exponer IDs individuales de pacientes o episodios
    ids_sinteticos = {"910001", "910002", "910004", "910006", "820002", "730001", "730002"}
    for archivo in rep_dir.iterdir():
        contenido = archivo.read_text(encoding="utf-8")
        for sid in ids_sinteticos:
            assert sid not in contenido, f"ID {sid} expuesto en {archivo.name}"


# 17. División preliminar por subject_id en cohorte ampliada
def test_17_division_preliminar_por_paciente_cohorte_ampliada(tmp_path: Path):
    fuentes = _crear_fuentes_cohorte_ampliada(tmp_path, n_pos=26, n_neg=26)
    res, _, _ = _ejecutar_pipeline(fuentes, tmp_path)
    derrame = next(r for r in res["ranking"] if r["modelo_id"] == "derrame_pleural")
    assert derrame["pacientes_positivos_unicos"] == 26
    assert derrame["pacientes_negativos_unicos"] == 26
    assert derrame["particion_preliminar"]["factible"] is True
    assert derrame["estado"] in {"EXPLORATORIO", "LISTO_PARA_ENTRENAR"}
    assert derrame["entrenable_nuevo"] is True


# 18. Intersección cero entre pacientes de entrenamiento y prueba
def test_18_interseccion_cero_pacientes_train_test(tmp_path: Path):
    fuentes = _crear_fuentes_cohorte_ampliada(tmp_path, n_pos=26, n_neg=26)
    res, _, _ = _ejecutar_pipeline(fuentes, tmp_path)
    factibles = [r for r in res["ranking"] if r["particion_preliminar"].get("factible")]
    assert len(factibles) >= 1
    for item in factibles:
        assert item["particion_preliminar"]["interseccion_pacientes"] == 0
        assert item["particion_preliminar"]["pacientes_positivos_train"] >= 1
        assert item["particion_preliminar"]["pacientes_positivos_test"] >= 1


# 19. Reproducibilidad con semilla 42
def test_19_reproducibilidad_semilla_42(tmp_path: Path):
    fuentes = _crear_fuentes_cohorte_ampliada(tmp_path, n_pos=22, n_neg=22)
    res1, _, _ = _ejecutar_pipeline(fuentes, tmp_path / "run1", seed=42)
    res2, _, _ = _ejecutar_pipeline(fuentes, tmp_path / "run2", seed=42)
    assert res1["sha256_csv"] == res2["sha256_csv"]
    assert res1["ranking"] == res2["ranking"]


# 20. Preservación intacta del dataset v1
def test_20_preservacion_intacta_dataset_v1(tmp_path: Path):
    if not RUTA_DATASET_PREDETERMINADA.exists():
        pytest.skip("Dataset base prosys_dataset_final_v1.csv excluido del repositorio público.")
    assert RUTA_DATASET_PREDETERMINADA.exists()
    assert calcular_sha256_archivo(RUTA_DATASET_PREDETERMINADA) == SHA256_V1_ESPERADO
    df_v1 = pd.read_csv(RUTA_DATASET_PREDETERMINADA)
    assert df_v1.shape == (222, 31)
    fuentes = _crear_fuentes_mimic_base(tmp_path)
    with pytest.raises(ValueError, match="Prohibido sobrescribir"):
        construir_cohorte_respiratoria_fase2b(
            patients_path=fuentes["patients"],
            admissions_path=fuentes["admissions"],
            diagnoses_path=fuentes["diagnoses"],
            edstays_path=fuentes["edstays"],
            triage_path=fuentes["triage"],
            output_path=RUTA_DATASET_PREDETERMINADA,
            reports_dir=tmp_path / "rep",
            force=True,
        )


# 21. Preservación intacta de los cuatro modelos existentes
def test_21_preservacion_intacta_cuatro_modelos_existentes():
    for nombre in MODELOS_EXISTENTES:
        carpeta = RUTA_MODELOS_PREDETERMINADA / nombre
        assert carpeta.is_dir()
        for archivo in ("configuracion.json", "metricas.json", "comparacion_umbrales.json"):
            assert (carpeta / archivo).exists()
        assert len(list(carpeta.glob("*.pkl"))) == 1
        cfg = json.loads((carpeta / "configuracion.json").read_text(encoding="utf-8"))
        assert cfg.get("estado") in {"CANDIDATO", "CANDIDATO_EXISTENTE", None}


# 22. No creación de archivos .pkl nuevos
def test_22_no_creacion_archivos_pkl_nuevos(tmp_path: Path):
    pkls_antes = sorted(RUTA_MODELOS_PREDETERMINADA.rglob("*.pkl"))
    assert len(pkls_antes) == 4
    fuentes = _crear_fuentes_cohorte_ampliada(tmp_path, n_pos=22, n_neg=22)
    _ejecutar_pipeline(fuentes, tmp_path)
    pkls_despues = sorted(RUTA_MODELOS_PREDETERMINADA.rglob("*.pkl"))
    assert pkls_despues == pkls_antes
    assert len(list(tmp_path.rglob("*.pkl"))) == 0


# 23. No activación de modelos y CLI devuelve BLOQUEADO_POR_FUENTE cuando faltan fuentes
def test_23_no_activacion_modelos_y_cli_bloqueado_por_fuente(tmp_path: Path):
    catalogo = json.loads(RUTA_CATALOGO_PREDETERMINADO.read_text(encoding="utf-8"))
    for spec in catalogo["enfermedades"].values():
        assert spec.get("estado_inicial") not in {"ENTRENADO", "ACTIVO"}

    fuentes = _crear_fuentes_cohorte_ampliada(tmp_path, n_pos=22, n_neg=22)
    res, _, _ = _ejecutar_pipeline(fuentes, tmp_path)
    manifiesto = json.loads((tmp_path / "out" / "prosys_cohorte_respiratoria_v2_manifest.json").read_text(encoding="utf-8"))
    assert manifiesto["ningun_modelo_entrenado_ni_activado"] is True

    # CLI con rutas inexistentes -> exit code 2 y BLOQUEADO_POR_FUENTE sin crear CSV falso
    out_fake = tmp_path / "bloqueado" / "prosys_cohorte_respiratoria_v2.csv"
    rep_fake = tmp_path / "bloqueado" / "reports_2b"
    rc = cli_fase2b_main(
        [
            "--patients", str(tmp_path / "no_existe_patients.csv.gz"),
            "--admissions", str(tmp_path / "no_existe_admissions.csv.gz"),
            "--diagnoses", str(tmp_path / "no_existe_diagnoses.csv.gz"),
            "--dictionary", str(tmp_path / "no_existe_dict.csv.gz"),
            "--edstays", str(tmp_path / "no_existe_edstays.csv.gz"),
            "--triage", str(tmp_path / "no_existe_triage.csv.gz"),
            "--vitalsign", str(tmp_path / "no_existe_vitalsign.csv.gz"),
            "--output", str(out_fake),
            "--reports-dir", str(rep_fake),
            "--force",
        ]
    )
    assert rc == 2
    assert not out_fake.exists()
    assert (rep_fake / "resumen_fase_2b.md").exists()
    tam = json.loads((rep_fake / "tamaño_cohorte.json").read_text(encoding="utf-8"))
    assert tam["estado_general"] == "BLOQUEADO_POR_FUENTE"
