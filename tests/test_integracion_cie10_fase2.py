import json
import os
from pathlib import Path

os.environ.setdefault("DATABASE_URL", "sqlite://")
os.environ.setdefault("SECRET_KEY", "test-secret-key-prosys-solo-pruebas")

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
from app.models.build_cie10_dataset import main as cli_build_main
from app.models.rol import Rol
from app.models.usuario import Usuario
from app.models.usuario_rol import UsuarioRol
from app.routers import admin_modelos as admin_modelos_router
from app.services.arquitectura_modelos_bayesianos import (
    RUTA_CATALOGO_PREDETERMINADO,
    RUTA_DATASET_PREDETERMINADA,
    RUTA_MODELOS_PREDETERMINADA,
    calcular_sha256_archivo,
    ejecutar_auditoria_fase1,
)
from app.services.inferencia_bayesiana import inferir_enfermedad
from app.services.integracion_datos_clinicos import (
    CargadorDiagnosticosCIE10,
    CargadorDiccionarioCIE10,
    GeneradorEtiquetasRespiratorias,
    IntegradorDiagnosticosAdmision,
    NormalizadorCodigoCIE10,
    ValidadorEsquemaFuente,
    ValidadorPrivacidadClinica,
    ejecutar_integracion_fase2,
    validar_division_preliminar_por_paciente,
)


def _cargar_catalogo_dict() -> dict:
    with open(RUTA_CATALOGO_PREDETERMINADO, "r", encoding="utf-8") as f:
        return json.load(f)


def _crear_base_ficticia(
    n_pacientes: int = 50,
    visitas_extra: bool = True,
    con_sin_cobertura: bool = False,
) -> pd.DataFrame:
    filas = []
    caso = 1
    stay = 50000
    for i in range(n_pacientes):
        subj = 90000 + i
        n_vis = 2 if (visitas_extra and i < 5) else 1
        for v in range(n_vis):
            stay += 1
            hadm = None if (con_sin_cobertura and i >= n_pacientes - 4 and v == 0) else (800000 + caso)
            filas.append(
                {
                    "caso_id": caso,
                    "subject_id": subj,
                    "stay_id": stay,
                    "hadm_id": hadm,
                    "chiefcomplaint": "ILI" if i == 0 else ("PE" if i == 1 else "Dyspnea"),
                    "grupo_edad": "40-64" if i % 2 == 0 else "65+",
                    "sexo_cat": "F" if i % 2 == 0 else "M",
                    "tos_cat": "SI" if i % 2 == 0 else "NO",
                    "disnea_cat": "SI" if i % 3 != 0 else "NO",
                    "fiebre_cat": "SI" if i % 2 == 0 else "NO",
                    "dolor_toracico_cat": "NO" if i % 4 != 0 else "SI",
                    "hipoxia_motivo_cat": "NO" if i % 5 != 0 else "SI",
                    "tipo_tos": "PRODUCTIVE" if i % 2 == 0 else "DESCONOCIDO",
                    "esfuerzo_respiratorio": "NORMAL" if i % 3 == 0 else "DYSPNEIC",
                    "patron_respiratorio": "REGULAR" if i % 2 == 0 else "TACHYPNEIC",
                    "cantidad_esputo": "DESCONOCIDO",
                    "tabaquismo": "NEVER USED" if i % 2 == 0 else "DESCONOCIDO",
                    "temperatura_cat": "36.1-38.0" if i % 2 == 0 else "35.1-36.0",
                    "rr_cat": "12-20" if i % 2 == 0 else ">=25",
                    "spo2_cat": ">=96" if i % 2 == 0 else "92-93",
                    "fc_cat": "51-90" if i % 2 == 0 else "111-130",
                    "pas_cat": "111-219",
                    "ant_asma": "NO",
                    "ant_epoc": "NO",
                    "ant_neumonia": "NO",
                    "ant_bronquitis_bronquiolitis": "SI" if i == 3 else "NO",
                    "ant_insuficiencia_respiratoria": "NO",
                    "dx_neumonia": 0,
                    "dx_insuficiencia_respiratoria": 0,
                    "dx_epoc": 0,
                    "dx_asma": 0,
                }
            )
            caso += 1
    return pd.DataFrame(filas)


def _crear_diagnosticos_ficticios(
    df_base: pd.DataFrame,
    codigos_por_paciente_indices: dict[str, list[int]],
) -> pd.DataFrame:
    filas = []
    por_subj = {}
    for _, f in df_base.iterrows():
        if pd.notna(f["hadm_id"]):
            por_subj.setdefault(int(f["subject_id"]), []).append(int(f["hadm_id"]))

    sujetos = sorted(por_subj.keys())
    for codigo, idxs in codigos_por_paciente_indices.items():
        for pos in idxs:
            if pos < len(sujetos):
                subj = sujetos[pos]
                hadm = por_subj[subj][0]
                filas.append(
                    {
                        "subject_id": subj,
                        "hadm_id": hadm,
                        "icd_code": codigo,
                        "icd_version": 10,
                        "seq_num": 1,
                    }
                )

    # Controles cubiertos con diagnóstico no respiratorio
    sujetos_con_codigo = {
        sujetos[pos] for idxs in codigos_por_paciente_indices.values() for pos in idxs if pos < len(sujetos)
    }
    for subj in sujetos:
        for hadm in por_subj[subj]:
            if subj not in sujetos_con_codigo:
                filas.append(
                    {
                        "subject_id": subj,
                        "hadm_id": hadm,
                        "icd_code": "K35.80",
                        "icd_version": 10,
                        "seq_num": 1,
                    }
                )
    return pd.DataFrame(filas)


def test_01_lectura_csv(tmp_path: Path):
    norm = NormalizadorCodigoCIE10(_cargar_catalogo_dict())
    cargador = CargadorDiagnosticosCIE10(norm)
    ruta = tmp_path / "dx.csv"
    pd.DataFrame(
        {"subject_id": [1, 2], "hadm_id": [10, 20], "icd_code": ["J189", "J20.0"], "icd_version": [10, 10]}
    ).to_csv(ruta, index=False)

    res = cargador.cargar_y_normalizar(ruta)
    assert res["estadisticas"]["filas_icd10_validas"] == 2
    assert len(res["df_icd10"]) == 2


def test_02_lectura_csv_gz(tmp_path: Path):
    norm = NormalizadorCodigoCIE10(_cargar_catalogo_dict())
    cargador = CargadorDiagnosticosCIE10(norm)
    ruta = tmp_path / "dx.csv.gz"
    pd.DataFrame(
        {"subject_id": [1], "hadm_id": [10], "icd_code": ["J449"], "icd_version": [10]}
    ).to_csv(ruta, index=False, compression="gzip")

    res = cargador.cargar_y_normalizar(ruta)
    assert res["df_icd10"].iloc[0]["codigo_normalizado"] == "J44.9"


def test_03_lectura_xlsx(tmp_path: Path):
    norm = NormalizadorCodigoCIE10(_cargar_catalogo_dict())
    cargador = CargadorDiagnosticosCIE10(norm)
    ruta = tmp_path / "dx.xlsx"
    pd.DataFrame(
        {"subject_id": [1], "hadm_id": [10], "icd_code": ["I2699"], "icd_version": [10]}
    ).to_excel(ruta, index=False)

    res = cargador.cargar_y_normalizar(ruta)
    assert res["df_icd10"].iloc[0]["codigo_normalizado"] == "I26.99"


def test_04_normalizacion_j189_a_j18_9():
    res = NormalizadorCodigoCIE10.normalizar_registro_codigo(" j189 ", 10)
    assert res["es_icd10_valido"] is True
    assert res["codigo_normalizado"] == "J18.9"
    assert res["categoria_raiz"] == "J18"
    assert res["version_icd"] == 10


def test_05_conservacion_codigo_original():
    res = NormalizadorCodigoCIE10.normalizar_registro_codigo("  j189 ", "10")
    assert res["codigo_original"] == "  j189 "
    assert res["codigo_normalizado"] == "J18.9"


def test_06_diferenciacion_icd9_e_icd10():
    icd9 = NormalizadorCodigoCIE10.normalizar_registro_codigo("486", 9)
    icd10 = NormalizadorCodigoCIE10.normalizar_registro_codigo("U071", 10)
    assert icd9["es_icd10_valido"] is False
    assert icd9["motivo_rechazo"] == "version_icd9_no_convertida"
    assert icd9["version_icd"] == 9
    assert icd10["es_icd10_valido"] is True
    assert icd10["codigo_normalizado"] == "U07.1"


def test_07_rechazo_codigos_invalidos():
    inv1 = NormalizadorCodigoCIE10.normalizar_registro_codigo("INVALIDO", 10)
    inv2 = NormalizadorCodigoCIE10.normalizar_registro_codigo("", 10)
    inv3 = NormalizadorCodigoCIE10.normalizar_registro_codigo("J20.0", 99)
    assert inv1["es_icd10_valido"] is False and inv1["motivo_rechazo"] == "formato_cie10_invalido"
    assert inv2["es_icd10_valido"] is False
    assert inv3["es_icd10_valido"] is False and inv3["motivo_rechazo"] == "version_icd_no_admitida"


def test_08_join_correcto_por_subject_id_y_hadm_id():
    df_base = pd.DataFrame(
        {"subject_id": [1, 1], "stay_id": [101, 102], "hadm_id": [1001, 1002]}
    )
    df_icd10 = pd.DataFrame(
        {
            "subject_id": [1],
            "hadm_id": [1002],
            "codigo_compacto": ["J200"],
            "codigo_normalizado": ["J20.0"],
            "codigo_original": ["J200"],
            "categoria_raiz": ["J20"],
        }
    )
    integrador = IntegradorDiagnosticosAdmision()
    res = integrador.integrar(df_base=df_base, df_icd10=df_icd10, df_icd9=pd.DataFrame())
    df_int = res["df_integrado"]
    assert df_int.iloc[0]["cobertura_diagnostica"] == 0
    assert df_int.iloc[1]["cobertura_diagnostica"] == 1
    assert df_int.iloc[1]["codigos_cie10_episodio"] == "J20.0"


def test_09_prevencion_join_solo_por_subject_id_cuando_existe_hadm_id():
    # Si la fuente diagnóstica solo tiene subject_id sin hadm_id ni stay_id debe fallar
    df_base = pd.DataFrame({"subject_id": [1], "hadm_id": [1001], "stay_id": [101]})
    df_sin_episodio = pd.DataFrame(
        {
            "subject_id": [1],
            "codigo_compacto": ["J200"],
            "codigo_normalizado": ["J20.0"],
            "codigo_original": ["J200"],
            "categoria_raiz": ["J20"],
        }
    )
    integrador = IntegradorDiagnosticosAdmision()
    with pytest.raises(ValueError, match="subject_id"):
        integrador.integrar(df_base=df_base, df_icd10=df_sin_episodio, df_icd9=pd.DataFrame())

    with pytest.raises(ValueError, match="hadm_id o stay_id"):
        ValidadorEsquemaFuente.validar_columnas_diagnosticos(
            pd.DataFrame({"subject_id": [1], "icd_code": ["J20.0"], "icd_version": [10]})
        )


def test_10_deteccion_multiplicacion_filas_en_join_muchos_diagnosticos():
    # Una admisión con 3 diagnósticos NO debe multiplicar la fila del dataset base
    df_base = pd.DataFrame({"subject_id": [1], "stay_id": [101], "hadm_id": [1001]})
    df_icd10 = pd.DataFrame(
        {
            "subject_id": [1, 1, 1],
            "hadm_id": [1001, 1001, 1001],
            "codigo_compacto": ["J200", "I2699", "J90"],
            "codigo_normalizado": ["J20.0", "I26.99", "J90"],
            "codigo_original": ["J200", "I2699", "J90"],
            "categoria_raiz": ["J20", "I26", "J90"],
        }
    )
    integrador = IntegradorDiagnosticosAdmision()
    res = integrador.integrar(df_base=df_base, df_icd10=df_icd10, df_icd9=pd.DataFrame())
    assert len(res["df_integrado"]) == 1
    assert res["df_integrado"].iloc[0]["cantidad_diagnosticos_episodio"] == 3
    assert res["resumen_join"]["duplicacion_filas_por_join"] == 0
    assert res["resumen_join"]["cardinalidad_verificada"] == "muchos_a_uno_agregado"


def test_11_generacion_etiqueta_positiva():
    norm = NormalizadorCodigoCIE10(_cargar_catalogo_dict())
    gen = GeneradorEtiquetasRespiratorias(norm)
    df_int = pd.DataFrame({"subject_id": [1], "cobertura_diagnostica": [1]})
    episodios = [[{"codigo_compacto": "I2699", "codigo_normalizado": "I26.99", "categoria_raiz": "I26", "titulo": "PE"}]]
    res = gen.generar_para_cohorte(df_int, episodios)
    assert res["df_etiquetado"].iloc[0]["dx_embolia_pulmonar"] == 1


def test_12_generacion_etiqueta_negativa_con_cobertura():
    norm = NormalizadorCodigoCIE10(_cargar_catalogo_dict())
    gen = GeneradorEtiquetasRespiratorias(norm)
    df_int = pd.DataFrame({"subject_id": [1], "cobertura_diagnostica": [1]})
    episodios = [[{"codigo_compacto": "K3580", "codigo_normalizado": "K35.80", "categoria_raiz": "K35", "titulo": "Apendicitis"}]]
    res = gen.generar_para_cohorte(df_int, episodios)
    assert res["df_etiquetado"].iloc[0]["dx_embolia_pulmonar"] == 0


def test_13_generacion_etiqueta_desconocida_sin_cobertura():
    norm = NormalizadorCodigoCIE10(_cargar_catalogo_dict())
    gen = GeneradorEtiquetasRespiratorias(norm)
    df_int = pd.DataFrame({"subject_id": [1], "cobertura_diagnostica": [0]})
    res = gen.generar_para_cohorte(df_int, [[]])
    assert pd.isna(res["df_etiquetado"].iloc[0]["dx_embolia_pulmonar"])
    assert res["etiquetas_meta"]["embolia_pulmonar"]["registros_desconocidos"] == 1


def test_14_exclusion_chiefcomplaint_como_etiqueta(tmp_path: Path):
    # Paciente 0 tiene chiefcomplaint="ILI" y paciente 1 tiene chiefcomplaint="PE", pero ninguno tiene código CIE-10 positivo
    df_base = _crear_base_ficticia(n_pacientes=6, visitas_extra=False)
    df_dx = _crear_diagnosticos_ficticios(df_base, {})
    norm = NormalizadorCodigoCIE10(_cargar_catalogo_dict())
    res = GeneradorEtiquetasRespiratorias(norm).generar_para_cohorte(
        IntegradorDiagnosticosAdmision().integrar(
            df_base=df_base,
            df_icd10=CargadorDiagnosticosCIE10(norm).cargar_y_normalizar(
                _guardar_csv_tmp(df_dx, tmp_path / "dx.csv")
            )["df_icd10"],
            df_icd9=pd.DataFrame(),
        )["df_integrado"],
        [[] for _ in range(len(df_base))],
    )
    assert int((res["df_etiquetado"]["dx_influenza"] == 1).sum()) == 0
    assert int((res["df_etiquetado"]["dx_embolia_pulmonar"] == 1).sum()) == 0


def test_15_exclusion_codigos_sintomas_y_antecedentes():
    norm = NormalizadorCodigoCIE10(_cargar_catalogo_dict())
    gen = GeneradorEtiquetasRespiratorias(norm)
    df_int = pd.DataFrame({"subject_id": [1, 2, 3], "cobertura_diagnostica": [1, 1, 1]})
    episodios = [
        [{"codigo_compacto": "R0902", "codigo_normalizado": "R09.02", "categoria_raiz": "R09", "titulo": "Hypoxemia"}],
        [{"codigo_compacto": "Z86711", "codigo_normalizado": "Z86.711", "categoria_raiz": "Z86", "titulo": "Personal hx PE"}],
        [{"codigo_compacto": "R092", "codigo_normalizado": "R09.2", "categoria_raiz": "R09", "titulo": "Respiratory arrest"}],
    ]
    res = gen.generar_para_cohorte(df_int, episodios)
    assert res["df_etiquetado"].iloc[0]["dx_paro_respiratorio"] == 0
    assert res["df_etiquetado"].iloc[0]["dx_insuficiencia_respiratoria"] == 0
    assert res["df_etiquetado"].iloc[1]["dx_embolia_pulmonar"] == 0
    assert res["df_etiquetado"].iloc[2]["dx_paro_respiratorio"] == 1
    assert res["df_etiquetado"].iloc[2]["dx_neumonia"] == 0


def test_16_conteo_por_pacientes_unicos(tmp_path: Path):
    # Paciente 0 tiene 2 visitas con el mismo hadm_id o distinta visita; cuenta como 1 paciente único
    df_base = _crear_base_ficticia(n_pacientes=6, visitas_extra=True)
    # Asignamos J20.0 a paciente 0 en TODAS sus admisiones
    filas_dx = []
    for _, f in df_base.iterrows():
        cod = "J20.0" if int(f["subject_id"]) == 90000 else "K35.80"
        filas_dx.append({"subject_id": int(f["subject_id"]), "hadm_id": int(f["hadm_id"]), "icd_code": cod, "icd_version": 10})
    r_base = _guardar_csv_tmp(df_base, tmp_path / "base.csv")
    r_dx = _guardar_csv_tmp(pd.DataFrame(filas_dx), tmp_path / "dx.csv")

    res = ejecutar_integracion_fase2(
        base_dataset_path=r_base,
        diagnoses_path=r_dx,
        output_path=tmp_path / "v2.csv",
        reports_dir=tmp_path / "rep",
        models_dir=tmp_path / "mod",
        min_positive_patients=20,
        force=True,
    )
    meta_b = res["manifiesto"]["etiquetas_creadas"]["bronquitis_aguda"]
    assert meta_b["positivos_unicos"] == 1
    assert meta_b["negativos_unicos"] == 5


def test_17_prevencion_fuga_de_informacion(tmp_path: Path):
    df_base = _crear_base_ficticia(n_pacientes=46, visitas_extra=False)
    df_dx = _crear_diagnosticos_ficticios(df_base, {"J20.0": list(range(22))})
    r_base = _guardar_csv_tmp(df_base, tmp_path / "base.csv")
    r_dx = _guardar_csv_tmp(df_dx, tmp_path / "dx.csv")

    res = ejecutar_integracion_fase2(
        base_dataset_path=r_base,
        diagnoses_path=r_dx,
        output_path=tmp_path / "v2.csv",
        reports_dir=tmp_path / "rep",
        models_dir=tmp_path / "mod",
        min_positive_patients=20,
        seed=42,
        force=True,
    )
    b = next(x for x in res["auditoria"]["ranking"] if x["modelo_id"] == "bronquitis_aguda")
    cand = set(b["variables_candidatas"])
    excl = {e["variable"] for e in b["variables_excluidas"]}
    assert not cand.intersection({"dx_bronquitis_aguda", "dx_neumonia", "chiefcomplaint", "codigos_cie10_episodio", "descripciones_cie10_episodio", "subject_id", "hadm_id", "stay_id"})
    assert {"dx_bronquitis_aguda", "chiefcomplaint", "codigos_cie10_episodio", "descripciones_cie10_episodio"}.issubset(excl)


def test_18_division_sin_pacientes_repetidos():
    df = _crear_base_ficticia(n_pacientes=46, visitas_extra=True)
    sujetos_pos = set(range(90000, 90022))
    df["dx_bronquitis_aguda"] = df["subject_id"].apply(lambda s: 1 if s in sujetos_pos else 0).astype("Int64")
    res = validar_division_preliminar_por_paciente(df, "subject_id", "dx_bronquitis_aguda", semilla=42)
    assert res["factible"] is True
    assert res["interseccion_pacientes"] == 0
    assert res["pacientes_positivos_test"] > 0
    assert res["pacientes_negativos_test"] > 0


def test_19_reproducibilidad_con_seed_42(tmp_path: Path):
    df_base = _crear_base_ficticia(n_pacientes=46, visitas_extra=False)
    df_dx = _crear_diagnosticos_ficticios(df_base, {"J20.0": list(range(22))})
    r_base = _guardar_csv_tmp(df_base, tmp_path / "base.csv")
    r_dx = _guardar_csv_tmp(df_dx, tmp_path / "dx.csv")

    r1 = ejecutar_integracion_fase2(
        base_dataset_path=r_base,
        diagnoses_path=r_dx,
        output_path=tmp_path / "v2a.csv",
        reports_dir=tmp_path / "ra",
        models_dir=tmp_path / "ma",
        seed=42,
        force=True,
    )
    r2 = ejecutar_integracion_fase2(
        base_dataset_path=r_base,
        diagnoses_path=r_dx,
        output_path=tmp_path / "v2b.csv",
        reports_dir=tmp_path / "rb",
        models_dir=tmp_path / "mb",
        seed=42,
        force=True,
    )
    assert [(x["modelo_id"], x["viabilidad"]) for x in r1["auditoria"]["ranking"]] == [
        (x["modelo_id"], x["viabilidad"]) for x in r2["auditoria"]["ranking"]
    ]
    assert r1["salidas_v2"]["sha256_csv"] == r2["salidas_v2"]["sha256_csv"]


def test_20_no_sobrescritura_sin_force(tmp_path: Path):
    df_base = _crear_base_ficticia(n_pacientes=6, visitas_extra=False)
    df_dx = _crear_diagnosticos_ficticios(df_base, {})
    r_base = _guardar_csv_tmp(df_base, tmp_path / "base.csv")
    r_dx = _guardar_csv_tmp(df_dx, tmp_path / "dx.csv")
    out_csv = tmp_path / "v2.csv"
    out_csv.write_text("contenido_protegido", encoding="utf-8")

    with pytest.raises(FileExistsError):
        ejecutar_integracion_fase2(
            base_dataset_path=r_base,
            diagnoses_path=r_dx,
            output_path=out_csv,
            reports_dir=tmp_path / "rep",
            models_dir=tmp_path / "mod",
            force=False,
        )
    assert out_csv.read_text(encoding="utf-8") == "contenido_protegido"


def test_21_generacion_manifiesto_sin_rutas_absolutas(tmp_path: Path):
    df_base = _crear_base_ficticia(n_pacientes=46, visitas_extra=False)
    df_dx = _crear_diagnosticos_ficticios(df_base, {"J20.0": list(range(22))})
    r_base = _guardar_csv_tmp(df_base, tmp_path / "base.csv")
    r_dx = _guardar_csv_tmp(df_dx, tmp_path / "dx.csv")

    res = ejecutar_integracion_fase2(
        base_dataset_path=r_base,
        diagnoses_path=r_dx,
        output_path=tmp_path / "v2.csv",
        reports_dir=tmp_path / "rep",
        models_dir=tmp_path / "mod",
        seed=42,
        force=True,
    )
    man = json.loads((tmp_path / "v2_manifest.json").read_text(encoding="utf-8"))
    for k in (
        "nombre_dataset",
        "version",
        "fecha_creacion_utc",
        "archivos_fuente",
        "sha256_salida_csv",
        "numero_filas",
        "numero_columnas",
        "pacientes_unicos",
        "cobertura_diagnostica",
        "etiquetas_creadas",
        "version_catalogo",
        "seed",
        "entorno_ejecucion",
    ):
        assert k in man
    assert "C:\\" not in json.dumps(man)


def test_22_hash_reproducible_configuracion(tmp_path: Path):
    df_base = _crear_base_ficticia(n_pacientes=46, visitas_extra=False)
    df_dx = _crear_diagnosticos_ficticios(df_base, {"J20.0": list(range(22))})
    r_base = _guardar_csv_tmp(df_base, tmp_path / "base.csv")
    r_dx = _guardar_csv_tmp(df_dx, tmp_path / "dx.csv")
    models_dir = tmp_path / "mod"

    res = ejecutar_integracion_fase2(
        base_dataset_path=r_base,
        diagnoses_path=r_dx,
        output_path=tmp_path / "v2.csv",
        reports_dir=tmp_path / "rep",
        models_dir=models_dir,
        force=True,
    )
    assert res["salidas_v2"]["sha256_csv"] == calcular_sha256_archivo(tmp_path / "v2.csv")
    cfg = json.loads((models_dir / "bronquitis_aguda" / "configuracion.json").read_text(encoding="utf-8"))
    assert len(cfg["hash_configuracion"]) == 64
    assert cfg["estado"] == "EXPLORATORIO"
    assert not list(models_dir.rglob("*.pkl"))


def test_23_creacion_informes_fase2(tmp_path: Path):
    df_base = _crear_base_ficticia(n_pacientes=46, visitas_extra=False)
    df_dx = _crear_diagnosticos_ficticios(df_base, {"J20.0": list(range(22))})
    r_base = _guardar_csv_tmp(df_base, tmp_path / "base.csv")
    r_dx = _guardar_csv_tmp(df_dx, tmp_path / "dx.csv")
    rep = tmp_path / "rep_fase2"

    ejecutar_integracion_fase2(
        base_dataset_path=r_base,
        diagnoses_path=r_dx,
        output_path=tmp_path / "v2.csv",
        reports_dir=rep,
        models_dir=tmp_path / "mod",
        force=True,
    )
    for nombre in (
        "integracion_fuentes.json",
        "integracion_fuentes.csv",
        "diagnosticos_cie10_encontrados.json",
        "diagnosticos_cie10_encontrados.csv",
        "calidad_dataset_v2.json",
        "calidad_dataset_v2.csv",
        "ranking_modelos_fase2.json",
        "ranking_modelos_fase2.csv",
        "cobertura_diagnostica.json",
        "sesgos_etiquetado.json",
        "inconsistencias_cie10.json",
        "resumen_fase_2.md",
    ):
        assert (rep / nombre).exists()


def test_24_seleccion_maxima_10_modelos(tmp_path: Path):
    # 11 enfermedades nuevas viables (>=21 positivos y >=20 negativos): tope estricto top_n=10
    df_base = _crear_base_ficticia(n_pacientes=45, visitas_extra=False)
    mapa = {
        cod: list(range(21))
        for cod in ("J20.0", "J10.1", "U07.1", "A15.0", "J47.0", "J90", "J84.1", "I26.0", "C34.9", "J80", "J04.0")
    }
    df_dx = _crear_diagnosticos_ficticios(df_base, mapa)
    models_dir = tmp_path / "mod10"
    res = ejecutar_integracion_fase2(
        base_dataset_path=_guardar_csv_tmp(df_base, tmp_path / "base.csv"),
        diagnoses_path=_guardar_csv_tmp(df_dx, tmp_path / "dx.csv"),
        output_path=tmp_path / "v2.csv",
        reports_dir=tmp_path / "rep",
        models_dir=models_dir,
        top_n=10,
        force=True,
    )
    assert len(res["auditoria"]["seleccionados"]) == 10
    assert len(list(models_dir.iterdir())) == 10


def test_25_rechazo_modelos_menos_20_positivos(tmp_path: Path):
    df_base = _crear_base_ficticia(n_pacientes=45, visitas_extra=False)
    df_dx = _crear_diagnosticos_ficticios(df_base, {"J20.0": list(range(19))})
    models_dir = tmp_path / "mod_rej"
    res = ejecutar_integracion_fase2(
        base_dataset_path=_guardar_csv_tmp(df_base, tmp_path / "base.csv"),
        diagnoses_path=_guardar_csv_tmp(df_dx, tmp_path / "dx.csv"),
        output_path=tmp_path / "v2.csv",
        reports_dir=tmp_path / "rep",
        models_dir=models_dir,
        min_positive_patients=20,
        force=True,
    )
    item = next(x for x in res["auditoria"]["ranking"] if x["modelo_id"] == "bronquitis_aguda")
    assert item["pacientes_positivos_unicos"] == 19
    assert item["estado"] == "DATOS_INSUFICIENTES"
    assert item["viable_nuevo_modelo"] is False
    assert not (models_dir / "bronquitis_aguda").exists()


def test_26_preservacion_cuatro_modelos_existentes():
    for enf in ("neumonia", "insuficiencia_respiratoria", "epoc", "asma"):
        carpeta = RUTA_MODELOS_PREDETERMINADA / enf
        assert (carpeta / f"modelo_{enf}_v1.pkl").exists()
        with open(carpeta / "configuracion.json", encoding="utf-8") as f:
            assert json.load(f)["estado"] == "CANDIDATO"
        res = inferir_enfermedad(enf, {"grupo_edad": "65+", "spo2_cat": "92-93"})
        assert 0.0 <= res["probabilidades"]["presencia"] <= 1.0


def test_27_control_acceso_administrativo_fase2(tmp_path: Path, monkeypatch):
    _run_con_api_fase2(tmp_path, monkeypatch, verificar_privacidad=False)


def test_28_ausencia_identificadores_pacientes_en_endpoints(tmp_path: Path, monkeypatch):
    _run_con_api_fase2(tmp_path, monkeypatch, verificar_privacidad=True)


def test_29_estado_bloqueado_por_fuente_cuando_faltan_archivos(tmp_path: Path):
    if not RUTA_DATASET_PREDETERMINADA.exists():
        pytest.skip("Dataset base prosys_dataset_final_v1.csv excluido del repositorio público.")
    rep = tmp_path / "rep_bloqueado"
    out_csv = tmp_path / "no_debe_existir_v2.csv"
    rc = cli_build_main(
        [
            "--base-dataset",
            str(RUTA_DATASET_PREDETERMINADA),
            "--diagnoses",
            str(tmp_path / "no_existe_diagnoses.csv.gz"),
            "--output",
            str(out_csv),
            "--reports-dir",
            str(rep),
            "--force",
        ]
    )
    assert rc == 2
    assert not out_csv.exists()
    est = json.loads((rep / "integracion_fuentes.json").read_text(encoding="utf-8"))
    assert est["estado_general"] == "BLOQUEADO_POR_FUENTE"
    assert "ESTADO GENERAL: BLOQUEADO_POR_FUENTE" in (rep / "resumen_fase_2.md").read_text(encoding="utf-8")


def test_30_compatibilidad_audit_models_fase1_sobre_v2(tmp_path: Path):
    # Verifica compatibilidad del dataset ampliado con etiquetas NA y cobertura en auditoría Fase 1
    df_base = _crear_base_ficticia(n_pacientes=48, visitas_extra=False, con_sin_cobertura=True)
    df_dx = _crear_diagnosticos_ficticios(df_base, {"J20.0": list(range(22))})
    v2_csv = tmp_path / "v2_compat.csv"
    ejecutar_integracion_fase2(
        base_dataset_path=_guardar_csv_tmp(df_base, tmp_path / "base.csv"),
        diagnoses_path=_guardar_csv_tmp(df_dx, tmp_path / "dx.csv"),
        output_path=v2_csv,
        reports_dir=tmp_path / "rep2",
        models_dir=tmp_path / "mod2",
        force=True,
    )
    aud_v2 = ejecutar_auditoria_fase1(
        dataset_path=v2_csv,
        output_dir=tmp_path / "rep1_sobre_v2",
        models_dir=tmp_path / "mod1",
        min_positive_patients=20,
        force=True,
    )
    b = next(x for x in aud_v2["auditoria"]["modelos_evaluados"] if x["id_modelo"] == "bronquitis_aguda")
    assert b["pacientes_positivos_unicos"] == 22
    # Verificar que los 4 episodios sin cobertura (NA) no fueron sumados como negativos
    assert b["registros_positivos"] + b["registros_negativos"] == len(df_base) - 4


def _guardar_csv_tmp(df: pd.DataFrame, ruta: Path) -> Path:
    df.to_csv(ruta, index=False, encoding="utf-8")
    return ruta


def _run_con_api_fase2(tmp_path: Path, monkeypatch, verificar_privacidad: bool) -> None:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)

    db = TestingSession()
    try:
        db.add_all(
            [
                Rol(id_rol=1, nombre="admin", descripcion="Administrador"),
                Rol(id_rol=2, nombre="especialista", descripcion="Especialista"),
            ]
        )
        adm = Usuario(email="adm_f2@prosys.pe", password_hash=cifrar_password("Adm123"), estado="aprobado")
        esp = Usuario(email="esp_f2@prosys.pe", password_hash=cifrar_password("Esp123"), estado="aprobado")
        db.add_all([adm, esp])
        db.flush()
        db.add_all(
            [
                UsuarioRol(id_usuario=adm.id_usuario, id_rol=1),
                UsuarioRol(id_usuario=esp.id_usuario, id_rol=2),
            ]
        )
        db.commit()
        db.refresh(adm)
        db.refresh(esp)
    finally:
        db.close()

    h_adm = {"Authorization": f"Bearer {crear_token(adm.id_usuario)}"}
    h_esp = {"Authorization": f"Bearer {crear_token(esp.id_usuario)}"}

    try:
        assert client.get("/api/admin/modelos/fase2/estado").status_code == 401
        assert client.get("/api/admin/modelos/fase2/estado", headers=h_esp).status_code == 403
        assert client.get("/api/admin/modelos/fase2/ranking", headers=h_esp).status_code == 403

        rep_vacio = tmp_path / "rep_vacio"
        rep_vacio.mkdir()
        monkeypatch.setattr(admin_modelos_router, "RUTA_REPORTES_FASE2", rep_vacio)
        assert client.get("/api/admin/modelos/fase2/estado", headers=h_adm).status_code == 503

        df_base = _crear_base_ficticia(n_pacientes=46, visitas_extra=False)
        df_dx = _crear_diagnosticos_ficticios(df_base, {"J20.0": list(range(22))})
        rep_ok = tmp_path / "rep_ok"
        ejecutar_integracion_fase2(
            base_dataset_path=_guardar_csv_tmp(df_base, tmp_path / "base.csv"),
            diagnoses_path=_guardar_csv_tmp(df_dx, tmp_path / "dx.csv"),
            output_path=tmp_path / "v2.csv",
            reports_dir=rep_ok,
            models_dir=tmp_path / "mod",
            force=True,
        )
        monkeypatch.setattr(admin_modelos_router, "RUTA_REPORTES_FASE2", rep_ok)

        r_est = client.get("/api/admin/modelos/fase2/estado", headers=h_adm)
        r_cob = client.get("/api/admin/modelos/fase2/cobertura", headers=h_adm)
        r_rnk = client.get("/api/admin/modelos/fase2/ranking", headers=h_adm)
        r_det = client.get("/api/admin/modelos/fase2/candidatos/bronquitis_aguda", headers=h_adm)
        r_404 = client.get("/api/admin/modelos/fase2/candidatos/inexistente", headers=h_adm)

        assert r_est.status_code == 200 and r_est.json()["dataset_v2_construido"] is True
        assert r_cob.status_code == 200 and r_cob.json()["cobertura_visitas_pct"] == 100.0
        assert r_rnk.status_code == 200 and r_rnk.json()["cantidad_seleccionados"] == 1
        assert r_det.status_code == 200 and r_det.json()["estado"] == "EXPLORATORIO"
        assert r_404.status_code == 404

        if verificar_privacidad:
            cuerpo_total = json.dumps(
                [r_est.json(), r_cob.json(), r_rnk.json(), r_det.json()],
                ensure_ascii=False,
            )
            assert "subject_id" not in cuerpo_total
            assert "hadm_id" not in cuerpo_total
            assert "stay_id" not in cuerpo_total
            assert "90000" not in cuerpo_total
            assert "C:\\" not in cuerpo_total
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
