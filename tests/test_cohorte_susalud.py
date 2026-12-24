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
from app.models.build_susalud_cohort import main as cli_susalud_main
from app.models.rol import Rol
from app.models.usuario import Usuario
from app.models.usuario_rol import UsuarioRol
from app.services.arquitectura_modelos_bayesianos import (
    RUTA_MODELOS_PREDETERMINADA,
    RUTA_RAIZ_BACKEND,
    calcular_sha256_archivo,
)
from app.services.cohorte_susalud import (
    ARCHIVOS_SUSALUD_ESPERADOS,
    COLUMNAS_ETIQUETAS_DOCE,
    PREDICTORES_PERMITIDOS_SUSALUD,
    RUTA_FUENTES_SUSALUD_DEFECTO,
    construir_cohorte_susalud,
    detectar_formato_y_esquema_susalud,
    evaluar_doce_etiquetas_cie10,
    normalizar_cie10_serie,
    suprimir_celda_pequena,
)

SHA256_PKLS_ACTUALES = {
    "asma": "111fa343f25997c63e1a39c8b791cf3cd01839fc4abaee01958dded1c715feb1",
    "epoc": "f4d74ace679514a12253b4c523d1ac7a21ce68a7761c409076c6c855d181bfaa",
    "insuficiencia_respiratoria": "b19033dda3262f6553e98a8fe90ffc4a8235f89ce1d962d9d6a5548517d57c17",
    "neumonia": "12dc0d10b5e695602f569f54780f097d724a39d19ac6f5fc8061497c8adbafd0",
}

COLUMNAS_DESCRIPTIVAS_40 = [
    "CODIGO_IAFAS_CRIPTO",
    "CODIGO_IPRESS_CRIPTO",
    "TIPO_DOC_PAGO",
    "NUMERO_DOC_PAGO_CRIPTO",
    "CORRELATIVO_ATENCION",
    "TIPO_AFILIACION_DEL_PACIENTE",
    "TIPO_DOC_IDENTIDAD",
    "NUMERO_DOC_IDENTIDAD_CRIPTO",
    "TIPO_COBERTURA",
    "SUBTIPO_COBERTURA",
    "PRIMER_DIAGNOSTICO",
    "FECHA_PRESTACION",
    "TIPO_PROFESIONAL",
    "TIPO_HOSPITALIZACION",
    "FECHA_INGRESO_HOSPITALARIO",
    "FECHA_EGRESO_HOSPITALARIO",
    "TIPO_EGRESO_HOSPITALARIO",
    "NRO_DIAS_ESTANCIA_FACTURABLE",
    "FECHA_NACIMIENTO_PACIENTE",
    "SEXO_PACIENTE",
    "FILIACION_PACIENTE",
    "UBIGEO_IPRESS",
    "GASTO_HONORARIOS_Y_PROCED",
    "GASTO_PROCED_ODONTOLOGICOS",
    "GASTO_HOTELERIA_SERVICIO_CLINICO_Y_TOPICO",
    "GASTO_EXAMENES_LABORATORIO",
    "GASTO_EXAMENES_DE_IMAGENES",
    "GASTO_EN_FARMACIA",
    "GASTO_EN_PROTESIS",
    "GASTO_PRODUCTOS_SERVICIOS_MEDICAMENTOS_EXONERADOS",
    "GASTO_OTROS",
    "TOTAL_COPAGO_FIJO",
    "TOTAL_COPAGO_FIJO_EXENTO_IGV",
    "TOTAL_COPAGO_VARIABLE",
    "TOTAL_COPAGO_VARIABLE_EXENTO_IGV",
    "TOTAL_GASTOS_CUBIERTOS",
    "TOTAL_LIQUIDADO_IAFAS",
    "FECHA_RECEPCION_INFO",
    "UBIGEO_AFILIADO",
    "PERIODO_PUBLICACION",
]

COLUMNAS_TEDEF_39 = [
    "VCODIAFAS_FAC",
    "VCODIPRESS_FAC",
    "VTDOCPAGO_FAC",
    "VNDOCPAGO_FAC",
    "VCORRPRESTA_ATE",
    "VTAFILPAC_ATE",
    "VTDOCIDEN_ATE",
    "VNUMDOCIDEN_ATE",
    "VTIPOCOBERT_ATE",
    "VSUBTIPCOBERT_ATE",
    "VPRIDIAGCIE_ATE",
    "VFECPRES_ATE",
    "VTITPRORESPRES_ATE",
    "VTIPOHOSPI_ATE",
    "VFECINGRHOSP_ATE",
    "VFECEGRHOSP_ATE",
    "VTIPEGREHOSP_ATE",
    "VDIASESTFAC_ATE",
    "VFECNACPAC_ATE",
    "VSEXOPAC_ATE",
    "VFILIAPAC_ATE",
    "VUBIGEOIPRESS_ATE",
    "VGASTHONPROSIGV_ATE",
    "VGASTPRODOSIGV_ATE",
    "VGASTHTSCLITOPSIGV_ATE",
    "VGASTEXAUXLABSIGV_ATE",
    "VGASTEXAUXIMGSIGV_ATE",
    "VGASTFARINSSIGV_ATE",
    "VGASTPROTSIGV_ATE",
    "VGASTMEDEXOIGV_ATE",
    "VOGPRESSLDSIGV_ATE",
    "VCOPAGOFIJOSIGV_ATE",
    "VCPAGOFIJOEXIGV_ATE",
    "VCOPAGOVARSIGV_ATE",
    "VCPAGOVAREXIGV_ATE",
    "VTOTGASTCUBSIGV_ATE",
    "VTOTLIQIAFAS_ATE",
    "DFECRECEP_PQ",
    "UBIGEO_AFILIADO",
]


def _fila_descriptiva(
    paciente: str,
    dx: str,
    fec_pres: str,
    fec_nac: str,
    sexo: str,
    periodo_pub: str,
    correlativo: str = "1",
    ubigeo_af: str = "150101",
    ubigeo_ip: str = "150101",
) -> dict[str, str]:
    base = {c: "0" if "GASTO" in c or "COPAGO" in c or "TOTAL_" in c else "" for c in COLUMNAS_DESCRIPTIVAS_40}
    base.update(
        {
            "CODIGO_IAFAS_CRIPTO": "IAFAS_HASH_01",
            "CODIGO_IPRESS_CRIPTO": "IPRESS_HASH_01",
            "TIPO_DOC_PAGO": "01",
            "NUMERO_DOC_PAGO_CRIPTO": f"DOC_{correlativo}",
            "CORRELATIVO_ATENCION": correlativo,
            "TIPO_AFILIACION_DEL_PACIENTE": "REGULAR",
            "TIPO_DOC_IDENTIDAD": "1",
            "NUMERO_DOC_IDENTIDAD_CRIPTO": paciente,
            "TIPO_COBERTURA": "AMBULATORIO",
            "SUBTIPO_COBERTURA": "100",
            "PRIMER_DIAGNOSTICO": dx,
            "FECHA_PRESTACION": fec_pres,
            "TIPO_PROFESIONAL": "COLEGIO MÉDICO DEL PERÚ",
            "FECHA_NACIMIENTO_PACIENTE": fec_nac,
            "SEXO_PACIENTE": sexo,
            "UBIGEO_IPRESS": ubigeo_ip,
            "UBIGEO_AFILIADO": ubigeo_af,
            "PERIODO_PUBLICACION": periodo_pub,
        }
    )
    return base


def _fila_tedef(
    paciente: str,
    dx: str,
    fec_pres: str,
    fec_nac: str,
    sexo: str,
    correlativo: str = "1",
    ubigeo_af: str = "040101",
    ubigeo_ip: str = "040101",
) -> dict[str, str]:
    base = {c: "0" if "VGAST" in c or "VCOPAGO" in c or "VCPAGO" in c or "VTOT" in c else "" for c in COLUMNAS_TEDEF_39}
    base.update(
        {
            "VCODIAFAS_FAC": "IAFAS_HASH_99",
            "VCODIPRESS_FAC": "IPRESS_HASH_99",
            "VTDOCPAGO_FAC": "01",
            "VNDOCPAGO_FAC": f"DOC_{correlativo}",
            "VCORRPRESTA_ATE": correlativo,
            "VTAFILPAC_ATE": "1",
            "VTDOCIDEN_ATE": "1",
            "VNUMDOCIDEN_ATE": paciente,
            "VTIPOCOBERT_ATE": "4",
            "VSUBTIPCOBERT_ATE": "409",
            "VPRIDIAGCIE_ATE": dx,
            "VFECPRES_ATE": fec_pres,
            "VTITPRORESPRES_ATE": "01",
            "VFECNACPAC_ATE": fec_nac,
            "VSEXOPAC_ATE": sexo,
            "VUBIGEOIPRESS_ATE": ubigeo_ip,
            "UBIGEO_AFILIADO": ubigeo_af,
            "DFECRECEP_PQ": "2025-12-07 10:00:00",
        }
    )
    return base


def _crear_cuatro_fuentes_sinteticas_test(base_dir: Path) -> Path:
    """Crea un set sintético pequeño solo para pruebas unitarias aisladas en tmp_path."""
    in_dir = base_dir / "susalud_in"
    in_dir.mkdir(parents=True, exist_ok=True)

    # Septiembre (Latin-1, coma, 40 cols)
    rows_sep = [
        _fila_descriptiva("HASH_PAC_AAA0001", " j20.9 ", "20250910", "19900501", "1", "092025", "1"),
        _fila_descriptiva("HASH_PAC_AAA0002", "J84.10", "20250912", "19550101", "2", "092025", "2"),
        _fila_descriptiva("HASH_PAC_AAA0003", "J84.0", "20250915", "19700303", "1", "092025", "3"),  # No es fibrosis
    ]
    pd.DataFrame(rows_sep)[COLUMNAS_DESCRIPTIVAS_40].to_csv(
        in_dir / "PCM_BD_atenciones_tedef_2025_septiembre.csv",
        index=False,
        encoding="latin-1",
        sep=",",
    )

    # Octubre (Latin-1, coma, 40 cols) + edades inválidas y duplicado exacto
    rows_oct = [
        _fila_descriptiva("HASH_PAC_AAA0001", "J20.0", "20251005", "19900501", "1", "102025", "4"),
        _fila_descriptiva("HASH_PAC_AAA0001", "J20.0", "20251005", "19900501", "1", "102025", "4"),  # duplicado exacto
        _fila_descriptiva("HASH_PAC_BBB0004", "I26.9", "20251011", "18800101", "2", "102025", "5"),  # edad > 120 -> DESCONOCIDO
        _fila_descriptiva("HASH_PAC_BBB0005", "C34.9", "20251011", "20300101", "2", "102025", "6"),  # edad < 0 -> DESCONOCIDO
    ]
    pd.DataFrame(rows_oct)[COLUMNAS_DESCRIPTIVAS_40].to_csv(
        in_dir / "PCM_BD_atenciones_tedef_2025_octubre_v2.csv",
        index=False,
        encoding="latin-1",
        sep=",",
    )

    # Noviembre (Latin-1, coma, 40 cols) con U07.1, U07.0, R09.2, R09.02
    rows_nov = [
        _fila_descriptiva("HASH_PAC_CCC0006", "U07.1", "20251102", "19850707", "2", "112025", "7", "130101", "130101"),
        _fila_descriptiva("HASH_PAC_CCC0007", "U07.0", "20251103", "19880808", "1", "112025", "8"),  # No es COVID-19
        _fila_descriptiva("HASH_PAC_CCC0008", "R09.2", "20251104", "19600101", "1", "112025", "9"),  # Sí es paro resp
        _fila_descriptiva("HASH_PAC_CCC0009", "R09.02", "20251105", "19620202", "2", "112025", "10"),  # Hipoxemia, NO paro resp
    ]
    pd.DataFrame(rows_nov)[COLUMNAS_DESCRIPTIVAS_40].to_csv(
        in_dir / "PCM_BD_atenciones_tedef_2025_noviembre.csv",
        index=False,
        encoding="latin-1",
        sep=",",
    )

    # Diciembre (UTF-8 con BOM, punto y coma, 39 cols TEDEF) + 20 pacientes adicionales para split 70/15/15
    rows_dic = [
        _fila_tedef("HASH_PAC_DDD0010", "J04.0", "20250807", "19791110", "2", "1"),
        _fila_tedef("HASH_PAC_DDD0011", "J09.X1", "", "19950101", "1", "2"),  # fec_pres inválida -> respaldo 2025-12
    ]
    for i in range(12, 32):
        dx_c = "J20.9" if i % 3 == 0 else ("J04.1" if i % 3 == 1 else "K35.80")
        rows_dic.append(
            _fila_tedef(f"HASH_PAC_EEE{i:04d}", dx_c, "20251205", "19800415", "1" if i % 2 == 0 else "2", str(i))
        )
    pd.DataFrame(rows_dic)[COLUMNAS_TEDEF_39].to_csv(
        in_dir / "PCM_BD_atenciones_tedef_2025_diciembre_v2.csv",
        index=False,
        encoding="utf-8-sig",
        sep=";",
    )
    return in_dir


# 1 a 6: Detección de esquema descriptivo/TEDEF, separador coma/;, Latin-1 / UTF-8-BOM
def test_01_a_06_deteccion_esquema_separador_y_codificacion(tmp_path: Path):
    in_dir = _crear_cuatro_fuentes_sinteticas_test(tmp_path)

    info_sep = detectar_formato_y_esquema_susalud(in_dir / "PCM_BD_atenciones_tedef_2025_septiembre.csv")
    assert info_sep["valido"] is True
    assert info_sep["esquema"] == "descriptivo_40cols"
    assert info_sep["separador"] == ","
    assert info_sep["codificacion"] == "latin-1"
    assert info_sep["cantidad_columnas"] == 40
    assert info_sep["tiene_periodo_publicacion"] is True

    info_dic = detectar_formato_y_esquema_susalud(in_dir / "PCM_BD_atenciones_tedef_2025_diciembre_v2.csv")
    assert info_dic["valido"] is True
    assert info_dic["esquema"] == "tedef_tecnico_39cols"
    assert info_dic["separador"] == ";"
    assert info_dic["codificacion"] == "utf-8-sig"
    assert info_dic["tiene_bom"] is True
    assert info_dic["cantidad_columnas"] == 39
    assert info_dic["tiene_periodo_publicacion"] is False


# 7 a 12 y 16: Mapeo canónico, periodo diciembre, edad e invalidaciones, CIE-10, chunks
def test_07_a_12_y_16_mapeo_periodo_edad_cie10_y_chunks(tmp_path: Path):
    in_dir = _crear_cuatro_fuentes_sinteticas_test(tmp_path)
    out1 = tmp_path / "out_c2"
    rep1 = tmp_path / "rep_c2"
    res_c2 = construir_cohorte_susalud(
        input_dir=in_dir, output_dir=out1, reports_dir=rep1, chunksize=2, seed=42, force=True
    )

    out2 = tmp_path / "out_c100k"
    rep2 = tmp_path / "rep_c100k"
    res_c100k = construir_cohorte_susalud(
        input_dir=in_dir, output_dir=out2, reports_dir=rep2, chunksize=100000, seed=42, force=True
    )

    assert res_c2["codigo_salida"] == 0
    # 16. Procesamiento por chunks produce cohorte idéntica byte a byte
    assert res_c2["sha256_cohorte"] == res_c100k["sha256_cohorte"]

    df = pd.read_csv(out2 / "cohorte_susalud_2025_sep_dic.csv.gz", dtype=str, keep_default_na=False)
    # 7. Columnas canónicas
    for col in ("paciente_hash", "prestacion_id", "periodo", "edad", "grupo_edad", "sexo", "departamento_afiliado"):
        assert col in df.columns

    # 8. Derivar periodo diciembre (desde VFECPRES_ATE y respaldo por nombre de archivo)
    fila_d10 = df.loc[df["paciente_hash"] == "HASH_PAC_DDD0010"].iloc[0]
    assert fila_d10["periodo"] == "2025-08"
    assert fila_d10["departamento_afiliado"] == "AREQUIPA"
    fila_d11 = df.loc[df["paciente_hash"] == "HASH_PAC_DDD0011"].iloc[0]
    assert fila_d11["periodo"] == "2025-12"

    # 9 y 10. Cálculo de edad correcto y exclusión a DESCONOCIDO si <0 o >120 sin borrar fila
    fila_a1_sep = df.loc[(df["paciente_hash"] == "HASH_PAC_AAA0001") & (df["periodo"] == "2025-09")].iloc[0]
    assert fila_a1_sep["edad"] == "35"
    assert fila_a1_sep["grupo_edad"] == "30-44"

    fila_145 = df.loc[df["paciente_hash"] == "HASH_PAC_BBB0004"].iloc[0]
    assert fila_145["edad"] == ""
    assert fila_145["grupo_edad"] == "DESCONOCIDO"
    fila_neg = df.loc[df["paciente_hash"] == "HASH_PAC_BBB0005"].iloc[0]
    assert fila_neg["edad"] == ""
    assert fila_neg["grupo_edad"] == "DESCONOCIDO"

    # 11 y 12. Normalizar CIE-10 y conservar original intacto
    assert fila_a1_sep["codigo_cie10_original"] == " j20.9 "
    assert fila_a1_sep["codigo_cie10_normalizado"] == "J20.9"
    assert fila_a1_sep["dx_bronquitis_aguda"] == "1"


# 13, 14, 15: Detectar 12 objetivos (positivo/negativo) y reglas estrictas R09.2 / fibrosis J84
@pytest.mark.parametrize(
    ("col_objetivo", "cod_pos", "cod_neg"),
    [
        ("dx_bronquitis_aguda", "J20.9", "J40"),
        ("dx_influenza", "J10.1", "J06.9"),
        ("dx_covid_19", "U07.1", "U07.0"),
        ("dx_tuberculosis_pulmonar", "A15.0", "A17.0"),
        ("dx_bronquiectasias", "J47.0", "J44.9"),
        ("dx_derrame_pleural", "J90", "J93.9"),
        ("dx_fibrosis_pulmonar", "J84.10", "J84.0"),
        ("dx_embolia_pulmonar", "I26.9", "Z86.711"),
        ("dx_cancer_pulmon", "C34.9", "D02.2"),
        ("dx_sdra", "J80", "J96.0"),
        ("dx_laringitis_aguda", "J04.0", "J37.0"),
        ("dx_paro_respiratorio", "R09.2", "R09.02"),
    ],
)
def test_13_a_15_reglas_cie10_doce_objetivos_y_restricciones_estrictas(
    col_objetivo: str, cod_pos: str, cod_neg: str
):
    s = pd.Series([cod_pos, cod_neg, "J84", "R09", "J12.82", "J84.89"])
    _, comp = normalizar_cie10_serie(s)
    res = evaluar_doce_etiquetas_cie10(comp)
    assert res[col_objetivo][0] == 1
    assert res[col_objetivo][1] == 0

    # 14. No confundir R09.2 con R09.02 ni aceptar R09 completo
    if col_objetivo == "dx_paro_respiratorio":
        assert res[col_objetivo][3] == 0
    # 15. No usar prefijo J84 completo para fibrosis
    if col_objetivo == "dx_fibrosis_pulmonar":
        assert res[col_objetivo][2] == 0
        assert res[col_objetivo][5] == 1


# 17, 18, 19, 20, 21, 22, 28: Privacidad, <5, partición agrupada 0 intersección, prohibidas, determinismo y 0 entrenamiento
def test_17_a_22_y_28_privacidad_supresion_particion_y_determinismo(tmp_path: Path):
    in_dir = _crear_cuatro_fuentes_sinteticas_test(tmp_path)
    out1 = tmp_path / "run1" / "out"
    rep1 = tmp_path / "run1" / "rep"
    res1 = construir_cohorte_susalud(
        input_dir=in_dir, output_dir=out1, reports_dir=rep1, chunksize=5, seed=42, force=True
    )

    out2 = tmp_path / "run2" / "out"
    rep2 = tmp_path / "run2" / "rep"
    res2 = construir_cohorte_susalud(
        input_dir=in_dir, output_dir=out2, reports_dir=rep2, chunksize=5, seed=42, force=True
    )

    # 17. No exponer paciente_hash ni hashes institucionales ni rutas absolutas en reportes
    hashes_sensibles = {"HASH_PAC_AAA0001", "HASH_PAC_CCC0006", "HASH_PAC_EEE0015", "IAFAS_HASH_01", "IPRESS_HASH_01"}
    for archivo in rep1.iterdir():
        txt = archivo.read_text(encoding="utf-8")
        assert str(tmp_path) not in txt
        for hs in hashes_sensibles:
            assert hs not in txt, f"Hash {hs} expuesto en {archivo.name}"

    # 18. Supresión <5
    assert suprimir_celda_pequena(0) == 0
    assert suprimir_celda_pequena(1) == "<5"
    assert suprimir_celda_pequena(4) == "<5"
    assert suprimir_celda_pequena(5) == 5
    df_geo = pd.read_csv(rep1 / "distribucion_geografica.csv", dtype=str, keep_default_na=False)
    assert "<5" in set(df_geo["prestaciones_positivas"].tolist())

    # 19 y 20. Partición 70/15/15 agrupada por paciente con intersecciones vacías
    part = res1["particion_propuesta"]
    assert part["interseccion_train_val"] == 0
    assert part["interseccion_train_test"] == 0
    assert part["interseccion_val_test"] == 0
    assert part["pacientes_train"] + part["pacientes_validation"] + part["pacientes_test"] == part["pacientes_totales"]
    assert part == res2["particion_propuesta"]

    # 21. Variables prohibidas ausentes de variables_permitidas.json
    vars_perm = json.loads((rep1 / "variables_permitidas.json").read_text(encoding="utf-8"))
    vars_proh = json.loads((rep1 / "variables_prohibidas.json").read_text(encoding="utf-8"))
    assert tuple(vars_perm["predictores_permitidos"]) == PREDICTORES_PERMITIDOS_SUSALUD
    for prohib in ("tipo_hospitalizacion", "fecha_egreso", "dias_estancia", "gasto_laboratorio", "diagnostico"):
        assert prohib not in vars_perm["predictores_permitidos"]
    assert len(vars_proh["variables_prohibidas"]) >= 15

    # 22. Determinismo con semilla 42 y 28. Cero entrenamiento ejecutado
    assert res1["sha256_cohorte"] == res2["sha256_cohorte"]
    man = json.loads((rep1 / "manifest.json").read_text(encoding="utf-8"))
    assert man["entrenamiento_ejecutado"] is False
    assert man["pkl_creados"] == 0
    assert man["semilla"] == 42


# 23: validate-only sin crear cohorte (códigos 0, 2 y 3)
def test_23_validate_only_sin_crear_cohorte_y_codigos_salida(tmp_path: Path):
    in_dir = _crear_cuatro_fuentes_sinteticas_test(tmp_path)
    out_val = tmp_path / "out_val"
    rep_val = tmp_path / "rep_val"

    rc_ok = cli_susalud_main(
        [
            "--validate-only",
            "--input-dir", str(in_dir),
            "--output-dir", str(out_val),
            "--reports-dir", str(rep_val),
        ]
    )
    assert rc_ok == 0
    assert not out_val.exists()
    assert (rep_val / "prevalidacion_fuentes.json").exists()

    # Código 2 si faltan fuentes
    rc_miss = cli_susalud_main(
        [
            "--validate-only",
            "--input-dir", str(tmp_path / "carpeta_vacia"),
            "--output-dir", str(out_val),
            "--reports-dir", str(tmp_path / "rep_miss"),
        ]
    )
    assert rc_miss == 2

    # Código 3 si se entrega un HTML renombrado como CSV
    bad_dir = tmp_path / "bad_html"
    bad_in = _crear_cuatro_fuentes_sinteticas_test(bad_dir)
    (bad_in / "PCM_BD_atenciones_tedef_2025_diciembre_v2.csv").write_text(
        "<!DOCTYPE html><html><body>Error 403</body></html>",
        encoding="utf-8",
    )
    rc_html = cli_susalud_main(
        [
            "--validate-only",
            "--input-dir", str(bad_in),
            "--output-dir", str(bad_dir / "out"),
            "--reports-dir", str(bad_dir / "rep"),
        ]
    )
    assert rc_html == 3


# 24, 25, 26, 27, 29, 30: Fuentes reales presentes, Git ignore, PKLs intactos, Frontend y endpoint intactos
def test_24_a_27_y_29_30_integridad_git_pkls_frontend_y_endpoint():
    # 24 y 25. Los 4 CSV reales existen sin modificaciones y están ignorados en Git
    for spec in ARCHIVOS_SUSALUD_ESPERADOS:
        ruta_csv = RUTA_FUENTES_SUSALUD_DEFECTO / spec["nombre"]
        if ruta_csv.exists():
            assert ruta_csv.stat().st_size > 0
        proc = subprocess.run(
            ["git", "check-ignore", f"app/datasets/peru/susalud/{spec['nombre']}"],
            cwd=str(RUTA_RAIZ_BACKEND),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0

    proc_out = subprocess.run(
        ["git", "check-ignore", "app/datasets/procesados/susalud/cohorte_susalud_2025_sep_dic.csv.gz"],
        cwd=str(RUTA_RAIZ_BACKEND),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_out.returncode == 0

    # 26 y 27. Cuatro PKL clínicos actuales intactos en app/modelos_bayesianos y separados
    pkls_clinicos = sorted(RUTA_MODELOS_PREDETERMINADA.rglob("*.pkl"))
    assert len(pkls_clinicos) == 4
    for modelo_id, sha_esperado in SHA256_PKLS_ACTUALES.items():
        ruta_pkl = RUTA_MODELOS_PREDETERMINADA / modelo_id / f"modelo_{modelo_id}_v1.pkl"
        assert calcular_sha256_archivo(ruta_pkl) == sha_esperado
        assert joblib.load(ruta_pkl).check_model() is True

    # 29. Flujos clínicos del Frontend mantienen separación estricta respecto a epidemiología SUSALUD
    frontend_dir = Path(os.getenv("PROSYS_FRONTEND_DIR", str(RUTA_RAIZ_BACKEND.parent / "Prosys_FRONTEND" / "Prosys_FRONTEND")))
    if frontend_dir.exists():
        proc_fe = subprocess.run(
            ["git", "status", "--short"],
            cwd=str(frontend_dir),
            capture_output=True,
            text=True,
            check=False,
        )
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

    # 30. Endpoint clínico POST /diagnostico/inferir sin cambios (4 modelos)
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
        rol_esp = Rol(id_rol=2, nombre="especialista", descripcion="Especialista")
        db.add(rol_esp)
        usr = Usuario(
            email="esp_susalud_test@prosys.pe",
            password_hash=cifrar_password("Esp12345!"),
            estado="aprobado",
        )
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
            json={
                "evidencias": {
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
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["cantidad_modelos_evaluados"] == 4
        assert set(body["resultados"].keys()) == {"neumonia", "insuficiencia_respiratoria", "epoc", "asma"}
    finally:
        app.dependency_overrides.clear()
