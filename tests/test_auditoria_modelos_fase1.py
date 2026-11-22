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
from app.models.rol import Rol
from app.models.usuario import Usuario
from app.models.usuario_rol import UsuarioRol
from app.routers import admin_modelos as admin_modelos_router
from app.services.arquitectura_modelos_bayesianos import (
    RUTA_CATALOGO_PREDETERMINADO,
    RUTA_MODELOS_PREDETERMINADA,
    DetectorFugaInformacion,
    GeneradorVariableObjetivo,
    NormalizadorDiagnosticos,
    PipelineModeloBayesianoConfigurado,
    calcular_sha256_archivo,
    cargar_dataset_auditoria,
    clasificar_columnas_dataset,
    detectar_columna_paciente,
    dividir_por_paciente,
    ejecutar_auditoria_fase1,
)
from app.services.inferencia_bayesiana import inferir_enfermedad


def _crear_fixture_clinico_pequeno(
    pacientes_por_codigo: dict[str, int],
    visitas_extra_mismo_paciente: bool = True,
) -> pd.DataFrame:
    """Construye un DataFrame controlado pequeño para pruebas unitarias de Fase 1."""
    filas: list[dict] = []
    caso = 1
    pac_counter = 1000
    stay_counter = 5000

    for codigo_cie, n_pos in pacientes_por_codigo.items():
        for i in range(n_pos):
            pac_counter += 1
            n_visitas = 2 if (visitas_extra_mismo_paciente and i == 0) else 1
            for _ in range(n_visitas):
                stay_counter += 1
                filas.append(
                    {
                        "caso_id": caso,
                        "subject_id": pac_counter,
                        "stay_id": stay_counter,
                        "hadm_id": stay_counter + 10000,
                        "codigo_cie10": codigo_cie,
                        "diagnostico_principal": f"Diagnostico {codigo_cie}",
                        "chiefcomplaint": "Dyspnea",
                        "grupo_edad": "40-64" if i % 2 == 0 else "65+",
                        "sexo_cat": "F" if i % 2 == 0 else "M",
                        "tos_cat": "SI" if i % 3 != 0 else "NO",
                        "disnea_cat": "SI",
                        "fiebre_cat": "SI" if i % 2 == 0 else "NO",
                        "dolor_toracico_cat": "NO" if i % 3 != 0 else "SI",
                        "hipoxia_motivo_cat": "NO",
                        "tipo_tos": "PRODUCTIVE" if i % 2 == 0 else "NON-PRODUCTIVE",
                        "esfuerzo_respiratorio": "NORMAL",
                        "patron_respiratorio": "REGULAR",
                        "cantidad_esputo": "DESCONOCIDO",
                        "tabaquismo": "NEVER USED" if i % 2 == 0 else "DESCONOCIDO",
                        "temperatura_cat": "36.1-38.0",
                        "rr_cat": "12-20" if i % 2 == 0 else ">=25",
                        "spo2_cat": ">=96" if i % 2 == 0 else "92-93",
                        "fc_cat": "51-90",
                        "pas_cat": "111-219",
                        "ant_asma": "NO",
                        "ant_epoc": "NO",
                        "ant_neumonia": "NO",
                        "ant_bronquitis_bronquiolitis": "NO",
                        "ant_insuficiencia_respiratoria": "NO",
                        "resultado_egreso": "ALTA",
                    }
                )
                caso += 1

    # Controles negativos explícitos
    for j in range(15):
        pac_counter += 1
        stay_counter += 1
        filas.append(
            {
                "caso_id": caso,
                "subject_id": pac_counter,
                "stay_id": stay_counter,
                "hadm_id": stay_counter + 10000,
                "codigo_cie10": "K35.80",
                "diagnostico_principal": "Apendicitis aguda",
                "chiefcomplaint": "Abd pain",
                "grupo_edad": "18-39",
                "sexo_cat": "M" if j % 2 == 0 else "F",
                "tos_cat": "NO",
                "disnea_cat": "NO",
                "fiebre_cat": "NO",
                "dolor_toracico_cat": "NO",
                "hipoxia_motivo_cat": "NO",
                "tipo_tos": "DESCONOCIDO",
                "esfuerzo_respiratorio": "NORMAL",
                "patron_respiratorio": "REGULAR",
                "cantidad_esputo": "DESCONOCIDO",
                "tabaquismo": "NEVER USED",
                "temperatura_cat": "36.1-38.0",
                "rr_cat": "12-20",
                "spo2_cat": ">=96",
                "fc_cat": "51-90",
                "pas_cat": "111-219",
                "ant_asma": "NO",
                "ant_epoc": "NO",
                "ant_neumonia": "NO",
                "ant_bronquitis_bronquiolitis": "NO",
                "ant_insuficiencia_respiratoria": "NO",
                "resultado_egreso": "ALTA",
            }
        )
        caso += 1

    return pd.DataFrame(filas)


def test_01_carga_correcta_csv_semicolon_y_sha256(tmp_path: Path):
    ruta_csv = tmp_path / "muestra_semicolon.csv"
    df_orig = _crear_fixture_clinico_pequeno({"J20.0": 5}, visitas_extra_mismo_paciente=False)
    df_orig.to_csv(ruta_csv, index=False, sep=";", encoding="latin-1")
    sha_antes = calcular_sha256_archivo(ruta_csv)

    df_cargado, meta = cargar_dataset_auditoria(ruta_csv)
    sha_despues = calcular_sha256_archivo(ruta_csv)

    assert len(df_cargado) == len(df_orig)
    assert meta["separador"] == ";"
    assert len(meta["sha256"]) == 64
    assert sha_antes == sha_despues == meta["sha256"]


def test_02_deteccion_columna_paciente():
    df1 = pd.DataFrame({"subject_id": [1, 2], "dx_neumonia": [0, 1]})
    assert detectar_columna_paciente(df1) == "subject_id"

    df2 = pd.DataFrame({"id_paciente": [10, 20], "dx_asma": [1, 0]})
    assert detectar_columna_paciente(df2) == "id_paciente"

    df3 = pd.DataFrame({"otra": [1, 2]})
    with pytest.raises(ValueError, match="columna de paciente"):
        detectar_columna_paciente(df3)


def test_03_identificacion_diagnosticos_y_columnas():
    df = _crear_fixture_clinico_pequeno({"J20.0": 4})
    grupos = clasificar_columnas_dataset(df)

    assert "subject_id" in grupos["paciente"]
    assert "codigo_cie10" in grupos["codigos_cie10"]
    assert "diagnostico_principal" in grupos["diagnostico"]
    assert "tos_cat" in grupos["sintomas"]
    assert "spo2_cat" in grupos["signos_vitales"]
    assert "ant_bronquitis_bronquiolitis" in grupos["antecedentes"]
    assert "grupo_edad" in grupos["edad"]
    assert "sexo_cat" in grupos["sexo_registrado"]
    assert "resultado_egreso" in grupos["resultados_clinicos"]


def test_04_normalizacion_codigos_cie10_y_sinonimos():
    norm = NormalizadorDiagnosticos(RUTA_CATALOGO_PREDETERMINADO)

    assert norm.coincide_codigo_cie10("j20.0", "bronquitis_aguda") == ["J20.0"]
    assert norm.coincide_codigo_cie10("J209", "bronquitis_aguda") == ["J209"]
    assert norm.coincide_codigo_cie10("I26.92, R06.0", "embolia_pulmonar") == ["I26.92"]
    assert norm.coincide_codigo_cie10("J18.9", "bronquitis_aguda") == []

    assert norm.coincide_texto_diagnostico("Acute Bronchitis", "bronquitis_aguda")
    assert norm.coincide_texto_diagnostico("Tromboembolia pulmonar", "embolia_pulmonar")
    assert norm.coincide_texto_diagnostico("ILI", "influenza")


def test_05_creacion_objetivos_binarios_sin_mutar_original(tmp_path: Path):
    norm = NormalizadorDiagnosticos(RUTA_CATALOGO_PREDETERMINADO)
    gen = GeneradorVariableObjetivo(norm)

    df = pd.DataFrame(
        {
            "subject_id": [1, 2, 3, 4],
            "codigo_cie10": ["J20.0", "J20", None, "J18.9"],
            "diagnostico_principal": [
                "Bronquitis aguda",
                "Bronquitis aguda descartada",
                "Acute bronchitis",
                "Neumonía",
            ],
        }
    )
    cols_originales = list(df.columns)

    res = gen.generar_objetivo(
        df=df,
        enfermedad_id="bronquitis_aguda",
        reglas_exclusion=["descartada"],
    )
    assert res["fuente_etiqueta_confiable"] is True
    assert res["serie_objetivo"].tolist() == [1, 0, 1, 0]
    assert list(df.columns) == cols_originales

    salida = tmp_path / "dataset_preparado_v2.csv"
    exp = gen.exportar_dataset_con_objetivos(df, ["bronquitis_aguda"], salida)
    assert salida.exists()
    assert exp["columnas"] == len(cols_originales) + 1
    assert "dx_bronquitis_aguda" not in df.columns


def test_06_conteo_por_pacientes_unicos_vs_filas(tmp_path: Path):
    # Paciente 1: 5 visitas positivas; Paciente 2: 2 visitas positivas; Paciente 3: 3 negativas
    df = pd.DataFrame(
        {
            "subject_id": [1, 1, 1, 1, 1, 2, 2, 3, 3, 3],
            "stay_id": list(range(10, 20)),
            "dx_influenza": [1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
            "fiebre_cat": ["SI"] * 7 + ["NO"] * 3,
            "tos_cat": ["SI"] * 7 + ["NO"] * 3,
        }
    )
    ruta_csv = tmp_path / "visitas_repetidas.csv"
    df.to_csv(ruta_csv, index=False)

    res = ejecutar_auditoria_fase1(
        dataset_path=ruta_csv,
        output_dir=tmp_path / "out",
        models_dir=tmp_path / "models",
        min_positive_patients=20,
        top_n=10,
        seed=42,
        force=True,
    )
    flu = next(
        m for m in res["auditoria"]["modelos_evaluados"] if m["id_modelo"] == "influenza"
    )
    assert flu["registros_positivos"] == 7
    assert flu["pacientes_positivos_unicos"] == 2
    assert flu["pacientes_negativos_unicos"] == 1


def test_07_particion_por_paciente_sin_repetidos():
    df = _crear_fixture_clinico_pequeno({"J20.0": 22}, visitas_extra_mismo_paciente=True)
    norm = NormalizadorDiagnosticos(RUTA_CATALOGO_PREDETERMINADO)
    gen = GeneradorVariableObjetivo(norm)
    obj = gen.generar_objetivo(df, "bronquitis_aguda")

    division = dividir_por_paciente(
        df=df,
        columna_paciente="subject_id",
        serie_objetivo=obj["serie_objetivo"],
        proporcion_prueba=0.25,
        semilla_inicial=42,
    )
    assert division["pacientes_repetidos"] == 0
    pac_train = set(df.iloc[division["indices_entrenamiento"]]["subject_id"])
    pac_test = set(df.iloc[division["indices_prueba"]]["subject_id"])
    assert pac_train.intersection(pac_test) == set()

    # Caso con un único paciente positivo para múltiples filas: imposible separar en train y test
    df_un_paciente = pd.DataFrame(
        {
            "subject_id": [1, 1, 2, 3, 4],
            "dx_bronquitis_aguda": [1, 1, 0, 0, 0],
        }
    )
    with pytest.raises(ValueError):
        dividir_por_paciente(
            df=df_un_paciente,
            columna_paciente="subject_id",
            serie_objetivo=df_un_paciente["dx_bronquitis_aguda"],
        )


def test_08_deteccion_fuga_de_informacion():
    df = _crear_fixture_clinico_pequeno({"J20.0": 10})
    norm = NormalizadorDiagnosticos(RUTA_CATALOGO_PREDETERMINADO)
    gen = GeneradorVariableObjetivo(norm)
    obj = gen.generar_objetivo(df, "bronquitis_aguda")
    df["dx_epoc"] = 0
    df["predictor_fuga_exacto"] = obj["serie_objetivo"].values

    detector = DetectorFugaInformacion()
    res = detector.evaluar(
        df=df,
        enfermedad_id="bronquitis_aguda",
        columna_objetivo="dx_bronquitis_aguda",
        serie_objetivo=obj["serie_objetivo"],
    )
    excluidas = {e["variable"]: e["categoria_exclusion"] for e in res["variables_excluidas"]}
    permitidas = {p["variable"] for p in res["variables_permitidas"]}

    assert "subject_id" in excluidas
    assert "stay_id" in excluidas
    assert "codigo_cie10" in excluidas
    assert "diagnostico_principal" in excluidas
    assert "dx_epoc" in excluidas
    assert "chiefcomplaint" in excluidas
    assert "resultado_egreso" in excluidas
    assert "cantidad_esputo" in excluidas
    assert "predictor_fuga_exacto" in excluidas
    assert "esfuerzo_respiratorio" in excluidas  # constante 'NORMAL' en fixture
    assert "spo2_cat" in permitidas
    assert "codigo_cie10" not in permitidas


def test_09_ranking_reproducible_con_semilla(tmp_path: Path):
    df = _crear_fixture_clinico_pequeno({"J20.0": 21, "J10.1": 24})
    ruta_csv = tmp_path / "fixture.csv"
    df.to_csv(ruta_csv, index=False)

    res1 = ejecutar_auditoria_fase1(
        dataset_path=ruta_csv,
        output_dir=tmp_path / "r1",
        models_dir=tmp_path / "m1",
        min_positive_patients=20,
        top_n=10,
        seed=42,
        force=True,
    )
    res2 = ejecutar_auditoria_fase1(
        dataset_path=ruta_csv,
        output_dir=tmp_path / "r2",
        models_dir=tmp_path / "m2",
        min_positive_patients=20,
        top_n=10,
        seed=42,
        force=True,
    )

    orden1 = [(x["id_modelo"], x["viabilidad"]) for x in res1["ranking"]["ranking"]]
    orden2 = [(x["id_modelo"], x["viabilidad"]) for x in res2["ranking"]["ranking"]]
    assert orden1 == orden2


def test_10_seleccion_maxima_10_modelos(tmp_path: Path):
    # 12 enfermedades nuevas con >= 21 pacientes positivos únicos cada una
    mapa_codigos = {
        "J20.0": 21,
        "J10.1": 22,
        "U07.1": 21,
        "A15.0": 21,
        "J47.0": 21,
        "J90": 21,
        "J84.1": 21,
        "I26.0": 21,
        "C34.9": 21,
        "J80": 21,
        "J04.0": 23,
        "R09.2": 21,
    }
    df = _crear_fixture_clinico_pequeno(mapa_codigos, visitas_extra_mismo_paciente=False)
    ruta_csv = tmp_path / "doce_enfermedades.csv"
    df.to_csv(ruta_csv, index=False)

    models_dir = tmp_path / "models_top10"
    res = ejecutar_auditoria_fase1(
        dataset_path=ruta_csv,
        output_dir=tmp_path / "reports_top10",
        models_dir=models_dir,
        min_positive_patients=20,
        top_n=10,
        seed=42,
        force=True,
    )

    assert res["auditoria"]["resumen_capacidad"]["modelos_nuevos_viables"] == 12
    assert res["auditoria"]["resumen_capacidad"]["modelos_nuevos_seleccionados"] == 10
    assert len(res["ranking"]["ids_seleccionados_nuevos"]) == 10
    assert len(list(models_dir.iterdir())) == 10


def test_11_rechazo_enfermedades_menor_20_pacientes_positivos(tmp_path: Path):
    # J20.0 con 19 pacientes únicos (pero 38 filas por 2 visitas c/u) debe ser RECHAZADA;
    # J10.1 con 21 pacientes únicos debe ser ACEPTADA como EXPLORATORIO.
    df_19 = _crear_fixture_clinico_pequeno({"J20.0": 19}, visitas_extra_mismo_paciente=False)
    # Duplicar filas de J20.0 para esos 19 pacientes -> 38 registros positivos pero 19 pacientes!
    df_extra = df_19[df_19["codigo_cie10"] == "J20.0"].copy()
    df_extra["stay_id"] = df_extra["stay_id"] + 90000
    df_21 = _crear_fixture_clinico_pequeno({"J10.1": 21}, visitas_extra_mismo_paciente=False)
    df_21["subject_id"] = df_21["subject_id"] + 5000
    df = pd.concat([df_19, df_extra, df_21], ignore_index=True)

    ruta_csv = tmp_path / "umbral_20.csv"
    df.to_csv(ruta_csv, index=False)

    models_dir = tmp_path / "models_umbral"
    res = ejecutar_auditoria_fase1(
        dataset_path=ruta_csv,
        output_dir=tmp_path / "reports_umbral",
        models_dir=models_dir,
        min_positive_patients=20,
        top_n=10,
        seed=42,
        force=True,
    )
    por_id = {m["id_modelo"]: m for m in res["auditoria"]["modelos_evaluados"]}
    assert por_id["bronquitis_aguda"]["registros_positivos"] == 38
    assert por_id["bronquitis_aguda"]["pacientes_positivos_unicos"] == 19
    assert por_id["bronquitis_aguda"]["clasificacion_capacidad"] == "NO ENTRENABLE"
    assert por_id["bronquitis_aguda"]["estado"] == "DATOS_INSUFICIENTES"
    assert por_id["bronquitis_aguda"]["viable_nuevo_modelo"] is False

    assert por_id["influenza"]["pacientes_positivos_unicos"] == 21
    assert por_id["influenza"]["clasificacion_capacidad"] == "EXPLORATORIO"
    assert por_id["influenza"]["estado"] == "EXPLORATORIO"
    assert por_id["influenza"]["viable_nuevo_modelo"] is True
    assert not (models_dir / "bronquitis_aguda").exists()
    assert (models_dir / "influenza").exists()


def test_12_generacion_correcta_json_csv_markdown(tmp_path: Path):
    df = _crear_fixture_clinico_pequeno({"J20.0": 22})
    ruta_csv = tmp_path / "docs.csv"
    df.to_csv(ruta_csv, index=False)
    out_dir = tmp_path / "reports"

    ejecutar_auditoria_fase1(
        dataset_path=ruta_csv,
        output_dir=out_dir,
        models_dir=tmp_path / "models",
        min_positive_patients=20,
        top_n=10,
        seed=42,
        force=True,
    )

    archivos_esperados = [
        "auditoria_dataset_modelos.json",
        "auditoria_dataset_modelos.csv",
        "ranking_modelos_candidatos.json",
        "ranking_modelos_candidatos.csv",
        "resumen_fase_1.md",
        "fugas_informacion_detectadas.json",
        "calidad_variables.json",
    ]
    for nombre in archivos_esperados:
        assert (out_dir / nombre).exists()

    with open(out_dir / "auditoria_dataset_modelos.json", encoding="utf-8") as f:
        aud = json.load(f)
    assert aud["resumen_capacidad"]["ningun_modelo_nuevo_activado"] is True

    df_rank = pd.read_csv(out_dir / "ranking_modelos_candidatos.csv")
    assert len(df_rank) == 16
    md_text = (out_dir / "resumen_fase_1.md").read_text(encoding="utf-8")
    assert "| Ranking | Enfermedad | CIE-10 |" in md_text


def test_13_validacion_configuraciones_y_no_pkl_vacio(tmp_path: Path):
    df = _crear_fixture_clinico_pequeno({"J20.0": 25}, visitas_extra_mismo_paciente=False)
    ruta_csv = tmp_path / "cfg_check.csv"
    df.to_csv(ruta_csv, index=False)
    models_dir = tmp_path / "models"

    ejecutar_auditoria_fase1(
        dataset_path=ruta_csv,
        output_dir=tmp_path / "reports",
        models_dir=models_dir,
        min_positive_patients=20,
        top_n=10,
        seed=42,
        force=True,
    )

    ruta_cfg = models_dir / "bronquitis_aguda" / "configuracion.json"
    ruta_aud = models_dir / "bronquitis_aguda" / "auditoria_datos.json"
    ruta_md = models_dir / "bronquitis_aguda" / "README.md"
    assert ruta_cfg.exists() and ruta_aud.exists() and ruta_md.exists()
    assert not list(models_dir.rglob("*.pkl"))

    with open(ruta_cfg, encoding="utf-8") as f:
        cfg = json.load(f)
    for clave in (
        "id_modelo",
        "nombre_enfermedad",
        "nombre_normalizado",
        "codigos_cie10_encontrados",
        "sinonimos_utilizados",
        "columna_objetivo",
        "variables_candidatas",
        "variables_excluidas",
        "estado",
        "version",
        "semilla",
        "cantidad_registros",
        "pacientes_positivos_unicos",
        "pacientes_negativos_unicos",
        "nivel_viabilidad",
        "fecha_generacion",
        "ruta_dataset",
        "hash_dataset_sha256",
    ):
        assert clave in cfg
    assert cfg["estado"] in {"EXPLORATORIO", "LISTO_PARA_ENTRENAR"}
    assert cfg["estado"] != "ACTIVO"

    # Verificar que la arquitectura genérica también entrena y serializa en estado CANDIDATO
    norm = NormalizadorDiagnosticos(RUTA_CATALOGO_PREDETERMINADO)
    gen = GeneradorVariableObjetivo(norm)
    obj = gen.generar_objetivo(df, "bronquitis_aguda")
    pipeline = PipelineModeloBayesianoConfigurado(cfg, equivalent_sample_size=2, semilla=42)
    prep = pipeline.preparar_y_dividir(df, obj["serie_objetivo"])
    modelo = pipeline.construir_y_entrenar(prep["train"])
    eval_res = pipeline.evaluar_y_calibrar(modelo, prep["test"])
    assert "ece_calibracion" in eval_res
    serial = pipeline.serializar_candidato(modelo, eval_res, tmp_path / "fase2_sim")
    with open(tmp_path / "fase2_sim" / "metricas.json", encoding="utf-8") as f:
        assert json.load(f)["estado"] == "CANDIDATO"
    assert serial["ruta_pkl"].endswith(".pkl")


def test_14_endpoints_administrativos_auditoria_fase1(tmp_path: Path, monkeypatch):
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
        admin_u = Usuario(email="adm_f1@prosys.pe", password_hash=cifrar_password("Adm123"), estado="aprobado")
        esp_u = Usuario(email="esp_f1@prosys.pe", password_hash=cifrar_password("Esp123"), estado="aprobado")
        db.add_all([admin_u, esp_u])
        db.flush()
        db.add_all(
            [
                UsuarioRol(id_usuario=admin_u.id_usuario, id_rol=1),
                UsuarioRol(id_usuario=esp_u.id_usuario, id_rol=2),
            ]
        )
        db.commit()
        db.refresh(admin_u)
        db.refresh(esp_u)
    finally:
        db.close()

    headers_admin = {"Authorization": f"Bearer {crear_token(admin_u.id_usuario)}"}
    headers_esp = {"Authorization": f"Bearer {crear_token(esp_u.id_usuario)}"}

    try:
        assert client.get("/api/admin/modelos/auditoria").status_code == 401
        assert client.get("/api/admin/modelos/auditoria", headers=headers_esp).status_code == 403
        assert client.get("/api/admin/modelos/candidatos", headers=headers_esp).status_code == 403

        # Sin informes aún -> 503 controlado
        dir_vacio = tmp_path / "sin_reportes"
        dir_vacio.mkdir()
        monkeypatch.setattr(admin_modelos_router, "RUTA_REPORTES_FASE1", dir_vacio)
        assert client.get("/api/admin/modelos/auditoria", headers=headers_admin).status_code == 503

        # Con informes generados en fixture -> 200
        df = _crear_fixture_clinico_pequeno({"J20.0": 21})
        ruta_csv = tmp_path / "ep_fixture.csv"
        df.to_csv(ruta_csv, index=False)
        out_dir = tmp_path / "con_reportes"
        ejecutar_auditoria_fase1(
            dataset_path=ruta_csv,
            output_dir=out_dir,
            models_dir=tmp_path / "ep_models",
            min_positive_patients=20,
            top_n=10,
            seed=42,
            force=True,
        )
        monkeypatch.setattr(admin_modelos_router, "RUTA_REPORTES_FASE1", out_dir)

        resp_aud = client.get("/api/admin/modelos/auditoria", headers=headers_admin)
        assert resp_aud.status_code == 200
        assert resp_aud.json()["fase"] == "Fase 1"

        resp_cand = client.get("/api/admin/modelos/candidatos", headers=headers_admin)
        assert resp_cand.status_code == 200
        assert len(resp_cand.json()["ranking"]) == 16

        resp_det = client.get(
            "/api/admin/modelos/candidatos/bronquitis_aguda", headers=headers_admin
        )
        assert resp_det.status_code == 200
        assert resp_det.json()["estado"] == "EXPLORATORIO"

        resp_404 = client.get(
            "/api/admin/modelos/candidatos/no_existe", headers=headers_admin
        )
        assert resp_404.status_code == 404
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_15_preservacion_cuatro_modelos_existentes():
    existentes = ("neumonia", "insuficiencia_respiratoria", "epoc", "asma")
    evidencia = {"grupo_edad": "65+", "spo2_cat": "92-93", "disnea_cat": "SI", "fiebre_cat": "SI"}

    for clave in existentes:
        carpeta = RUTA_MODELOS_PREDETERMINADA / clave
        assert (carpeta / f"modelo_{clave}_v1.pkl").exists()
        with open(carpeta / "configuracion.json", encoding="utf-8") as f:
            cfg = json.load(f)
        assert cfg["estado"] == "CANDIDATO"
        res = inferir_enfermedad(clave, evidencia)
        assert 0.0 <= res["probabilidades"]["presencia"] <= 1.0
