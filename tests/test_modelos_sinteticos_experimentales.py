import json
import os
import re
import unittest
from pathlib import Path

import numpy as np
from pgmpy.inference import VariableElimination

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
    calcular_sha256_archivo,
)
from app.services.entrenamiento_sintetico_respiratorio import (
    ESTRUCTURAS_SINTETICAS_EVALUADAS,
    particionar_cohorte_sintetica,
    predecir_probabilidades_bn_vectorizado,
)
from app.services.generador_datos_sinteticos_respiratorios import (
    DICCIONARIO_VARIABLES_SINTETICAS,
    ESPECIFICACIONES_MODELOS_SINTETICOS,
    GENERADORES_SINTETICOS,
    METADATOS_SINTETICOS_OBLIGATORIOS,
    MODELOS_SINTETICOS_DOCE,
    RUTA_DATASETS_SINTETICOS_DEFECTO,
    RUTA_DICCIONARIO_SINTETICO_V1,
    RUTA_MODELOS_SINTETICOS_DEFECTO,
    generar_cohorte_modelo_sintetico,
)
from app.services.inferencia_sintetica import _cargar_paquete_sintetico
from app.services.integracion_datos_clinicos import COLUMNAS_PII_PROHIBIDAS

SHA256_CLINICOS_ORIGINALES = {
    "asma": "111fa343f25997c63e1a39c8b791cf3cd01839fc4abaee01958dded1c715feb1",
    "epoc": "f4d74ace679514a12253b4c523d1ac7a21ce68a7761c409076c6c855d181bfaa",
    "insuficiencia_respiratoria": "b19033dda3262f6553e98a8fe90ffc4a8235f89ce1d962d9d6a5548517d57c17",
    "neumonia": "12dc0d10b5e695602f569f54780f097d724a39d19ac6f5fc8061497c8adbafd0",
}

ARTEFACTOS_POR_MODELO = (
    "configuracion.json",
    "variables.json",
    "metricas_sinteticas.json",
    "ficha_modelo.json",
    "manifest_entrenamiento.json",
    "comparacion_estructuras.json",
    "comparacion_umbrales.json",
    "sha256.txt",
)

VARIABLES_ESPERADAS_PROMPT = {
    "bronquitis_aguda": (
        "grupo_edad", "tos_cat", "tipo_tos_cat", "duracion_sintomas_cat",
        "esputo_cat", "fiebre_cat", "temperatura_cat", "rr_cat", "spo2_cat",
        "sibilancias_cat", "dolor_toracico_cat", "tabaquismo_cat",
    ),
    "laringitis_aguda": (
        "grupo_edad", "disfonia_cat", "odinofagia_cat", "tos_seca_cat",
        "estridor_cat", "fiebre_cat", "temperatura_cat", "duracion_sintomas_cat",
        "infeccion_respiratoria_previa_cat",
    ),
    "covid_19": (
        "grupo_edad", "fiebre_cat", "tos_cat", "disnea_cat", "fatiga_cat",
        "mialgias_cat", "perdida_olfato_gusto_cat", "spo2_cat", "rr_cat",
        "contacto_covid_cat", "prueba_covid_cat", "vacunacion_covid_cat",
    ),
    "cancer_pulmon": (
        "grupo_edad", "sexo_cat", "tabaquismo_cat", "paquetes_anio_cat",
        "tos_persistente_cat", "hemoptisis_cat", "perdida_peso_cat",
        "dolor_toracico_cat", "disnea_cat", "imagen_pulmon_cat",
        "antecedente_cancer_cat", "exposicion_ocupacional_cat",
    ),
    "fibrosis_pulmonar": (
        "grupo_edad", "disnea_cronica_cat", "tos_seca_cat", "crepitantes_cat",
        "hipocratismo_digital_cat", "spo2_cat", "exposicion_ocupacional_cat",
        "patron_espirometrico_cat", "capacidad_vital_cat", "tcar_cat",
        "antecedente_autoinmune_cat",
    ),
    "influenza": (
        "grupo_edad", "inicio_subito_cat", "fiebre_cat", "tos_cat",
        "odinofagia_cat", "mialgias_cat", "cefalea_cat", "fatiga_cat",
        "temperatura_cat", "contacto_influenza_cat", "prueba_influenza_cat",
        "vacunacion_influenza_cat",
    ),
    "bronquiectasias": (
        "grupo_edad", "tos_cronica_cat", "esputo_purulento_cat", "hemoptisis_cat",
        "infecciones_recurrentes_cat", "disnea_cat", "crepitantes_cat",
        "spo2_cat", "tac_bronquiectasias_cat", "antecedente_tuberculosis_cat",
    ),
    "tuberculosis_pulmonar": (
        "grupo_edad", "tos_mayor_2_semanas_cat", "hemoptisis_cat", "fiebre_cat",
        "sudoracion_nocturna_cat", "perdida_peso_cat", "contacto_tuberculosis_cat",
        "inmunosupresion_cat", "baciloscopia_cat", "genexpert_cat",
        "radiografia_tuberculosis_cat",
    ),
    "derrame_pleural": (
        "grupo_edad", "disnea_cat", "dolor_pleuritico_cat", "tos_cat",
        "matidez_cat", "disminucion_murmullo_cat", "spo2_cat",
        "radiografia_derrame_cat", "ecografia_pleural_cat",
        "liquido_pleural_cat", "antecedente_cardiaco_cat",
    ),
    "embolia_pulmonar": (
        "grupo_edad", "disnea_subita_cat", "dolor_pleuritico_cat", "fc_cat",
        "spo2_cat", "hemoptisis_cat", "signos_tvp_cat", "inmovilizacion_cat",
        "cirugia_reciente_cat", "cancer_activo_cat",
        "antecedente_tromboembolico_cat", "wells_cat", "dimero_d_cat",
        "angiotomografia_cat",
    ),
    "sdra": (
        "grupo_edad", "inicio_menor_7_dias_cat", "sepsis_neumonia_aspiracion_cat",
        "rr_cat", "spo2_cat", "pao2_cat", "fio2_cat", "relacion_pao2_fio2_cat",
        "peep_cat", "opacidades_bilaterales_cat", "edema_no_cardiogenico_cat",
        "ventilacion_cat",
    ),
    "paro_respiratorio": (
        "grupo_edad", "apnea_cat", "rr_cat", "spo2_cat", "fc_cat",
        "nivel_conciencia_cat", "cianosis_cat", "pulso_cat",
        "ventilacion_asistida_cat", "causa_precipitante_cat",
    ),
}


class ModelosSinteticosExperimentalesTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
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

    @classmethod
    def tearDownClass(cls):
        cls.engine.dispose()

    def setUp(self):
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
            rol_admin = Rol(id_rol=1, nombre="administrador", descripcion="Administrador")
            rol_esp = Rol(id_rol=2, nombre="especialista", descripcion="Especialista")
            db.add_all([rol_admin, rol_esp])

            u_admin = Usuario(
                email="admin_syn@prosys.pe",
                password_hash=cifrar_password("AdmSyn123!"),
                estado="aprobado",
            )
            u_esp = Usuario(
                email="esp_syn@prosys.pe",
                password_hash=cifrar_password("EspSyn123!"),
                estado="aprobado",
            )
            db.add_all([u_admin, u_esp])
            db.flush()
            db.add_all(
                [
                    UsuarioRol(id_usuario=u_admin.id_usuario, id_rol=1),
                    UsuarioRol(id_usuario=u_esp.id_usuario, id_rol=2),
                ]
            )
            db.commit()

            self.headers_admin = {"Authorization": f"Bearer {crear_token(u_admin.id_usuario)}"}
            self.headers_esp = {"Authorization": f"Bearer {crear_token(u_esp.id_usuario)}"}

    def tearDown(self):
        app.dependency_overrides.clear()

    def test_01_a_06_generadores_objetivos_predictores_es_sintetico_sin_pii_y_sin_fuga(self):
        # 1. Existen exactamente 12 generadores
        self.assertEqual(len(GENERADORES_SINTETICOS), 12)
        self.assertEqual(tuple(GENERADORES_SINTETICOS.keys()), MODELOS_SINTETICOS_DOCE)

        # 2 y 3. Existen exactamente 12 objetivos y todos tienen >3 predictores exactos
        self.assertEqual(len(ESPECIFICACIONES_MODELOS_SINTETICOS), 12)
        objetivos = set()
        for modelo_id in MODELOS_SINTETICOS_DOCE:
            spec = ESPECIFICACIONES_MODELOS_SINTETICOS[modelo_id]
            objetivo = spec["objetivo"]
            preds = spec["predictores"]
            objetivos.add(objetivo)
            self.assertEqual(objetivo, f"dx_{modelo_id}")
            self.assertGreater(len(preds), 3)
            self.assertEqual(tuple(preds), VARIABLES_ESPERADAS_PROMPT[modelo_id])
            for var in (objetivo, *preds):
                self.assertIn(var, DICCIONARIO_VARIABLES_SINTETICAS)
        self.assertEqual(len(objetivos), 12)

        # Diccionario JSON versionado existe y cubre los 12 modelos
        self.assertTrue(RUTA_DICCIONARIO_SINTETICO_V1.is_file())
        dicc = json.loads(RUTA_DICCIONARIO_SINTETICO_V1.read_text(encoding="utf-8"))
        self.assertEqual(len(dicc["modelos_soportados"]), 12)

        # 4, 5 y 6. es_sintetico == True, cero datos personales, cero fuga entre particiones
        patron_correo = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
        for modelo_id in MODELOS_SINTETICOS_DOCE:
            df = generar_cohorte_modelo_sintetico(modelo_id, n_registros=300, semilla=42)
            self.assertEqual(len(df), 300)
            self.assertTrue(bool(df["es_sintetico"].all()))
            self.assertTrue((df["modelo_objetivo"] == modelo_id).all())
            self.assertEqual(len(df["id_sujeto_sintetico"].unique()), 300)
            self.assertEqual(set(c.lower() for c in df.columns) & COLUMNAS_PII_PROHIBIDAS, set())
            self.assertFalse(df["id_sujeto_sintetico"].str.contains(patron_correo).any())

            objetivo = ESPECIFICACIONES_MODELOS_SINTETICOS[modelo_id]["objetivo"]
            tr, va, te, info = particionar_cohorte_sintetica(
                df, columna_id="id_sujeto_sintetico", columna_objetivo=objetivo, semilla=42
            )
            ids_tr = set(tr["id_sujeto_sintetico"])
            ids_va = set(va["id_sujeto_sintetico"])
            ids_te = set(te["id_sujeto_sintetico"])
            self.assertEqual(len(ids_tr & ids_va), 0)
            self.assertEqual(len(ids_tr & ids_te), 0)
            self.assertEqual(len(ids_va & ids_te), 0)
            self.assertEqual(info["n_train"], 210)
            self.assertEqual(info["n_val"], 45)
            self.assertEqual(info["n_test"], 45)

    def test_07_a_10_artefactos_check_model_cpds_metricas_sinteticas_e_integridad_clinica(self):
        for modelo_id in MODELOS_SINTETICOS_DOCE:
            carpeta = RUTA_MODELOS_SINTETICOS_DEFECTO / modelo_id
            ruta_pkl = carpeta / f"modelo_{modelo_id}_sintetico_v1.pkl"
            self.assertTrue(ruta_pkl.is_file(), f"Falta PKL de {modelo_id}")
            for arch in ARTEFACTOS_POR_MODELO:
                self.assertTrue((carpeta / arch).is_file(), f"Falta {arch} en {modelo_id}")

            # Dataset sintético de 20,000 generado en ruta ignorada por Git (solo si existe localmente)
            if RUTA_DATASETS_SINTETICOS_DEFECTO.exists():
                self.assertTrue(
                    (RUTA_DATASETS_SINTETICOS_DEFECTO / f"cohorte_sintetica_{modelo_id}_v1.csv.gz").is_file()
                )

            pq = _cargar_paquete_sintetico(modelo_id)
            bn = pq["modelo"]
            cfg = pq["configuracion.json"]
            met = pq["metricas_sinteticas.json"]
            comp = pq["comparacion_estructuras.json"]
            man = pq["manifest_entrenamiento.json"]

            # 7. check_model() == True y SHA-256 consistente
            self.assertTrue(bool(bn.check_model()))
            self.assertTrue(pq["pkl_info"]["sha256_coincide_txt"])
            self.assertEqual(cfg["sha256_pkl"], pq["pkl_info"]["sha256"])

            # Metadatos y banderas obligatorias
            for clave, valor in METADATOS_SINTETICOS_OBLIGATORIOS.items():
                self.assertEqual(cfg[clave], valor)

            # 3 estructuras evaluadas sin tocar test
            estructuras_eval = [c["estructura"] for c in comp["candidatas"]]
            self.assertEqual(set(estructuras_eval), set(ESTRUCTURAS_SINTETICAS_EVALUADAS))
            self.assertEqual(man["particion"]["n_train"], 14000)
            self.assertEqual(man["particion"]["n_val"], 3000)
            self.assertEqual(man["particion"]["n_test"], 3000)
            self.assertFalse(man["particion"]["fuga_particiones_detectada"])
            self.assertTrue(man["es_sintetico_100_pct"])
            self.assertFalse(man["mezclado_con_susalud_o_mimic"])

            # 8. Sin CPD degeneradas (sin 0/1 ni NaN) y consistencia exacta con VariableElimination
            for cpd in bn.get_cpds():
                vals = np.asarray(cpd.values, dtype=np.float64)
                self.assertFalse(bool(np.isnan(vals).any()))
                self.assertGreater(float(np.min(vals)), 0.0)
                self.assertLess(float(np.max(vals)), 1.0)

            muestra = generar_cohorte_modelo_sintetico(modelo_id, n_registros=10, semilla=99)
            target = cfg["objetivo"]
            p_vec = predecir_probabilidades_bn_vectorizado(bn, muestra, target)
            ve = VariableElimination(bn)
            for idx, fila in muestra.iterrows():
                ev = {p: str(fila[p]) for p in cfg["predictores"]}
                q = ve.query([target], evidence=ev, show_progress=False)
                t_states = [str(s) for s in bn.states[target]]
                p_ve = float(q.values[t_states.index("1")])
                self.assertLess(abs(float(p_vec[idx]) - p_ve), 1e-8)

            # 9. Métricas marcadas explícitamente como sintéticas y no deterministas
            self.assertTrue(met["metricas_sinteticas"])
            self.assertTrue(met["no_representan_rendimiento_clinico"])
            self.assertTrue(met["test"]["metricas_sinteticas"])
            self.assertTrue(met["test"]["no_representan_rendimiento_clinico"])
            self.assertLess(met["test"]["roc_auc"], 0.985)
            self.assertGreater(met["test"]["roc_auc"], 0.70)

        # 10. Cuatro modelos clínicos originales conservan exactamente su SHA-256
        for enf, sha_esp in SHA256_CLINICOS_ORIGINALES.items():
            ruta_clin = RUTA_MODELOS_PREDETERMINADA / enf / f"modelo_{enf}_v1.pkl"
            self.assertEqual(calcular_sha256_archivo(ruta_clin), sha_esp)

    def test_11_a_15_endpoints_admin_simulacion_y_exclusion_clinica(self):
        # 11 y 14. POST /diagnostico/inferir conserva SOLO los 4 modelos clínicos originales
        r_clin = self.client.post(
            "/diagnostico/inferir",
            headers=self.headers_esp,
            json={"evidencias": {"grupo_edad": "65+", "disnea_cat": "SI", "spo2_cat": "<=91"}},
        )
        self.assertEqual(r_clin.status_code, 200)
        b_clin = r_clin.json()
        self.assertEqual(b_clin["cantidad_modelos_evaluados"], 4)
        self.assertEqual(
            set(b_clin["resultados"].keys()),
            {"neumonia", "insuficiencia_respiratoria", "epoc", "asma"},
        )
        self.assertEqual(
            {item["enfermedad"] for item in b_clin["ranking_probabilistico"]},
            {"neumonia", "insuficiencia_respiratoria", "epoc", "asma"},
        )

        # Módulo epidemiológico heredado retirado (HTTP 410 HISTORICO_NO_OPERATIVO)
        r_epi = self.client.get("/epidemiologia/modelos", headers=self.headers_esp)
        self.assertEqual(r_epi.status_code, 410)
        self.assertIn("HISTORICO_NO_OPERATIVO", r_epi.json()["detail"])

        # 12. Los 12 aparecen exclusivamente en el catálogo administrativo
        self.assertEqual(
            self.client.get("/admin/modelos-probabilisticos/catalogo").status_code, 401
        )
        self.assertEqual(
            self.client.get(
                "/admin/modelos-probabilisticos/catalogo?tipo=sintetico_experimental",
                headers=self.headers_esp,
            ).status_code,
            403,
        )

        r_cat_syn = self.client.get(
            "/admin/modelos-probabilisticos/catalogo?tipo=sintetico_experimental",
            headers=self.headers_admin,
        )
        self.assertEqual(r_cat_syn.status_code, 200)
        lista_syn = r_cat_syn.json()
        self.assertEqual(len(lista_syn), 12)
        self.assertEqual({m["clave"] for m in lista_syn}, set(MODELOS_SINTETICOS_DOCE))

        for item in lista_syn:
            self.assertEqual(item["tipo_categoria"], "sintetico_experimental")
            self.assertEqual(item["etiqueta_categoria"], "EXPERIMENTAL EN MEJORA")
            self.assertEqual(item["estado"], "EXPERIMENTAL_EN_MEJORA")
            self.assertEqual(item["origen_datos"], "SINTETICO")
            self.assertFalse(item["uso_clinico"])
            self.assertTrue(item["solo_administrador"])
            self.assertTrue(item["permite_simulacion"])
            self.assertTrue(item["permite_cpd"])
            self.assertFalse(item["ranking_clinico"])
            self.assertFalse(item["validacion_clinica"])
            self.assertTrue(item["metricas_sinteticas"])

        # Detalle, CPD y simulación para TODOS los 12 modelos sintéticos
        for modelo_id in MODELOS_SINTETICOS_DOCE:
            r_det = self.client.get(
                f"/admin/modelos-probabilisticos/catalogo/sintetico_experimental/{modelo_id}",
                headers=self.headers_admin,
            )
            self.assertEqual(r_det.status_code, 200, f"Fallo detalle {modelo_id}: {r_det.text}")
            det = r_det.json()
            self.assertEqual(det["estado"], "EXPERIMENTAL_EN_MEJORA")
            self.assertEqual(det["origen_datos"], "SINTETICO")
            self.assertFalse(det["uso_clinico"])
            self.assertTrue(det["permite_cpd"])
            self.assertTrue(det["permite_simulacion"])
            self.assertTrue(det["metricas_sinteticas_detalle"]["metricas_sinteticas"])
            self.assertTrue(
                det["metricas_sinteticas_detalle"]["no_representan_rendimiento_clinico"]
            )
            txt_det = json.dumps(det, ensure_ascii=False)
            self.assertNotIn("C:\\", txt_det)
            self.assertNotIn("C:/", txt_det)

            pred_muestra = ESPECIFICACIONES_MODELOS_SINTETICOS[modelo_id]["predictores"][1]
            r_cpd = self.client.get(
                f"/admin/modelos-probabilisticos/catalogo/sintetico_experimental/{modelo_id}/cpds/{pred_muestra}",
                headers=self.headers_admin,
            )
            self.assertEqual(r_cpd.status_code, 200)
            cpd_json = r_cpd.json()
            self.assertEqual(cpd_json["variable"], pred_muestra)
            self.assertGreater(len(cpd_json["columnas_tabla"]), 0)

            # 13. Simulación administrativa permitida (especialista prohibido 403)
            self.assertEqual(
                self.client.post(
                    f"/admin/modelos-probabilisticos/catalogo/sintetico_experimental/{modelo_id}/simular",
                    headers=self.headers_esp,
                    json={"evidencias": {"grupo_edad": "60-74"}},
                ).status_code,
                403,
            )
            r_sim = self.client.post(
                f"/admin/modelos-probabilisticos/catalogo/sintetico_experimental/{modelo_id}/simular",
                headers=self.headers_admin,
                json={"evidencias": {"grupo_edad": "60-74", "campo_invalido": "X"}},
            )
            self.assertEqual(r_sim.status_code, 200)
            sim = r_sim.json()
            self.assertEqual(sim["tipo_categoria"], "sintetico_experimental")
            self.assertGreater(sim["probabilidad_presencia"], 0.0)
            self.assertLess(sim["probabilidad_presencia"], 1.0)
            self.assertEqual(sim["evidencias_utilizadas"], {"grupo_edad": "60-74"})
            self.assertIn("campo_invalido", sim["evidencias_descartadas"])

        # 15. Ninguna simulación sintética crea consultas ni detalles en BD
        with self.TestingSessionLocal() as db:
            self.assertEqual(db.query(Consulta).count(), 0)
            self.assertEqual(db.query(DetalleConsulta).count(), 0)
