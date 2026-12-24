"""Genera SQL reproducible para 84 consultas ficticias; no conecta a la BD.

Las etiquetas son conclusiones simuladas para probar el flujo y las frecuencias
de clustering. No representan validación clínica ni predicciones confirmadas.
"""

import json
import random
from datetime import date
from pathlib import Path

from app.services.inferencia_bayesiana import inferir_todas_las_enfermedades


# IDs configurables correspondientes a una cuenta "Especialista Demo" en la BD destino
ID_ESPECIALISTA = 1
ID_USUARIO = 1
SALIDA = Path(__file__).with_name("lote_84_prosys.sql")

NOMBRES_F = (
    "María", "Ana", "Lucía", "Valeria", "Camila", "Daniela", "Rosa", "Elena",
    "Paola", "Carolina", "Andrea", "Gabriela", "Sofía", "Alejandra", "Patricia",
    "Isabel", "Natalia", "Claudia", "Fernanda", "Mariana", "Carmen", "Julia",
)
NOMBRES_M = (
    "Luis", "Carlos", "José", "Miguel", "Jorge", "Diego", "Andrés", "Marco",
    "Fernando", "Ricardo", "Daniel", "Eduardo", "Juan", "Pedro", "Víctor",
    "Raúl", "Óscar", "Alonso", "Sebastián", "Manuel", "Adrián", "Héctor",
)
APELLIDOS = (
    "Quispe", "Flores", "García", "Torres", "Rojas", "Ramírez", "Vargas",
    "Paredes", "Castillo", "Mendoza", "Sánchez", "Salazar", "Morales",
    "Chávez", "Huamán", "Cárdenas", "Espinoza", "Reyes", "Medina", "López",
    "Aguilar", "Navarro", "Cruz", "Silva", "Campos", "Díaz", "Romero",
    "Vásquez", "Herrera", "Gutiérrez",
)


def construir_identidades() -> list[dict]:
    """Identidades ficticias y estables; los DNI no pertenecen a una fuente real."""
    rng = random.Random(20261123)
    dni = rng.sample(range(81000000, 89999999), 84)
    usados: set[tuple[str, str]] = set()
    identidades = []
    for indice_perfil, (_, edad_base, *_resto) in enumerate(PERFILES):
        for variante in range(6):
            numero = indice_perfil * 6 + variante + 1
            sexo = "M" if variante % 2 else "F"
            while True:
                nombres = rng.choice(NOMBRES_M if sexo == "M" else NOMBRES_F)
                apellidos = f"{rng.choice(APELLIDOS)} {rng.choice(APELLIDOS)}"
                if (nombres, apellidos) not in usados:
                    usados.add((nombres, apellidos))
                    break
            edad = edad_base + (variante % 3) - 1
            nacimiento = date(2026 - edad, rng.randint(1, 10), rng.randint(1, 28))
            identidades.append({
                "numero": numero, "nombres": nombres, "apellidos": apellidos,
                "dni": str(dni[numero - 1]), "sexo": sexo,
                "fecha_nacim": nacimiento.isoformat(),
            })
    return identidades

SINTOMAS = (
    "Tos seca", "Tos con flema (productiva)",
    "Disnea (dificultad para respirar)", "Sibilancias (silbido al respirar)",
    "Dolor torácico al respirar/toser", "Congestión / goteo nasal",
    "Dolor de garganta", "Ronquera / afonía", "Estornudos frecuentes",
    "Respiración rápida (taquipnea)", "Fiebre", "Escalofríos",
    "Fatiga / malestar general", "Dolor muscular (mialgia)",
    "Dolor de cabeza", "Pérdida de apetito",
)
ANTECEDENTES = (
    "Antecedente de neumonía", "Antecedente de insuficiencia respiratoria",
    "Antecedente de EPOC", "Antecedente de asma",
)

# Perfiles numéricos ilustrativos para comprobar el software. Cada etiqueta
# recibe seis casos con variación controlada; no son reglas diagnósticas.
PERFILES = (
    ("neumonia", 58, 92, 25, 38.2, (1, 2, 10, 11, 12), (0,)),
    ("insuficiencia_respiratoria", 68, 87, 31, 37.4, (2, 4, 9, 12), (1,)),
    ("epoc", 66, 91, 26, 37.1, (1, 2, 3, 9, 12), (2,)),
    ("asma", 30, 96, 22, 36.9, (0, 2, 3), (3,)),
    ("bronquitis_aguda", 42, 96, 21, 37.8, (0, 1, 10, 12), ()),
    ("influenza", 35, 95, 23, 38.4, (0, 10, 11, 12, 13), ()),
    ("covid_19", 49, 94, 24, 38.0, (0, 2, 10, 12, 14), ()),
    ("tuberculosis_pulmonar", 53, 93, 23, 37.6, (1, 2, 12, 15), (0,)),
    ("bronquiectasias", 57, 93, 24, 37.2, (1, 2, 12), (0,)),
    ("derrame_pleural", 61, 92, 25, 37.3, (2, 4, 12), (0,)),
    ("fibrosis_pulmonar", 64, 90, 27, 36.9, (2, 9, 12), (1,)),
    ("embolia_pulmonar", 46, 89, 30, 37.0, (2, 4, 9), ()),
    ("cancer_pulmon", 70, 91, 25, 37.1, (0, 2, 12, 15), ()),
    ("sdra", 55, 85, 34, 38.3, (2, 9, 10, 12), (1,)),
)


def evidencias_caso(edad: int, sexo: str, spo2: int, fr: int, fc: int,
                    temperatura: float, presentes: set[int], evaluados: set[int],
                    antecedentes: set[int]) -> dict:
    evidencias = {
        "grupo_edad": "65+" if edad >= 65 else "40-64" if edad >= 40 else "18-39",
        "sexo_cat": sexo,
        "hipoxia_motivo_cat": "SI" if spo2 <= 91 else "NO",
        "temperatura_cat": "36.1-38.0" if temperatura <= 38 else "DESCONOCIDO",
        "rr_cat": ">=25" if fr >= 25 else "21-24" if fr >= 21 else "12-20",
        "spo2_cat": "<=91" if spo2 <= 91 else "92-93" if spo2 <= 93 else "94-95" if spo2 <= 95 else ">=96",
        "fc_cat": "51-90" if fc <= 90 else "91-110" if fc <= 110 else "111-130" if fc <= 130 else ">=131",
        "ant_neumonia": "SI" if 0 in antecedentes else "NO",
        "ant_insuficiencia_respiratoria": "SI" if 1 in antecedentes else "NO",
        "ant_epoc": "SI" if 2 in antecedentes else "NO",
        "ant_asma": "SI" if 3 in antecedentes else "NO",
    }
    if temperatura > 38:
        evidencias["temperatura_original_c"] = temperatura
    for indice, variable in ((2, "disnea_cat"), (4, "dolor_toracico_cat"), (10, "fiebre_cat")):
        if indice in evaluados:
            evidencias[variable] = "SI" if indice in presentes else "NO"
    return evidencias


def construir_casos() -> list[dict]:
    casos = []
    identidades = construir_identidades()
    for indice_perfil, (etiqueta, edad_base, spo2_base, fr_base, temp_base,
                        sintomas_positivos, antecedentes_positivos) in enumerate(PERFILES):
        for variante in range(6):
            numero = indice_perfil * 6 + variante + 1
            edad = edad_base + (variante % 3) - 1
            sexo = "M" if variante % 2 else "F"
            spo2 = max(80, min(99, spo2_base + (variante % 3) - 1))
            fr = fr_base + (variante % 3) - 1
            temp = round(temp_base + ((variante % 3) - 1) * 0.1, 1)
            presentes = set(sintomas_positivos)
            antecedentes = set(antecedentes_positivos)
            evaluados = presentes | {(indice_perfil + 5) % len(SINTOMAS),
                                     (indice_perfil + 8) % len(SINTOMAS)}
            sintomas = [
                {"nombre": SINTOMAS[i], "presente": i in presentes}
                for i in sorted(evaluados)
            ]
            fc = 75 + fr
            evidencias = evidencias_caso(edad, sexo, spo2, fr, fc, temp, presentes, evaluados, antecedentes)
            resultado = inferir_todas_las_enfermedades(evidencias)
            signos = {
                "presion_sistolica": 118 + (variante % 5) * 3,
                "presion_diastolica": 75 + (variante % 4) * 2,
                "glucosa": 85 + (variante % 6) * 4,
                "temperatura": temp,
                "saturacion_o2": spo2,
                "frecuencia_cardiaca": fc,
                "frecuencia_respiratoria": fr,
            }
            casos.append({
                "numero": numero,
                **{k: identidades[numero - 1][k] for k in
                   ("nombres", "apellidos", "dni", "sexo", "fecha_nacim")},
                "etiqueta": etiqueta,
                "signos": signos,
                "sintomas": sintomas,
                "antecedentes": [
                    {"nombre": nombre, "estado": "SI" if i in antecedentes else "NO"}
                    for i, nombre in enumerate(ANTECEDENTES)
                ],
                "antecedentes_datos": {
                    "respiratorios": {
                        "neumonia": "SI" if 0 in antecedentes else "NO",
                        "insuficiencia_respiratoria": "SI" if 1 in antecedentes else "NO",
                        "epoc": "SI" if 2 in antecedentes else "NO",
                        "asma": "SI" if 3 in antecedentes else "NO",
                    },
                    "alergias": [], "cronicas": [], "medicacion": [],
                },
                "evidencias": evidencias,
                "resultado": resultado,
            })
    return casos


def generar_sql(casos: list[dict]) -> str:
    datos = json.dumps(casos, ensure_ascii=False, separators=(",", ":")).replace("'", "''")
    return f"""-- Casos ficticios para pruebas de software; sin validez clínica.
-- Verificar que las tablas clínicas estén vacías antes de ejecutar.
BEGIN;
DO $$
DECLARE
    v_casos jsonb := '{datos}'::jsonb;
    v_caso jsonb;
    v_sintoma jsonb;
    v_antecedente jsonb;
    v_id_paciente integer;
    v_id_consulta integer;
    v_id_concepto integer;
BEGIN
    IF NOT EXISTS (SELECT 1 FROM public.especialista WHERE id_especialista = {ID_ESPECIALISTA} AND id_usuario = {ID_USUARIO}) THEN
        RAISE EXCEPTION 'No coincide la cuenta especialista esperada';
    END IF;
    IF (SELECT count(*) FROM public.paciente) <> 0 OR (SELECT count(*) FROM public.consulta) <> 0
       OR (SELECT count(*) FROM public.signos_vitales) <> 0
       OR (SELECT count(*) FROM public.detalle_consulta) <> 0
       OR (SELECT count(*) FROM public.paciente_antecedente) <> 0
       OR (SELECT count(*) FROM public.cluster_perfil) <> 0
       OR (SELECT count(*) FROM public.paciente_cluster) <> 0
       OR (SELECT count(*) FROM public.cluster_modelo) <> 0 THEN
        RAISE EXCEPTION 'La carga exige las tablas de pacientes, consultas y clustering vacías';
    END IF;
    FOR v_caso IN SELECT value FROM jsonb_array_elements(v_casos) LOOP
        INSERT INTO public.paciente (nombres, apellidos, num_dni, sexo, fecha_nacim, id_usuario)
        VALUES (v_caso->>'nombres', v_caso->>'apellidos', v_caso->>'dni',
                v_caso->>'sexo', (v_caso->>'fecha_nacim')::date, {ID_USUARIO})
        RETURNING id_paciente INTO v_id_paciente;

        INSERT INTO public.consulta (
            fecha_hora, tipo_consulta, id_paciente, id_especialista,
            diagnostico_principal, diagnosticos_secundarios, concordancia, prioridad,
            observaciones, recomendaciones, condicion_principal_ranking,
            probabilidad_principal, version_modelos, evidencias_modelo,
            resultado_probabilistico, datos_clinicos
        ) VALUES (
            timestamptz '2026-11-23 12:00:00-05' + ((v_caso->>'numero')::int * interval '1 minute'),
            'prueba_sintetica', v_id_paciente, {ID_ESPECIALISTA},
            v_caso->>'etiqueta', '[]'::jsonb, 'insuficiente', NULL,
            'Conclusión simulada para prueba técnica; no corresponde a una evaluación profesional real.',
            'Caso ficticio para comprobar el funcionamiento de ProSys.',
            v_caso->'resultado'->'ranking_probabilistico'->0->>'enfermedad',
            (v_caso->'resultado'->'ranking_probabilistico'->0->>'probabilidad_porcentaje')::numeric,
            v_caso->'resultado'->>'version', v_caso->'evidencias',
            v_caso->'resultado' || jsonb_build_object(
                'resultados_clinicos', v_caso->'resultado', 'resultados_experimentales', '[]'::jsonb
            ),
            jsonb_build_object('signos_vitales', v_caso->'signos', 'sintomas', v_caso->'sintomas',
                               'antecedentes', v_caso->'antecedentes_datos', 'origen', 'sintetico')
        ) RETURNING id_consulta INTO v_id_consulta;

        INSERT INTO public.signos_vitales (
            fecha_toma, saturacion_o2, frec_respiratoria, temperatura, id_paciente,
            id_especialista, presion_sistolica, presion_diastolica, glucosa,
            frecuencia_cardiaca, id_consulta
        ) VALUES (
            date '2026-11-23', (v_caso->'signos'->>'saturacion_o2')::numeric,
            (v_caso->'signos'->>'frecuencia_respiratoria')::integer,
            (v_caso->'signos'->>'temperatura')::numeric, v_id_paciente, {ID_ESPECIALISTA},
            (v_caso->'signos'->>'presion_sistolica')::integer,
            (v_caso->'signos'->>'presion_diastolica')::integer,
            (v_caso->'signos'->>'glucosa')::numeric,
            (v_caso->'signos'->>'frecuencia_cardiaca')::integer, v_id_consulta
        );

        FOR v_sintoma IN SELECT value FROM jsonb_array_elements(v_caso->'sintomas') LOOP
            SELECT id_concepto INTO v_id_concepto FROM public.diccionario_clinico
            WHERE categoria = 'SINTOMA' AND nombre = v_sintoma->>'nombre' LIMIT 1;
            IF v_id_concepto IS NULL THEN
                INSERT INTO public.diccionario_clinico (categoria, nombre)
                VALUES ('SINTOMA', v_sintoma->>'nombre') RETURNING id_concepto INTO v_id_concepto;
            END IF;
            INSERT INTO public.detalle_consulta (presente, id_consulta, id_concepto, tipo_concepto)
            VALUES ((v_sintoma->>'presente')::boolean, v_id_consulta, v_id_concepto, 'SINTOMA');
            v_id_concepto := NULL;
        END LOOP;

        FOR v_antecedente IN SELECT value FROM jsonb_array_elements(v_caso->'antecedentes') LOOP
            SELECT id_concepto INTO v_id_concepto FROM public.diccionario_clinico
            WHERE categoria = 'ANTECEDENTE_RESPIRATORIO' AND nombre = v_antecedente->>'nombre' LIMIT 1;
            IF v_id_concepto IS NULL THEN
                INSERT INTO public.diccionario_clinico (categoria, nombre)
                VALUES ('ANTECEDENTE_RESPIRATORIO', v_antecedente->>'nombre') RETURNING id_concepto INTO v_id_concepto;
            END IF;
            INSERT INTO public.paciente_antecedente
                (id_paciente, id_concepto, id_consulta, fecha_deteccion, estado)
            VALUES (v_id_paciente, v_id_concepto, v_id_consulta, date '2026-11-23',
                    v_antecedente->>'estado');
            v_id_concepto := NULL;
        END LOOP;
    END LOOP;
END $$;
COMMIT;

-- Verificación: debe devolver 84 pacientes, consultas y tomas de signos.
SELECT (SELECT count(*) FROM public.paciente) AS pacientes,
       (SELECT count(*) FROM public.consulta) AS consultas,
       (SELECT count(*) FROM public.signos_vitales) AS signos;
"""


if __name__ == "__main__":
    lote = construir_casos()
    SALIDA.write_text(generar_sql(lote), encoding="utf-8")
    print(f"Generados {len(lote)} casos sintéticos en {SALIDA}")
