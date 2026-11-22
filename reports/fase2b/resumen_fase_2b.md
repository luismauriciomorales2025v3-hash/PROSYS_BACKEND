# Resumen de Fase 2B — Condiciones respiratorias y cardiorrespiratorias priorizadas

**ESTADO GENERAL: BLOQUEADO_POR_FUENTE**

- **Fecha (UTC):** 2026-11-22T06:59:43.071288+00:00
- **conteos_disponibles:** `false` (no existen conteos reales; no se representan ceros ficticios)
- **Motivo de bloqueo:** Las tablas reales autorizadas de MIMIC-IV y MIMIC-IV-ED no están disponibles.
- **Dataset `prosys_cohorte_respiratoria_v2.csv`:** No construido (no se generaron datos ni archivos falsos).

## Alcance CIE-10 del catálogo (no exclusivamente J00-J99)
- **Capítulo A:** Enfermedades infecciosas
- **Capítulo C:** Neoplasias
- **Capítulo I:** Enfermedades circulatorias
- **Capítulo J:** Enfermedades respiratorias
- **Capítulo R:** Signos y afecciones no clasificadas
- **Capítulo U:** Códigos para propósitos especiales

## Estado de los 16 modelos del catálogo (4 preservados + 12 candidatos)
| # | Modelo | Tipo | Familia CIE-10 | Ola | Positivos | Negativos | Pacientes únicos | Conteos disponibles | Entrenable | Estado |
|---:|---|---|---|---|---|---|---|---|---|---|
| 1 | `bronquitis_aguda` (Bronquitis aguda) | candidato | `J20` | OLA_1 | `null` | `null` | `null` | `false` | `NO_DETERMINADO` | `BLOQUEADO_POR_FUENTE` |
| 2 | `influenza` (Influenza) | candidato | `J09-J11` | OLA_1 | `null` | `null` | `null` | `false` | `NO_DETERMINADO` | `BLOQUEADO_POR_FUENTE` |
| 3 | `covid_19` (COVID-19) | candidato | `U07.1` | OLA_1 | `null` | `null` | `null` | `false` | `NO_DETERMINADO` | `BLOQUEADO_POR_FUENTE` |
| 4 | `tuberculosis_pulmonar` (Tuberculosis pulmonar) | candidato | `A15-A16` | OLA_2 | `null` | `null` | `null` | `false` | `NO_DETERMINADO` | `BLOQUEADO_POR_FUENTE` |
| 5 | `bronquiectasias` (Bronquiectasias) | candidato | `J47` | OLA_2 | `null` | `null` | `null` | `false` | `NO_DETERMINADO` | `BLOQUEADO_POR_FUENTE` |
| 6 | `derrame_pleural` (Derrame pleural) | candidato | `J90` | OLA_3 | `null` | `null` | `null` | `false` | `NO_DETERMINADO` | `BLOQUEADO_POR_FUENTE` |
| 7 | `fibrosis_pulmonar` (Fibrosis pulmonar) | candidato | `J84` | OLA_2 | `null` | `null` | `null` | `false` | `NO_DETERMINADO` | `BLOQUEADO_POR_FUENTE` |
| 8 | `embolia_pulmonar` (Embolia pulmonar) | candidato | `I26` | OLA_3 | `null` | `null` | `null` | `false` | `NO_DETERMINADO` | `BLOQUEADO_POR_FUENTE` |
| 9 | `cancer_pulmon` (Cáncer de pulmón) | candidato | `C34` | OLA_2 | `null` | `null` | `null` | `false` | `NO_DETERMINADO` | `BLOQUEADO_POR_FUENTE` |
| 10 | `sdra` (Síndrome de dificultad respiratoria aguda) | candidato | `J80` | OLA_3 | `null` | `null` | `null` | `false` | `NO_DETERMINADO` | `BLOQUEADO_POR_FUENTE` |
| 11 | `laringitis_aguda` (Laringitis aguda) | candidato | `J04` | OLA_1 | `null` | `null` | `null` | `false` | `NO_DETERMINADO` | `BLOQUEADO_POR_FUENTE` |
| 12 | `paro_respiratorio` (Paro respiratorio) | candidato | `R09.2` | OLA_3 | `null` | `null` | `null` | `false` | `NO_DETERMINADO` | `BLOQUEADO_POR_FUENTE` |
| 13 | `neumonia` (Neumonía) | preservado | `J18` | - | `null` | `null` | `null` | `false` | `NO_DETERMINADO` | `PRESERVADO_FASE1` |
| 14 | `insuficiencia_respiratoria` (Insuficiencia respiratoria) | preservado | `J96` | - | `null` | `null` | `null` | `false` | `NO_DETERMINADO` | `PRESERVADO_FASE1` |
| 15 | `epoc` (EPOC) | preservado | `J44` | - | `null` | `null` | `null` | `false` | `NO_DETERMINADO` | `PRESERVADO_FASE1` |
| 16 | `asma` (Asma) | preservado | `J45` | - | `null` | `null` | `null` | `false` | `NO_DETERMINADO` | `PRESERVADO_FASE1` |

## Archivos faltantes requeridos
| Rol | Ruta esperada | Columnas requeridas | Obligatorio |
|---|---|---|---|
| `patients` | `data/mimic/hosp/patients.csv.gz` | `subject_id, gender, anchor_age` | Sí |
| `admissions` | `data/mimic/hosp/admissions.csv.gz` | `subject_id, hadm_id, admittime` | Sí |
| `diagnoses` | `data/mimic/hosp/diagnoses_icd.csv.gz` | `subject_id, hadm_id, icd_code, icd_version` | Sí |
| `dictionary` | `data/mimic/hosp/d_icd_diagnoses.csv.gz` | `icd_code, icd_version, long_title` | Opcional |
| `edstays` | `data/mimic/ed/edstays.csv.gz` | `subject_id, stay_id, intime` | Sí |
| `triage` | `data/mimic/ed/triage.csv.gz` | `subject_id, stay_id` | Sí |
| `vitalsign` | `data/mimic/ed/vitalsign.csv.gz` | `subject_id, stay_id, charttime` | Opcional |

## Matriz de disponibilidad de variables por candidato
| Modelo | Variable | Requerida | Disponible en fuentes actuales | Fuente | Cobertura real | Estado |
|---|---|---|---|---|---|---|
| `bronquitis_aguda` | `grupo_edad` | Sí | Sí | `patients+edstays` | `null` | `PENDIENTE_FUENTE` |
| `bronquitis_aguda` | `sexo_cat` | Sí | Sí | `patients/edstays` | `null` | `PENDIENTE_FUENTE` |
| `bronquitis_aguda` | `tos_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `bronquitis_aguda` | `esputo_motivo_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `bronquitis_aguda` | `disnea_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `bronquitis_aguda` | `fiebre_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `bronquitis_aguda` | `temperatura_cat` | Sí | Sí | `triage/vitalsign (v2)` | `null` | `PENDIENTE_FUENTE` |
| `bronquitis_aguda` | `rr_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `bronquitis_aguda` | `spo2_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `bronquitis_aguda` | `ant_bronquitis_bronquiolitis` | Sí | Sí | `admissions+diagnoses_icd(<intime)` | `null` | `PENDIENTE_FUENTE` |
| `bronquitis_aguda` | `tipo de tos` | Sí | No | `icu/chartevents / notas clínicas` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `bronquitis_aguda` | `tabaquismo` | Sí | No | `hosp/omr / discharge notes / chartevents` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `influenza` | `grupo_edad` | Sí | Sí | `patients+edstays` | `null` | `PENDIENTE_FUENTE` |
| `influenza` | `sexo_cat` | Sí | Sí | `patients/edstays` | `null` | `PENDIENTE_FUENTE` |
| `influenza` | `fiebre_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `influenza` | `temperatura_cat` | Sí | Sí | `triage/vitalsign (v2)` | `null` | `PENDIENTE_FUENTE` |
| `influenza` | `tos_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `influenza` | `disnea_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `influenza` | `rr_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `influenza` | `spo2_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `influenza` | `fc_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `influenza` | `pruebas moleculares` | Sí | No | `hosp/labevents / microbiologyevents (PCR/NAAT)` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `influenza` | `tipo de tos` | Sí | No | `icu/chartevents / notas clínicas` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `covid_19` | `grupo_edad` | Sí | Sí | `patients+edstays` | `null` | `PENDIENTE_FUENTE` |
| `covid_19` | `sexo_cat` | Sí | Sí | `patients/edstays` | `null` | `PENDIENTE_FUENTE` |
| `covid_19` | `fiebre_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `covid_19` | `temperatura_cat` | Sí | Sí | `triage/vitalsign (v2)` | `null` | `PENDIENTE_FUENTE` |
| `covid_19` | `tos_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `covid_19` | `disnea_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `covid_19` | `hipoxia_motivo_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `covid_19` | `rr_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `covid_19` | `spo2_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `covid_19` | `fc_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `covid_19` | `pruebas moleculares` | Sí | No | `hosp/labevents / microbiologyevents (PCR/NAAT)` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `covid_19` | `imagen diagnóstica` | Sí | No | `mimic-cxr / radiology notes` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `tuberculosis_pulmonar` | `grupo_edad` | Sí | Sí | `patients+edstays` | `null` | `PENDIENTE_FUENTE` |
| `tuberculosis_pulmonar` | `sexo_cat` | Sí | Sí | `patients/edstays` | `null` | `PENDIENTE_FUENTE` |
| `tuberculosis_pulmonar` | `tos_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `tuberculosis_pulmonar` | `esputo_motivo_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `tuberculosis_pulmonar` | `fiebre_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `tuberculosis_pulmonar` | `temperatura_cat` | Sí | Sí | `triage/vitalsign (v2)` | `null` | `PENDIENTE_FUENTE` |
| `tuberculosis_pulmonar` | `dolor_toracico_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `tuberculosis_pulmonar` | `disnea_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `tuberculosis_pulmonar` | `spo2_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `tuberculosis_pulmonar` | `resultados microbiológicos` | Sí | No | `hosp/microbiologyevents.csv.gz` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `tuberculosis_pulmonar` | `imagen diagnóstica` | Sí | No | `mimic-cxr / radiology notes` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `tuberculosis_pulmonar` | `pruebas moleculares` | Sí | No | `hosp/labevents / microbiologyevents (PCR/NAAT)` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `bronquiectasias` | `grupo_edad` | Sí | Sí | `patients+edstays` | `null` | `PENDIENTE_FUENTE` |
| `bronquiectasias` | `sexo_cat` | Sí | Sí | `patients/edstays` | `null` | `PENDIENTE_FUENTE` |
| `bronquiectasias` | `tos_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `bronquiectasias` | `esputo_motivo_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `bronquiectasias` | `disnea_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `bronquiectasias` | `spo2_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `bronquiectasias` | `rr_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `bronquiectasias` | `ant_neumonia` | Sí | Sí | `admissions+diagnoses_icd(<intime)` | `null` | `PENDIENTE_FUENTE` |
| `bronquiectasias` | `ant_bronquitis_bronquiolitis` | Sí | Sí | `admissions+diagnoses_icd(<intime)` | `null` | `PENDIENTE_FUENTE` |
| `bronquiectasias` | `tipo de tos` | Sí | No | `icu/chartevents / notas clínicas` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `bronquiectasias` | `imagen diagnóstica` | Sí | No | `mimic-cxr / radiology notes` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `bronquiectasias` | `resultados microbiológicos` | Sí | No | `hosp/microbiologyevents.csv.gz` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `derrame_pleural` | `grupo_edad` | Sí | Sí | `patients+edstays` | `null` | `PENDIENTE_FUENTE` |
| `derrame_pleural` | `sexo_cat` | Sí | Sí | `patients/edstays` | `null` | `PENDIENTE_FUENTE` |
| `derrame_pleural` | `disnea_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `derrame_pleural` | `dolor_toracico_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `derrame_pleural` | `tos_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `derrame_pleural` | `rr_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `derrame_pleural` | `spo2_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `derrame_pleural` | `fc_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `derrame_pleural` | `imagen diagnóstica` | Sí | No | `mimic-cxr / radiology notes` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `derrame_pleural` | `esfuerzo respiratorio` | Sí | No | `icu/chartevents` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `fibrosis_pulmonar` | `grupo_edad` | Sí | Sí | `patients+edstays` | `null` | `PENDIENTE_FUENTE` |
| `fibrosis_pulmonar` | `sexo_cat` | Sí | Sí | `patients/edstays` | `null` | `PENDIENTE_FUENTE` |
| `fibrosis_pulmonar` | `disnea_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `fibrosis_pulmonar` | `tos_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `fibrosis_pulmonar` | `hipoxia_motivo_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `fibrosis_pulmonar` | `spo2_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `fibrosis_pulmonar` | `rr_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `fibrosis_pulmonar` | `imagen diagnóstica` | Sí | No | `mimic-cxr / radiology notes` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `fibrosis_pulmonar` | `pruebas funcionales pulmonares` | Sí | No | `PFT / notas ambulatorias` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `fibrosis_pulmonar` | `esfuerzo respiratorio` | Sí | No | `icu/chartevents` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `fibrosis_pulmonar` | `tabaquismo` | Sí | No | `hosp/omr / discharge notes / chartevents` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `embolia_pulmonar` | `grupo_edad` | Sí | Sí | `patients+edstays` | `null` | `PENDIENTE_FUENTE` |
| `embolia_pulmonar` | `sexo_cat` | Sí | Sí | `patients/edstays` | `null` | `PENDIENTE_FUENTE` |
| `embolia_pulmonar` | `disnea_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `embolia_pulmonar` | `dolor_toracico_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `embolia_pulmonar` | `hipoxia_motivo_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `embolia_pulmonar` | `spo2_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `embolia_pulmonar` | `rr_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `embolia_pulmonar` | `fc_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `embolia_pulmonar` | `pas_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `embolia_pulmonar` | `imagen diagnóstica` | Sí | No | `mimic-cxr / radiology notes` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `embolia_pulmonar` | `gasometría` | Sí | No | `hosp/labevents (arterial blood gas)` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `cancer_pulmon` | `grupo_edad` | Sí | Sí | `patients+edstays` | `null` | `PENDIENTE_FUENTE` |
| `cancer_pulmon` | `sexo_cat` | Sí | Sí | `patients/edstays` | `null` | `PENDIENTE_FUENTE` |
| `cancer_pulmon` | `tos_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `cancer_pulmon` | `disnea_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `cancer_pulmon` | `dolor_toracico_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `cancer_pulmon` | `spo2_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `cancer_pulmon` | `rr_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `cancer_pulmon` | `tabaquismo` | Sí | No | `hosp/omr / discharge notes / chartevents` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `cancer_pulmon` | `imagen diagnóstica` | Sí | No | `mimic-cxr / radiology notes` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `cancer_pulmon` | `anatomía patológica` | Sí | No | `pathology notes / discharge` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `sdra` | `grupo_edad` | Sí | Sí | `patients+edstays` | `null` | `PENDIENTE_FUENTE` |
| `sdra` | `sexo_cat` | Sí | Sí | `patients/edstays` | `null` | `PENDIENTE_FUENTE` |
| `sdra` | `disnea_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `sdra` | `hipoxia_motivo_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `sdra` | `rr_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `sdra` | `spo2_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `sdra` | `fc_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `sdra` | `pas_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `sdra` | `PaO2` | Sí | No | `hosp/labevents` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `sdra` | `FiO2` | Sí | No | `icu/chartevents o ed/pyxis/o2` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `sdra` | `PaO2/FiO2` | Sí | No | `hosp/labevents + icu/chartevents` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `sdra` | `gasometría` | Sí | No | `hosp/labevents (arterial blood gas)` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `sdra` | `ventilación` | Sí | No | `icu/procedureevents / chartevents` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `sdra` | `imagen diagnóstica` | Sí | No | `mimic-cxr / radiology notes` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `sdra` | `chartevents` | Sí | No | `mimic-iv/icu/chartevents.csv.gz` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `laringitis_aguda` | `grupo_edad` | Sí | Sí | `patients+edstays` | `null` | `PENDIENTE_FUENTE` |
| `laringitis_aguda` | `sexo_cat` | Sí | Sí | `patients/edstays` | `null` | `PENDIENTE_FUENTE` |
| `laringitis_aguda` | `tos_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `laringitis_aguda` | `disnea_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `laringitis_aguda` | `fiebre_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `laringitis_aguda` | `temperatura_cat` | Sí | Sí | `triage/vitalsign (v2)` | `null` | `PENDIENTE_FUENTE` |
| `laringitis_aguda` | `rr_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `laringitis_aguda` | `spo2_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `laringitis_aguda` | `esfuerzo respiratorio` | Sí | No | `icu/chartevents` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `paro_respiratorio` | `grupo_edad` | Sí | Sí | `patients+edstays` | `null` | `PENDIENTE_FUENTE` |
| `paro_respiratorio` | `sexo_cat` | Sí | Sí | `patients/edstays` | `null` | `PENDIENTE_FUENTE` |
| `paro_respiratorio` | `disnea_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `paro_respiratorio` | `hipoxia_motivo_cat` | Sí | Sí | `triage.chiefcomplaint` | `null` | `PENDIENTE_FUENTE` |
| `paro_respiratorio` | `rr_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `paro_respiratorio` | `spo2_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `paro_respiratorio` | `fc_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `paro_respiratorio` | `pas_cat` | Sí | Sí | `triage/vitalsign` | `null` | `PENDIENTE_FUENTE` |
| `paro_respiratorio` | `ventilación` | Sí | No | `icu/procedureevents / chartevents` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `paro_respiratorio` | `gasometría` | Sí | No | `hosp/labevents (arterial blood gas)` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |
| `paro_respiratorio` | `chartevents` | Sí | No | `mimic-iv/icu/chartevents.csv.gz` | `null` | `AUSENTE_EN_TRIAGE_VITALES_BASE` |

## Variables clínicas probablemente ausentes (sin imputación)
- **imagen diagnóstica** (`mimic-cxr / radiology notes`): No imputar ni sustituir por reglas; documentar ausencia explícita.
- **gasometría** (`hosp/labevents (arterial blood gas)`): No imputar ni sustituir por reglas.
- **PaO2** (`hosp/labevents`): No imputar ni sustituir por reglas.
- **FiO2** (`icu/chartevents o ed/pyxis/o2`): No imputar ni sustituir por reglas.
- **PaO2/FiO2** (`hosp/labevents + icu/chartevents`): No imputar ni sustituir por reglas.
- **ventilación** (`icu/procedureevents / chartevents`): No imputar ni sustituir por reglas.
- **chartevents** (`mimic-iv/icu/chartevents.csv.gz`): No imputar ni sustituir por reglas.
- **tabaquismo** (`hosp/omr / discharge notes / chartevents`): Permanece como DESCONOCIDO explícito sin imputación.
- **tipo de tos** (`icu/chartevents / notas clínicas`): Permanece como DESCONOCIDO explícito sin imputación.
- **patrón respiratorio** (`icu/chartevents`): Permanece como DESCONOCIDO explícito sin imputación.
- **esfuerzo respiratorio** (`icu/chartevents`): Permanece como DESCONOCIDO explícito sin imputación.
- **resultados microbiológicos** (`hosp/microbiologyevents.csv.gz`): No imputar ni sustituir por reglas.
- **anatomía patológica** (`pathology notes / discharge`): No imputar ni sustituir por reglas.
- **pruebas moleculares** (`hosp/labevents / microbiologyevents (PCR/NAAT)`): No imputar ni sustituir por reglas.
- **pruebas funcionales pulmonares** (`PFT / notas ambulatorias`): No imputar ni sustituir por reglas.

## Comandos PowerShell seguros
```powershell
# 1. Prevalidar fuentes (--validate-only)
.\venv\Scripts\python.exe -m app.models.build_respiratory_cohort `
  --validate-only `
  --patients data/mimic/hosp/patients.csv.gz `
  --admissions data/mimic/hosp/admissions.csv.gz `
  --diagnoses data/mimic/hosp/diagnoses_icd.csv.gz `
  --dictionary data/mimic/hosp/d_icd_diagnoses.csv.gz `
  --edstays data/mimic/ed/edstays.csv.gz `
  --triage data/mimic/ed/triage.csv.gz `
  --vitalsign data/mimic/ed/vitalsign.csv.gz `
  --catalog app/modelos_bayesianos/catalogo_enfermedades_respiratorias.json `
  --output app/datasets/procesados/prosys_cohorte_respiratoria_v2.csv `
  --reports-dir reports/fase2b

# 2. Construir cohorte cuando la prevalidación devuelva código 0
.\venv\Scripts\python.exe -m app.models.build_respiratory_cohort `
  --patients data/mimic/hosp/patients.csv.gz `
  --admissions data/mimic/hosp/admissions.csv.gz `
  --diagnoses data/mimic/hosp/diagnoses_icd.csv.gz `
  --dictionary data/mimic/hosp/d_icd_diagnoses.csv.gz `
  --edstays data/mimic/ed/edstays.csv.gz `
  --triage data/mimic/ed/triage.csv.gz `
  --vitalsign data/mimic/ed/vitalsign.csv.gz `
  --catalog app/modelos_bayesianos/catalogo_enfermedades_respiratorias.json `
  --output app/datasets/procesados/prosys_cohorte_respiratoria_v2.csv `
  --reports-dir reports/fase2b `
  --adult-only `
  --chunksize 50000 `
  --seed 42 `
  --force
```
