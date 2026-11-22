# Resumen de Fase 2 — Integración Diagnóstica CIE-10

**ESTADO GENERAL: BLOQUEADO_POR_FUENTE**

- **Fecha (UTC):** 2026-11-22T06:14:25.897110+00:00
- **Dataset base intacto:** `app/datasets/procesados/prosys_dataset_final_v1.csv` (SHA-256: `95335605a9d7775a4784c04c5c4d61329d57d5e98166d2b7732705c8811f379f`)
- **Dataset ampliado `prosys_dataset_cie10_v2.csv`:** No construido (no existen archivos diagnósticos CIE-10 reales en el repositorio; no se simularon datos).

## 1. Fuentes clínicas faltantes obligatorias y opcionales
| Rol | Ruta esperada | Columnas mínimas | Requerido |
|---|---|---|---|
| `diagnoses` | `data/mimic/hosp/diagnoses_icd.csv.gz` | `subject_id, hadm_id (o stay_id), icd_code, icd_version` | Sí |
| `dictionary` | `data/mimic/hosp/d_icd_diagnoses.csv.gz` | `icd_code, icd_version, long_title` | Opcional recomendado |
| `patients` | `data/mimic/hosp/patients.csv.gz` | `subject_id, gender, anchor_age` | Opcional recomendado |
| `admissions` | `data/mimic/hosp/admissions.csv.gz` | `subject_id, hadm_id, admittime, dischtime` | Opcional recomendado |
| `edstays` | `data/mimic/ed/edstays.csv.gz` | `subject_id, stay_id, hadm_id` | Opcional recomendado |

## 2. Tabla de estado de modelos
| Ranking | Modelo | CIE-10 | Pacientes positivos | Pacientes negativos | Desconocidos | Cobertura | Prevalencia | Viabilidad | Estado |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | Bronquitis aguda | N/D | 0 | 0 | 0 | 0.00% | 0.00% | 0.00 | BLOQUEADO_POR_FUENTE |
| 2 | Influenza | N/D | 0 | 0 | 0 | 0.00% | 0.00% | 0.00 | BLOQUEADO_POR_FUENTE |
| 3 | COVID-19 | N/D | 0 | 0 | 0 | 0.00% | 0.00% | 0.00 | BLOQUEADO_POR_FUENTE |
| 4 | Tuberculosis pulmonar | N/D | 0 | 0 | 0 | 0.00% | 0.00% | 0.00 | BLOQUEADO_POR_FUENTE |
| 5 | Bronquiectasias | N/D | 0 | 0 | 0 | 0.00% | 0.00% | 0.00 | BLOQUEADO_POR_FUENTE |
| 6 | Derrame pleural | N/D | 0 | 0 | 0 | 0.00% | 0.00% | 0.00 | BLOQUEADO_POR_FUENTE |
| 7 | Fibrosis pulmonar | N/D | 0 | 0 | 0 | 0.00% | 0.00% | 0.00 | BLOQUEADO_POR_FUENTE |
| 8 | Embolia pulmonar | N/D | 0 | 0 | 0 | 0.00% | 0.00% | 0.00 | BLOQUEADO_POR_FUENTE |
| 9 | Cáncer de pulmón | N/D | 0 | 0 | 0 | 0.00% | 0.00% | 0.00 | BLOQUEADO_POR_FUENTE |
| 10 | Síndrome de dificultad respiratoria aguda | N/D | 0 | 0 | 0 | 0.00% | 0.00% | 0.00 | BLOQUEADO_POR_FUENTE |
| 11 | Laringitis aguda | N/D | 0 | 0 | 0 | 0.00% | 0.00% | 0.00 | BLOQUEADO_POR_FUENTE |
| 12 | Paro respiratorio | N/D | 0 | 0 | 0 | 0.00% | 0.00% | 0.00 | BLOQUEADO_POR_FUENTE |
| 13 | Neumonía | N/D | 0 | 0 | 0 | 0.00% | 0.00% | 0.00 | PRESERVADO_FASE1 |
| 14 | Insuficiencia respiratoria | N/D | 0 | 0 | 0 | 0.00% | 0.00% | 0.00 | PRESERVADO_FASE1 |
| 15 | EPOC | N/D | 0 | 0 | 0 | 0.00% | 0.00% | 0.00 | PRESERVADO_FASE1 |
| 16 | Asma | N/D | 0 | 0 | 0 | 0.00% | 0.00% | 0.00 | PRESERVADO_FASE1 |

## 3. Validación de privacidad
- No se copiaron archivos brutos dentro de `reports/fase2/`.
- El verificador automático bloquea columnas PII (`nombre`, `dni`, `telefono`, `email`, `direccion`, `mrn`, `ssn`) y excluye `subject_id`, `hadm_id` y `stay_id` de todos los resúmenes de endpoints administrativos.

## 4. Siguiente paso para desbloquear la integración
Coloque los archivos autorizados de MIMIC-IV / MIMIC-IV-ED (o exportación hospitalaria compatible) en `data/mimic/hosp/` y `data/mimic/ed/` y ejecute en PowerShell:
```powershell
.\venv\Scripts\python.exe -m app.models.build_cie10_dataset `
  --base-dataset app/datasets/procesados/prosys_dataset_final_v1.csv `
  --diagnoses data/mimic/hosp/diagnoses_icd.csv.gz `
  --dictionary data/mimic/hosp/d_icd_diagnoses.csv.gz `
  --patients data/mimic/hosp/patients.csv.gz `
  --admissions data/mimic/hosp/admissions.csv.gz `
  --edstays data/mimic/ed/edstays.csv.gz `
  --output app/datasets/procesados/prosys_dataset_cie10_v2.csv `
  --reports-dir reports/fase2 `
  --catalog app/modelos_bayesianos/catalogo_enfermedades_respiratorias.json `
  --min-positive-patients 20 `
  --top-n 10 `
  --seed 42 `
  --force
```
