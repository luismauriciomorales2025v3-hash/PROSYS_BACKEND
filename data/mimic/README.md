# Directorio de Fuentes Clínicas Autorizadas (`data/mimic/`)

## 1. Política de privacidad y control de versiones (Git / Render / GitHub)
- **Este directorio NO incluye datos clínicos ni credenciales.**
- Los archivos reales de **MIMIC-IV** y **MIMIC-IV-ED** están estrictamente ignorados en `.gitignore` (`data/mimic/*`, `data/mimic/**` con excepción explícita únicamente para este `data/mimic/README.md`).
- **Nunca suba tablas MIMIC, datasets generados (`prosys_cohorte_respiratoria_v2.csv`) ni credenciales de acceso a GitHub, Cloudflare Pages ni Render.**
- El proyecto **no** descarga MIMIC automáticamente ni almacena usuarios, contraseñas o tokens. Los datos deben obtenerse exclusivamente mediante acceso autorizado vigente (PhysioNet / convenio institucional).
- Los reportes generados en `reports/fase2b/` tienen prohibido exponer `subject_id`, `hadm_id`, `stay_id` o datos personales identificables (PII).

## 2. Estructura esperada de carpetas y archivos
Coloque manualmente los archivos comprimidos oficiales manteniendo exactamente esta estructura:

```text
data/
└── mimic/
    ├── README.md                  # Este archivo (único archivo versionable aquí)
    ├── hosp/
    │   ├── patients.csv.gz        # Obligatorio: subject_id, gender, anchor_age
    │   ├── admissions.csv.gz      # Obligatorio: subject_id, hadm_id, admittime
    │   ├── diagnoses_icd.csv.gz   # Obligatorio: subject_id, hadm_id, icd_code, icd_version
    │   └── d_icd_diagnoses.csv.gz # Opcional recomendada: icd_code, icd_version, long_title
    └── ed/
        ├── edstays.csv.gz         # Obligatorio: subject_id, stay_id, intime
        ├── triage.csv.gz          # Obligatorio: subject_id, stay_id
        └── vitalsign.csv.gz       # Opcional recomendada: subject_id, stay_id, charttime
```

## 3. Pasos de ejecución segura (PowerShell — Windows)

### Paso A: Prevalidación técnica sin construir cohorte (`--validate-only`)
Verifica existencia, tamaño > 0, integridad gzip, ausencia de HTML disfrazado, encabezados, tipos de identificadores, duplicados, cobertura ICD-10, espacio en disco y seguridad de rutas:

```powershell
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
```
- Código `0`: todas las fuentes válidas y listas para construir la cohorte.
- Código `2`: faltan fuentes (`BLOQUEADO_POR_FUENTE`).
- Código `3`: fuentes presentes con errores de formato, gzip corrupto, HTML o esquema inválido.

### Paso B: Construcción reproducible de la cohorte v2 (cuando Paso A devuelva código `0`)
```powershell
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
