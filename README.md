# ProSys Backend — Sistema Experto Respiratorio

Backend desarrollado con **FastAPI**, **SQLAlchemy**, **Pydantic**, **pgmpy** y **scikit-learn** para el sistema experto respiratorio **ProSys**.

## Administración de usuarios, roles y auditoría

El registro público crea cuentas de especialista en estado `pendiente`. Un administrador aprobado decide si la solicitud se aprueba o se rechaza. Los cambios de rol son una acción separada y solo se permiten sobre cuentas aprobadas.

### Asignar o retirar un rol

`PATCH /admin/usuarios/{id_usuario}/roles` acepta uno de estos cuerpos:

```json
{"rol": "admin", "accion": "agregar"}
```

```json
{"rol": "admin", "accion": "quitar"}
```

El rol `especialista` también se puede agregar o quitar con el mismo endpoint. Solo otro administrador puede hacer el cambio; cada cuenta debe conservar al menos un rol y el sistema debe conservar al menos un administrador aprobado. La respuesta incluye `rol` (rol principal, con `admin` prioritario) y `roles` (lista completa).

Antes de desplegar esta versión, ejecutar manualmente `migrations/002_auditoria_roles_administrativos.sql` en Supabase SQL Editor. La migración agrega `auditoria.detalle` sin eliminar datos existentes.

### Consultar auditoría con filtros y paginación

`GET /admin/auditoria` conserva el formato de lista actual y admite `limite` (1–200), `salto`, `accion`, `usuario_id`, `desde` y `hasta` (fechas ISO 8601). `usuario_id` busca coincidencias como administrador actor o como usuario afectado. Las acciones incluyen `aprobado`, `rechazado`, `cambio_rol` y `password_reset`; `detalle` registra el antes y después de estados/roles, nunca contraseñas.

## Modelos Bayesianos Existentes (No Modificados en Fase 1)

Ubicados en `app/modelos_bayesianos/`:
- `neumonia` (`dx_neumonia`)
- `insuficiencia_respiratoria` (`dx_insuficiencia_respiratoria`)
- `epoc` (`dx_epoc`)
- `asma` (`dx_asma`)

## Fase 1: Auditoría de Dataset, Normalización y Arquitectura Reutilizable

### Componentes principales
- **Catálogo diagnóstico versionado:** `app/modelos_bayesianos/catalogo_enfermedades_respiratorias.json`
- **Arquitectura genérica reutilizable:** `app/services/arquitectura_modelos_bayesianos.py`
- **Comando CLI de auditoría:** `app/models/audit_models.py`
- **Endpoints administrativos de auditoría (solo admin JWT):**
  - `GET /api/admin/modelos/auditoria`
  - `GET /api/admin/modelos/candidatos`
  - `GET /api/admin/modelos/candidatos/{modelo_id}`

### Ejecutar la auditoría en PowerShell (Windows)

En una sola línea desde la raíz del proyecto (`Prosys_BACKEND`):

```powershell
.\venv\Scripts\python.exe -m app.models.audit_models --dataset app/datasets/procesados/prosys_dataset_final_v1.csv --output-dir reports --min-positive-patients 20 --top-n 10 --seed 42 --force
```

En múltiples líneas en PowerShell (con acento grave `` ` ``):

```powershell
.\venv\Scripts\python.exe -m app.models.audit_models `
  --dataset app/datasets/procesados/prosys_dataset_final_v1.csv `
  --output-dir reports `
  --min-positive-patients 20 `
  --top-n 10 `
  --seed 42 `
  --force
```

En Linux / macOS (Bash):

```bash
python -m app.models.audit_models \
  --dataset app/datasets/procesados/prosys_dataset_final_v1.csv \
  --output-dir reports \
  --min-positive-patients 20 \
  --top-n 10 \
  --seed 42 \
  --force
```

### Informes generados en `reports/`
1. `reports/auditoria_dataset_modelos.json`
2. `reports/auditoria_dataset_modelos.csv`
3. `reports/ranking_modelos_candidatos.json`
4. `reports/ranking_modelos_candidatos.csv`
5. `reports/resumen_fase_1.md`
6. `reports/fugas_informacion_detectadas.json`
7. `reports/calidad_variables.json`

## Fase 2: Integración Clínica CIE-10 y Dataset Ampliado (`prosys_dataset_cie10_v2`)

### Fuentes clínicas autorizadas compatibles
Colocar los archivos autorizados (sin credenciales embebidas ni datos identificables) bajo `data/mimic/` o pasar sus rutas por parámetro:
- **MIMIC-IV completo (`hosp/`):**
  - `data/mimic/hosp/diagnoses_icd.csv.gz` *(obligatorio: `subject_id`, `hadm_id` o `stay_id`, `icd_code`, `icd_version`)*
  - `data/mimic/hosp/d_icd_diagnoses.csv.gz` *(opcional recomendado: `icd_code`, `icd_version`, `long_title`)*
  - `data/mimic/hosp/patients.csv.gz` *(opcional: `subject_id`, `gender`, `anchor_age`)*
  - `data/mimic/hosp/admissions.csv.gz` *(opcional recomendado: `subject_id`, `hadm_id`, `admittime`, `dischtime`)*
- **MIMIC-IV-ED (`ed/`):** `data/mimic/ed/edstays.csv.gz` *(y `diagnosis.csv.gz` si aplica)* para mapear `stay_id` a `hadm_id` sin cruzar admisiones.
- **Exportación hospitalaria autorizada:** CSV o XLSX con identificador seudonimizado de paciente, identificador de episodio/admisión, código CIE-10, versión del código, descripción diagnóstica y fecha opcional.

### Ejecutar la integración en PowerShell (Windows)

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

Si falta la fuente diagnóstica obligatoria, el comando finaliza con código de salida distinto de cero (`2`), emite el diagnóstico `BLOQUEADO_POR_FUENTE` en `reports/fase2/` y no crea un dataset v2 ficticio.

### Endpoints administrativos Fase 2 (solo admin JWT)
- `GET /api/admin/modelos/fase2/estado`
- `GET /api/admin/modelos/fase2/cobertura`
- `GET /api/admin/modelos/fase2/ranking`
- `GET /api/admin/modelos/fase2/candidatos/{modelo_id}`

## Fase 2B: Cohorte Respiratoria Ampliada (`prosys_cohorte_respiratoria_v2`)

Construye una cohorte respiratoria ampliada directamente desde las tablas completas autorizadas de **MIMIC-IV** (`hosp/`) y **MIMIC-IV-ED** (`ed/`) procesadas por chunks bajo el catálogo **"Condiciones respiratorias y cardiorrespiratorias priorizadas"** (capítulos CIE-10 `A`, `C`, `I`, `J`, `R` y `U`: 4 modelos preservados + 12 candidatos), preservando intactos `prosys_dataset_final_v1.csv` y los cuatro modelos bayesianos existentes, sin entrenar ni activar ningún modelo.

### Fuentes esperadas (ignoradas en Git, ver `data/mimic/README.md`)
- `data/mimic/hosp/patients.csv.gz` *(obligatorio)*
- `data/mimic/hosp/admissions.csv.gz` *(obligatorio)*
- `data/mimic/hosp/diagnoses_icd.csv.gz` *(obligatorio)*
- `data/mimic/hosp/d_icd_diagnoses.csv.gz` *(opcional recomendado)*
- `data/mimic/ed/edstays.csv.gz` *(obligatorio)*
- `data/mimic/ed/triage.csv.gz` *(obligatorio)*
- `data/mimic/ed/vitalsign.csv.gz` *(opcional recomendado para completar vitales tempranos sin fuga temporal)*

### Prevalidar fuentes antes de construir (`--validate-only`) en PowerShell (Windows)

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

Códigos de salida: `0` (fuentes válidas), `2` (`BLOQUEADO_POR_FUENTE`), `3` (fuentes existentes inválidas).

### Ejecutar la construcción de la cohorte en PowerShell (Windows)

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

Si faltan las tablas obligatorias de MIMIC-IV / MIMIC-IV-ED, el comando finaliza con código de salida `2`, registra el estado `BLOQUEADO_POR_FUENTE` con `conteos_disponibles = false` y conteos `null` en `reports/fase2b/` y **no** genera un archivo `prosys_cohorte_respiratoria_v2.csv` ficticio.

### Informes generados en `reports/fase2b/`
1. `reports/fase2b/resumen_fase_2b.md`
2. `reports/fase2b/tamaño_cohorte.json`
3. `reports/fase2b/cobertura_fuentes.json`
4. `reports/fase2b/calidad_variables.json`
5. `reports/fase2b/distribucion_diagnosticos.json`
6. `reports/fase2b/ranking_modelos.json`
7. `reports/fase2b/auditoria_temporal.json`
8. `reports/fase2b/auditoria_joins.json`
9. `reports/fase2b/variables_sintomaticas.json`
10. `reports/fase2b/pacientes_por_modelo.csv`
11. `reports/fase2b/prevalidacion_fuentes.json` *(cuando se ejecuta `--validate-only`)*

## Pruebas automatizadas

```powershell
.\venv\Scripts\python.exe -m pytest -v
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```
