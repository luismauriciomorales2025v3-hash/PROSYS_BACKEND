# Resumen de Auditoría — Fase 1: Expansión de Modelos Bayesianos Respiratorios

- **Fecha de generación (UTC):** 2026-11-22T06:14:20.273221+00:00
- **Dataset auditado:** `app/datasets/procesados/prosys_dataset_final_v1.csv`
- **SHA-256 del dataset:** `95335605a9d7775a4784c04c5c4d61329d57d5e98166d2b7732705c8811f379f`
- **Semilla reproducible:** `42` | **Mínimo de pacientes positivos únicos:** `20` | **Top N objetivo:** `10`

## 1. Características del dataset
- **Filas totales (registros / consultas `stay_id`):** 222 (`visitas únicas`: 222)
- **Columnas totales:** 31
- **Pacientes únicos:** 64
- **Columna de paciente identificada:** `subject_id`
- **Columnas diagnósticas identificadas:** `chiefcomplaint, dx_neumonia, dx_insuficiencia_respiratoria, dx_epoc, dx_asma`
- **Columnas de códigos CIE-10 identificadas:** `Ninguna columna explícita de código CIE-10 en el CSV procesado`
- **Columnas de antecedentes:** `tabaquismo, ant_asma, ant_epoc, ant_neumonia, ant_bronquitis_bronquiolitis, ant_insuficiencia_respiratoria`
- **Columnas de síntomas:** `tos_cat, disnea_cat, fiebre_cat, dolor_toracico_cat, tipo_tos, esfuerzo_respiratorio, patron_respiratorio, cantidad_esputo`
- **Columnas de signos vitales:** `hipoxia_motivo_cat, temperatura_cat, rr_cat, spo2_cat, fc_cat, pas_cat`
- **Duplicados exactos de fila:** 0 | **Duplicados `(paciente, hadm_id)`:** 1
- **Variables con alta tasa de faltantes (>=70% entre nulos técnicos/semánticos):** `tos_cat, disnea_cat, tipo_tos, esfuerzo_respiratorio, patron_respiratorio, cantidad_esputo, tabaquismo`
- **Variables constantes o casi constantes (>=85% valor dominante):** `fiebre_cat, dolor_toracico_cat, hipoxia_motivo_cat, cantidad_esputo, tabaquismo, ant_asma, ant_bronquitis_bronquiolitis, dx_neumonia, dx_insuficiencia_respiratoria, dx_epoc, dx_asma`

## 2. Hallazgo crítico sobre disponibilidad real de enfermedades
- En el dataset procesado se encontraron **4 columnas diagnósticas confirmadas (`dx_*`)**, correspondientes a los 4 modelos ya implementados (`neumonia`, `insuficiencia_respiratoria`, `epoc`, `asma`).
- **Nuevos modelos viables (>= 20 pacientes positivos únicos y etiqueta confiable) encontrados:** **0** de 10 solicitados.
- **Carpetas nuevas generadas en `app/modelos_bayesianos/`:** Ninguna (0 enfermedades nuevas cumplen el umbral mínimo; no se generaron modelos falsos ni `.pkl` vacíos).

## 3. Ranking completo y clasificación de enfermedades analizadas

| Ranking | Enfermedad | CIE-10 | Registros positivos | Pacientes positivos únicos | Pacientes negativos únicos | Variables útiles | Datos faltantes | Viabilidad | Estado |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | Neumonía | No en CSV (ref: J12, J13, J14, J15, J16, J18) | 33 | 24 | 40 | 7 | 4.70% | 69.50 | CANDIDATO |
| 2 | Insuficiencia respiratoria | No en CSV (ref: J96) | 26 | 21 | 43 | 7 | 4.57% | 66.90 | CANDIDATO |
| 3 | EPOC | No en CSV (ref: J44) | 14 | 7 | 57 | 6 | 16.67% | 50.16 | CANDIDATO |
| 4 | Asma | No en CSV (ref: J45) | 13 | 7 | 57 | 5 | 20.00% | 48.84 | CANDIDATO |
| 5 | Embolia pulmonar | No en CSV (ref: I26) | 0 | 0 | 64 | 9 | 13.46% | 23.99 | DATOS_INSUFICIENTES |
| 6 | Paro respiratorio | No en CSV (ref: R09.2) | 0 | 0 | 64 | 8 | 15.15% | 23.86 | DATOS_INSUFICIENTES |
| 7 | COVID-19 | No en CSV (ref: U07.1, U07.2) | 0 | 0 | 64 | 10 | 19.59% | 23.53 | DATOS_INSUFICIENTES |
| 8 | Laringitis aguda | No en CSV (ref: J04) | 0 | 0 | 64 | 8 | 23.14% | 23.26 | DATOS_INSUFICIENTES |
| 9 | Influenza | No en CSV (ref: J09, J10, J11) | 0 | 0 | 64 | 10 | 27.07% | 22.97 | DATOS_INSUFICIENTES |
| 10 | Síndrome de dificultad respiratoria aguda | No en CSV (ref: J80) | 0 | 0 | 64 | 10 | 28.87% | 22.83 | DATOS_INSUFICIENTES |
| 11 | Derrame pleural | No en CSV (ref: J90, J91) | 0 | 0 | 64 | 9 | 29.78% | 22.77 | DATOS_INSUFICIENTES |
| 12 | Bronquitis aguda | No en CSV (ref: J20) | 0 | 0 | 64 | 11 | 31.37% | 22.65 | DATOS_INSUFICIENTES |
| 13 | Cáncer de pulmón | No en CSV (ref: C34) | 0 | 0 | 64 | 8 | 32.32% | 22.58 | DATOS_INSUFICIENTES |
| 14 | Bronquiectasias | No en CSV (ref: J47) | 0 | 0 | 64 | 10 | 33.33% | 22.50 | DATOS_INSUFICIENTES |
| 15 | Tuberculosis pulmonar | No en CSV (ref: A15, A16) | 0 | 0 | 64 | 10 | 33.47% | 22.49 | DATOS_INSUFICIENTES |
| 16 | Fibrosis pulmonar | No en CSV (ref: J84) | 0 | 0 | 64 | 9 | 38.04% | 22.15 | DATOS_INSUFICIENTES |

## 4. Selección, reemplazos realizados y enfermedades rechazadas
- **Nuevos modelos seleccionados como viables:** 0
- **Reemplazos aplicados:** No fue posible completar reemplazos hacia nuevos modelos entrenables porque ninguna enfermedad respiratoria adicional disponible en el dataset alcanza el umbral mínimo de 20 pacientes positivos únicos.
- **Motivos de rechazo para enfermedades no viables:**
  - **Embolia pulmonar (`embolia_pulmonar`):** NO ENTRENABLE — No existe columna diagnóstica confirmada ni códigos CIE-10 para esta enfermedad en el dataset procesado. Señales exploratorias no diagnósticas: 2 pac. mencionados en texto libre 'chiefcomplaint' (motivo no confirmado al alta).
  - **Paro respiratorio (`paro_respiratorio`):** NO ENTRENABLE — No existe columna diagnóstica confirmada ni códigos CIE-10 para esta enfermedad en el dataset procesado. Señales exploratorias no diagnósticas: 1 pac. mencionados en texto libre 'chiefcomplaint' (motivo no confirmado al alta).
  - **COVID-19 (`covid_19`):** NO ENTRENABLE — No existe columna diagnóstica confirmada ni códigos CIE-10 para esta enfermedad en el dataset procesado.
  - **Laringitis aguda (`laringitis_aguda`):** NO ENTRENABLE — No existe columna diagnóstica confirmada ni códigos CIE-10 para esta enfermedad en el dataset procesado. Señales exploratorias no diagnósticas: 1 pac. mencionados en texto libre 'chiefcomplaint' (motivo no confirmado al alta).
  - **Influenza (`influenza`):** NO ENTRENABLE — No existe columna diagnóstica confirmada ni códigos CIE-10 para esta enfermedad en el dataset procesado. Señales exploratorias no diagnósticas: 1 pac. mencionados en texto libre 'chiefcomplaint' (motivo no confirmado al alta).
  - **Síndrome de dificultad respiratoria aguda (`sdra`):** NO ENTRENABLE — No existe columna diagnóstica confirmada ni códigos CIE-10 para esta enfermedad en el dataset procesado.
  - **Derrame pleural (`derrame_pleural`):** NO ENTRENABLE — No existe columna diagnóstica confirmada ni códigos CIE-10 para esta enfermedad en el dataset procesado.
  - **Bronquitis aguda (`bronquitis_aguda`):** NO ENTRENABLE — No existe columna diagnóstica confirmada ni códigos CIE-10 para esta enfermedad en el dataset procesado. Señales exploratorias no diagnósticas: 3 pac. con antecedente previo 'ant_bronquitis_bronquiolitis'.
  - **Cáncer de pulmón (`cancer_pulmon`):** NO ENTRENABLE — No existe columna diagnóstica confirmada ni códigos CIE-10 para esta enfermedad en el dataset procesado.
  - **Bronquiectasias (`bronquiectasias`):** NO ENTRENABLE — No existe columna diagnóstica confirmada ni códigos CIE-10 para esta enfermedad en el dataset procesado.
  - **Tuberculosis pulmonar (`tuberculosis_pulmonar`):** NO ENTRENABLE — No existe columna diagnóstica confirmada ni códigos CIE-10 para esta enfermedad en el dataset procesado.
  - **Fibrosis pulmonar (`fibrosis_pulmonar`):** NO ENTRENABLE — No existe columna diagnóstica confirmada ni códigos CIE-10 para esta enfermedad en el dataset procesado.

## 5. Control de fuga de información
Para todos los modelos evaluados se excluyen sistemáticamente como predictores:
- La variable objetivo directa (`dx_<enfermedad>`) y variables derivadas (`momento: cierre_diagnostico`).
- Las demás columnas diagnósticas concurrentes (`dx_*`, códigos CIE-10 y diagnósticos de egreso) para impedir fuga de co-diagnósticos al alta.
- Identificadores administrativos (`caso_id`, `subject_id`, `stay_id`, `hadm_id`).
- El campo de texto libre `chiefcomplaint` por contener 182 valores únicos y acrónimos diagnósticos literales (p. ej. `PE`, `ILI`, `LARYNGITIS`), manteniéndose únicamente los síntomas discretizados (`tos_cat`, `disnea_cat`, `fiebre_cat`, `dolor_toracico_cat`, `hipoxia_motivo_cat`).
- `cantidad_esputo` por presentar `94.14%` de valores `DESCONOCIDO` en el dataset actual.

## 6. Datos necesarios para alcanzar 10 nuevos modelos y siguiente paso recomendado
1. **Causa raíz cuantitativa:** El archivo `app/datasets/procesados/prosys_dataset_final_v1.csv` deriva de MIMIC-IV Demo / MIMIC-IV-ED Demo con solo **64 pacientes únicos** y únicamente 4 etiquetas diagnósticas (`dx_neumonia`, `dx_insuficiencia_respiratoria`, `dx_epoc`, `dx_asma`), sin columna de códigos CIE-10 completos de hospitalización (`diagnoses_icd`) para generar las 10 nuevas variables objetivo.
2. **Qué datos faltan para alcanzar los 10 nuevos modelos:** Reincorporar desde la fuente original (MIMIC-IV completo u otra cohorte hospitalaria autorizada) la tabla de diagnósticos codificados en CIE-10 (`diagnoses_icd` + `d_icd_diagnoses`) vinculada por `subject_id`/`hadm_id` asegurando **al menos 20 (idealmente >= 40–100) pacientes positivos únicos por enfermedad**, y re-ejecutar el generador configurable de etiquetas y la auditoría (`python -m app.models.audit_models`).
3. **Siguiente paso:** Con la arquitectura reutilizable (`PipelineModeloBayesianoConfigurado`) lista, en cuanto se cuente con el dataset extendido con códigos CIE-10 por episodio y `>= 20` pacientes positivos únicos por patología, volver a ejecutar la Fase 1 para poblar las 10 carpetas y continuar con el entrenamiento y validación por paciente en Fase 2.

## 7. Limitaciones reales de los datos actuales
- Varios pacientes presentan múltiples visitas (`hasta 23 stay_id para un mismo subject_id`), lo que exige obligatoriamente validación por `subject_id` mediante `GroupShuffleSplit`.
- Elevada proporción de `DESCONOCIDO` en variables de primeras 24 h UCI (`cantidad_esputo`: 94.14%, `tabaquismo`: 85.14%, `esfuerzo_respiratorio`: 83.78%, `patron_respiratorio`: 83.78%, `disnea_cat`: 78.83%, `tipo_tos`: 74.77%, `tos_cat`: 73.42%).
- Todos los modelos existentes permanecen en estado `CANDIDATO` sin alteraciones; ningún modelo nuevo ha sido activado ni entrenado con datos ficticios.
