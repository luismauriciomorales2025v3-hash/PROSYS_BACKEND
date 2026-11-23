> **ESTADO: HISTORICO_NO_OPERATIVO** — Informe histórico de entrenamiento epidemiológico SUSALUD 2025. Las versiones anteriores de modelos epidemiológicos y experimentales fueron retiradas y reemplazadas por los 12 modelos sintéticos EXPERIMENTAL_EN_MEJORA.

# Informe de Entrenamiento y Evaluación Epidemiológica SUSALUD 2025

- **Fecha UTC:** 2026-11-22T19:12:25.407206+00:00
- **Cohorte:** `1,861,775` prestaciones / `728,386` pacientes únicos (SHA-256: `5e7cd0e8116038722bbd86ce60e9cab26757ff14cdb8c2f09b1f80aabc7a4aba`)
- **Partición por paciente (`seed=42`):** Train `509,871` | Val `109,257` | Test `109,258` (intersecciones = `0`)
- **Modelos aprobados (`OPERATIVO_EPIDEMIOLOGICO`):** ['bronquitis_aguda', 'laringitis_aguda', 'covid_19', 'cancer_pulmon']
- **Modelos limitados (`EXPERIMENTAL_LIMITADO`):** ['fibrosis_pulmonar', 'influenza', 'bronquiectasias', 'tuberculosis_pulmonar', 'derrame_pleural']
- **Modelos bloqueados (`DATOS_POSITIVOS_INSUFICIENTES`):** ['embolia_pulmonar', 'sdra']
- **Solo diseño conceptual sin PKL (`DEMOSTRACION_SINTETICA`):** `['paro_respiratorio']`
- **Regresión de 4 modelos clínicos v1:** `regresion_aprobada=True` (`max_abs_diff=0.0`)

## Comparación principal sobre partición Test real
| Modelo | Estado | Estructura | Estimador | Desbalance | Pos. Test | PR-AUC | ROC-AUC | Brier | ECE |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| `bronquitis_aguda` | `OPERATIVO_EPIDEMIOLOGICO` | `tan` | `bdeu_ess10` | `submuestreo_controlado` | 2362 | 0.041859 | 0.65511 | 0.020972 | 0.000069 |
| `laringitis_aguda` | `OPERATIVO_EPIDEMIOLOGICO` | `tan` | `bdeu_ess10` | `ponderacion_clases` | 1470 | 0.025345 | 0.664384 | 0.013204 | 0.000058 |
| `covid_19` | `OPERATIVO_EPIDEMIOLOGICO` | `tan` | `bdeu_ess100` | `submuestreo_controlado` | 223 | 0.012329 | 0.652388 | 0.002027 | 0.000113 |
| `fibrosis_pulmonar` | `EXPERIMENTAL_LIMITADO` | `tan` | `bdeu_ess10` | `ponderacion_clases` | 140 | 0.009881 | 0.836602 | 0.001274 | 0.000016 |
| `cancer_pulmon` | `OPERATIVO_EPIDEMIOLOGICO` | `naive_bayes` | `bdeu_ess100` | `ponderacion_clases` | 84 | 0.003895 | 0.838486 | 0.000767 | 0.000026 |
| `influenza` | `EXPERIMENTAL_LIMITADO` | `naive_bayes` | `bdeu_ess10` | `ponderacion_clases` | 81 | 0.000904 | 0.584746 | 0.000741 | 0.000001 |
| `bronquiectasias` | `EXPERIMENTAL_LIMITADO` | `naive_bayes` | `bdeu_ess10` | `submuestreo_controlado` | 68 | 0.002768 | 0.823099 | 0.000621 | 0.000008 |
| `tuberculosis_pulmonar` | `EXPERIMENTAL_LIMITADO` | `estructura_restringida` | `bdeu_ess100` | `submuestreo_controlado` | 39 | 0.000438 | 0.554209 | 0.000357 | 0.000072 |
| `derrame_pleural` | `EXPERIMENTAL_LIMITADO` | `naive_bayes` | `bdeu_ess10` | `ponderacion_clases` | 20 | 0.000963 | 0.797436 | 0.000183 | 0.000002 |
| `embolia_pulmonar` | `DATOS_POSITIVOS_INSUFICIENTES` | `tan` | `bdeu_ess10` | `ponderacion_clases` | 11 | 0.001057 | 0.880273 | 0.000101 | 0.000007 |
| `sdra` | `DATOS_POSITIVOS_INSUFICIENTES` | `tan` | `bdeu_ess10` | `submuestreo_controlado` | 6 | 0.000160 | 0.653718 | 0.000057 | 0.000180 |
