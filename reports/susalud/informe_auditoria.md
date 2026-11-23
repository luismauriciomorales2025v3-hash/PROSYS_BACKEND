> **ESTADO: HISTORICO_NO_OPERATIVO** — Informe histórico de investigación SUSALUD 2025. Los artefactos operativos anteriores fueron retirados y reemplazados por los 12 modelos sintéticos EXPERIMENTAL_EN_MEJORA en `app/modelos_bayesianos_sinteticos/`.

# Informe de Auditoría Epidemiológica SUSALUD 2025 (Sep–Dic)

- **Fecha UTC:** 2026-11-22T18:39:38.492054+00:00
- **Prestaciones totales:** 1,861,775 | **Pacientes anonimizados únicos:** 728,386
- **Archivo canónico generado:** `app/datasets/procesados/susalud/cohorte_susalud_2025_sep_dic.csv.gz` (SHA-256: `5e7cd0e8116038722bbd86ce60e9cab26757ff14cdb8c2f09b1f80aabc7a4aba`)
- **Entrenamiento ejecutado:** No (`0` PKL nuevos; 4 modelos clínicos v1 intactos).

## Conteos por candidato
| Modelo | Grupo | Regla CIE-10 | Prestaciones (+) | Pacientes únicos (+) | Prev. paciente | Viabilidad |
|---|---|---|---:|---:|---:|---|
| `bronquitis_aguda` | EPIDEMIOLOGICO_PREVISTO | Prefijo CIE-10 J20 | 17,723 | 15,797 | 2.1688% | `APTO_EPIDEMIOLOGICO` |
| `laringitis_aguda` | EPIDEMIOLOGICO_PREVISTO | Prefijo CIE-10 J04 | 10,575 | 9,796 | 1.3449% | `APTO_EPIDEMIOLOGICO` |
| `covid_19` | EPIDEMIOLOGICO_PREVISTO | Exactos/prefijos U07.1, U07.2 y J12.82 (excluye U07.0) | 1,717 | 1,496 | 0.2054% | `APTO_EPIDEMIOLOGICO` |
| `fibrosis_pulmonar` | EPIDEMIOLOGICO_PREVISTO | Prefijos específicos J84.1, J84.8, J84.9 (excluye J84 completo / J84.0) | 1,277 | 916 | 0.1258% | `APTO_EPIDEMIOLOGICO` |
| `cancer_pulmon` | EPIDEMIOLOGICO_PREVISTO | Prefijo CIE-10 C34 | 2,331 | 549 | 0.0754% | `APTO_EPIDEMIOLOGICO` |
| `influenza` | EXPERIMENTAL | Prefijos CIE-10 J09, J10, J11 | 594 | 539 | 0.0740% | `APTO_EPIDEMIOLOGICO` |
| `bronquiectasias` | EXPERIMENTAL | Prefijo CIE-10 J47 | 579 | 454 | 0.0623% | `EXPERIMENTAL_LIMITADO` |
| `tuberculosis_pulmonar` | EXPERIMENTAL | Prefijos CIE-10 A15, A16 | 329 | 259 | 0.0356% | `EXPERIMENTAL_LIMITADO` |
| `derrame_pleural` | EXPERIMENTAL | Prefijos CIE-10 J90, J91 | 196 | 135 | 0.0185% | `EXPERIMENTAL_LIMITADO` |
| `embolia_pulmonar` | EXPERIMENTAL | Prefijo CIE-10 I26 | 93 | 76 | 0.0104% | `DATOS_POSITIVOS_INSUFICIENTES` |
| `sdra` | EXPERIMENTAL | Prefijo CIE-10 J80 | 44 | 43 | 0.0059% | `DATOS_POSITIVOS_INSUFICIENTES` |
| `paro_respiratorio` | EXPERIMENTAL | Coincidencia exacta exclusiva R09.2 (no R09 completo ni R09.02) | 2 | 2 | 0.0003% | `DATOS_POSITIVOS_INSUFICIENTES` |

## Hallazgos de esquema, calidad y privacidad
- **Duplicados exactos detectados:** 0 (documentados sin eliminación silenciosa).
- **Duplicados por clave de comprobante/correlativo:** 0.
- **Deriva de esquema diciembre (TEDEF):** 39 columnas, `;`, UTF-8-BOM, sin `PERIODO_PUBLICACION` (derivado desde `VFECPRES_ATE`/respaldo de archivo), y códigos numéricos en `tipo_afiliacion`, `tipo_cobertura` y `tipo_profesional`.
- **Privacidad:** `paciente_hash`, códigos IPRESS/IAFAS y correlativos omitidos de reportes; celdas demográficas/geográficas `<5` suprimidas como `<5`.
