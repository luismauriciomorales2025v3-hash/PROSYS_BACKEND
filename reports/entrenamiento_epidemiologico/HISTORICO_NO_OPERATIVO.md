# Estado documental: HISTORICO_NO_OPERATIVO

- **Estado:** `HISTORICO_NO_OPERATIVO`
- **Vigencia:** Registro histórico de entrenamiento y comparación epidemiológica SUSALUD 2025.
- **Reemplazo actual:** Las carpetas anteriores `app/modelos_bayesianos_epidemiologicos/` y `app/modelos_bayesianos_experimentales/` fueron retiradas. Sus sucesores vigentes son los 12 modelos sintéticos `EXPERIMENTAL_EN_MEJORA` en `app/modelos_bayesianos_sinteticos/`.
- **Endpoints heredados:** `/epidemiologia/*` responde `HTTP 410 Gone` (`HISTORICO_NO_OPERATIVO`).
