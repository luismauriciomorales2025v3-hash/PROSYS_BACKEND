-- ============================================================================
-- Migración 001: Persistencia clínica completa e historial en ProSys
-- Características: aditiva, idempotente y no destructiva.
-- IMPORTANTE: Revisar y ejecutar manualmente en Supabase SQL Editor.
-- ============================================================================

BEGIN;

-- 1. Ajustar tabla signos_vitales para capturar los 7 parámetros del frontend
--    y conservar precisión decimal en temperatura y saturación de oxígeno.
ALTER TABLE signos_vitales
    ADD COLUMN IF NOT EXISTS presion_sistolica INTEGER,
    ADD COLUMN IF NOT EXISTS presion_diastolica INTEGER,
    ADD COLUMN IF NOT EXISTS glucosa NUMERIC(6, 2),
    ADD COLUMN IF NOT EXISTS frecuencia_cardiaca INTEGER,
    ADD COLUMN IF NOT EXISTS id_consulta INTEGER;

ALTER TABLE signos_vitales
    ALTER COLUMN temperatura TYPE NUMERIC(4, 1) USING temperatura::NUMERIC(4, 1),
    ALTER COLUMN saturacion_o2 TYPE NUMERIC(5, 2) USING saturacion_o2::NUMERIC(5, 2);

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'fk_signos_vitales_consulta'
    ) THEN
        ALTER TABLE signos_vitales
            ADD CONSTRAINT fk_signos_vitales_consulta
            FOREIGN KEY (id_consulta)
            REFERENCES consulta (id_consulta)
            ON DELETE CASCADE;
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS ix_signos_vitales_id_consulta
    ON signos_vitales (id_consulta);

-- 2. Ampliar tabla consulta para almacenar conclusión profesional e inferencia
ALTER TABLE consulta
    ADD COLUMN IF NOT EXISTS diagnostico_principal VARCHAR(80),
    ADD COLUMN IF NOT EXISTS diagnosticos_secundarios JSONB NOT NULL DEFAULT '[]'::jsonb,
    ADD COLUMN IF NOT EXISTS concordancia VARCHAR(40),
    ADD COLUMN IF NOT EXISTS prioridad VARCHAR(30),
    ADD COLUMN IF NOT EXISTS observaciones TEXT,
    ADD COLUMN IF NOT EXISTS recomendaciones TEXT,
    ADD COLUMN IF NOT EXISTS condicion_principal_ranking VARCHAR(80),
    ADD COLUMN IF NOT EXISTS probabilidad_principal NUMERIC(6, 2),
    ADD COLUMN IF NOT EXISTS version_modelos VARCHAR(40),
    ADD COLUMN IF NOT EXISTS evidencias_modelo JSONB NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS resultado_probabilistico JSONB NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS datos_clinicos JSONB NOT NULL DEFAULT '{}'::jsonb;

ALTER TABLE consulta
    ALTER COLUMN fecha_hora TYPE TIMESTAMPTZ USING fecha_hora AT TIME ZONE 'UTC',
    ALTER COLUMN fecha_hora SET DEFAULT NOW();

CREATE INDEX IF NOT EXISTS ix_consulta_id_paciente
    ON consulta (id_paciente);

CREATE INDEX IF NOT EXISTS ix_consulta_id_especialista
    ON consulta (id_especialista);

CREATE INDEX IF NOT EXISTS ix_consulta_diagnostico_principal
    ON consulta (diagnostico_principal);

CREATE INDEX IF NOT EXISTS ix_consulta_prioridad
    ON consulta (prioridad);

-- 3. Ampliar detalle_consulta para conservar intensidad, duración y código CIE-10
ALTER TABLE detalle_consulta
    ADD COLUMN IF NOT EXISTS intensidad VARCHAR(30),
    ADD COLUMN IF NOT EXISTS duracion_dias INTEGER,
    ADD COLUMN IF NOT EXISTS codigo_cie10 VARCHAR(20),
    ADD COLUMN IF NOT EXISTS tipo_concepto VARCHAR(40),
    ADD COLUMN IF NOT EXISTS observacion TEXT;

-- 4. Ampliar paciente_antecedente para enlazar consulta, estado y metadatos
ALTER TABLE paciente_antecedente
    ADD COLUMN IF NOT EXISTS id_consulta INTEGER,
    ADD COLUMN IF NOT EXISTS estado VARCHAR(20),
    ADD COLUMN IF NOT EXISTS metadatos JSONB;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'fk_paciente_antecedente_consulta'
    ) THEN
        ALTER TABLE paciente_antecedente
            ADD CONSTRAINT fk_paciente_antecedente_consulta
            FOREIGN KEY (id_consulta)
            REFERENCES consulta (id_consulta)
            ON DELETE SET NULL;
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS ix_paciente_antecedente_id_consulta
    ON paciente_antecedente (id_consulta);

COMMIT;

-- ============================================================================
-- VERIFICACIÓN POSTERIOR (solo lectura)
-- ============================================================================
-- SELECT table_name, column_name, data_type, numeric_precision, numeric_scale
-- FROM information_schema.columns
-- WHERE table_schema = 'public'
--   AND table_name IN ('consulta', 'signos_vitales', 'detalle_consulta', 'paciente_antecedente')
-- ORDER BY table_name, ordinal_position;

-- ============================================================================
-- ROLLBACK RECOMENDADO (solo en caso de necesitar revertir columnas nuevas)
-- ============================================================================
-- BEGIN;
-- ALTER TABLE paciente_antecedente DROP CONSTRAINT IF EXISTS fk_paciente_antecedente_consulta;
-- ALTER TABLE paciente_antecedente DROP COLUMN IF EXISTS metadatos, DROP COLUMN IF EXISTS estado, DROP COLUMN IF EXISTS id_consulta;
-- ALTER TABLE detalle_consulta DROP COLUMN IF EXISTS observacion, DROP COLUMN IF EXISTS tipo_concepto, DROP COLUMN IF EXISTS codigo_cie10, DROP COLUMN IF EXISTS duracion_dias, DROP COLUMN IF EXISTS intensidad;
-- ALTER TABLE consulta DROP COLUMN IF EXISTS datos_clinicos, DROP COLUMN IF EXISTS resultado_probabilistico, DROP COLUMN IF EXISTS evidencias_modelo, DROP COLUMN IF EXISTS version_modelos, DROP COLUMN IF EXISTS probabilidad_principal, DROP COLUMN IF EXISTS condicion_principal_ranking, DROP COLUMN IF EXISTS recomendaciones, DROP COLUMN IF EXISTS observaciones, DROP COLUMN IF EXISTS prioridad, DROP COLUMN IF EXISTS concordancia, DROP COLUMN IF EXISTS diagnosticos_secundarios, DROP COLUMN IF EXISTS diagnostico_principal;
-- ALTER TABLE signos_vitales DROP CONSTRAINT IF EXISTS fk_signos_vitales_consulta;
-- ALTER TABLE signos_vitales DROP COLUMN IF EXISTS id_consulta, DROP COLUMN IF EXISTS frecuencia_cardiaca, DROP COLUMN IF EXISTS glucosa, DROP COLUMN IF EXISTS presion_diastolica, DROP COLUMN IF EXISTS presion_sistolica;
-- COMMIT;
