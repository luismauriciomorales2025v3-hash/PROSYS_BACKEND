-- ============================================================================
-- Migración 005: Índices de alto rendimiento para concurrencia y consultas
-- clínicas en ProSys (Login, Consultas, Historial, Clustering y Auditoría).
-- Características: aditiva, idempotente (IF NOT EXISTS) y no destructiva.
-- ============================================================================

BEGIN;

-- 1. Acelerar Login (POST /auth/login) y validación de correos registrados
CREATE INDEX IF NOT EXISTS ix_usuario_email_lower
    ON public.usuario (LOWER(email));

CREATE INDEX IF NOT EXISTS ix_usuario_estado
    ON public.usuario (estado);

-- 2. Acelerar carga de detalle de consulta (GET /consultas/{id}) y clustering
CREATE INDEX IF NOT EXISTS ix_detalle_consulta_id_consulta
    ON public.detalle_consulta (id_consulta);

-- 3. Acelerar obtención de última consulta por paciente (GET /pacientes/)
--    y particiones por paciente en clustering
CREATE INDEX IF NOT EXISTS ix_consulta_paciente_fecha_desc
    ON public.consulta (id_paciente, fecha_hora DESC, id_consulta DESC);

-- 4. Acelerar listado de historial clínico por especialista ordenado por fecha
--    (GET /consultas)
CREATE INDEX IF NOT EXISTS ix_consulta_especialista_fecha_desc
    ON public.consulta (id_especialista, fecha_hora DESC, id_consulta DESC);

-- 5. Acelerar consultas de clustering K-Medoids (paciente_cluster y cluster_perfil)
CREATE INDEX IF NOT EXISTS ix_paciente_cluster_id_cluster_paciente
    ON public.paciente_cluster (id_cluster, id_paciente);

CREATE INDEX IF NOT EXISTS ix_paciente_cluster_id_paciente_asignacion_desc
    ON public.paciente_cluster (id_paciente, id_asignacion DESC);

CREATE INDEX IF NOT EXISTS ix_cluster_perfil_fecha_actualizacion
    ON public.cluster_perfil (fecha_actualizacion DESC);

-- 6. Acelerar búsqueda de signos vitales y antecedentes por paciente
CREATE INDEX IF NOT EXISTS ix_signos_vitales_id_paciente
    ON public.signos_vitales (id_paciente);

CREATE INDEX IF NOT EXISTS ix_paciente_antecedente_id_paciente
    ON public.paciente_antecedente (id_paciente);

-- 7. Acelerar listado y filtros de auditoría administrativa (GET /admin/auditoria)
CREATE INDEX IF NOT EXISTS ix_auditoria_fecha_desc
    ON public.auditoria (fecha DESC, id_auditoria DESC);

COMMIT;
