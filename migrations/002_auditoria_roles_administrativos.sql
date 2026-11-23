-- Migration 002: trazabilidad de cambios de estado, roles y restablecimientos.
-- Aditiva e idempotente. Ejecutar manualmente en Supabase SQL Editor.

ALTER TABLE auditoria
    ADD COLUMN IF NOT EXISTS detalle VARCHAR(255);

COMMENT ON COLUMN auditoria.detalle IS
    'Descripción segura del cambio administrativo; nunca debe contener contraseñas ni secretos.';
