# Lote sintético para probar ProSys

`generar_lote_sintetico.py` produce `lote_84_prosys.sql` sin conectarse a Supabase. Incluye 84 pacientes ficticios, seis por cada una de las 14 afecciones acordadas, con nombres y apellidos verosímiles, DNI sintéticos únicos, fechas de nacimiento variadas, una consulta, signos vitales, síntomas evaluados y antecedentes respiratorios. Las conclusiones son etiquetas simuladas para probar el historial y las frecuencias del clustering; no son diagnósticos reales ni validación clínica. La inferencia guardada corresponde a los cuatro modelos clínicos principales; los diez modelos sintéticos complementarios requieren variables ampliadas y no se presentan como resultados interpretables de este lote.

La carga queda vinculada a la cuenta genérica **Especialista Demo** (`id_especialista=1`, `id_usuario=1`), valores configurables en `scripts/generar_lote_sintetico.py`. Si esos identificadores cambian en tu base de datos, hay que actualizar las constantes del generador y volver a generarlo.

## Orden de ejecución

1. En Supabase, comprobar con consultas de solo lectura que `paciente`, `consulta`, `signos_vitales`, `detalle_consulta`, `paciente_antecedente`, `cluster_perfil`, `paciente_cluster` y `cluster_modelo` están vacías. El SQL vuelve a comprobarlo y cancela toda la transacción si no lo están. También exige que exista la cuenta de **Especialista Demo** con esos identificadores.
2. Abrir `scripts/lote_84_prosys.sql`, copiar todo su contenido y ejecutarlo **una sola vez** en Supabase → SQL Editor → New query. El resultado final debe indicar 84 pacientes, 84 consultas y 84 tomas de signos. Si aparece una excepción, la transacción se revierte; revisar la causa antes de repetir.
3. Confirmar con el grupo y aplicar `migrations/004_ids_clustering_identity.sql` si `cluster_perfil.id_cluster` y `paciente_cluster.id_asignacion` todavía no generan sus claves. Sin esta migración, el entrenamiento calcula los grupos pero PostgreSQL rechaza el guardado.
4. Iniciar sesión como administrador en el backend desplegado. En `/docs`, ejecutar `POST /auth/login` con la cuenta del administrador; copiar `access_token` únicamente a **Authorize** en Swagger (no compartirlo por chat). Ejecutar `POST /clusters/reentrenar`. Este paso es obligatorio porque el SQL inserta registros directamente, sin pasar por el flujo de consultas que activa el clustering.
5. Comprobar el número de asignaciones con `SELECT count(*) FROM public.paciente_cluster;` (debe ser 84). Consultar `GET /pacientes/{id_paciente}/cluster` para un ID del lote y abrir Pacientes/Historial con la cuenta de **Especialista Demo**. El algoritmo elige entre 2 y 9 clusters; 14 etiquetas de prueba no implican 14 clusters.

Para regenerar el archivo tras cambiar los perfiles:

```powershell
$env:DATABASE_URL = 'sqlite://'
.\venv\Scripts\python.exe -m scripts.generar_lote_sintetico
```

La variable SQLite evita depender de credenciales de Supabase durante la generación. El script solo escribe el SQL local.
