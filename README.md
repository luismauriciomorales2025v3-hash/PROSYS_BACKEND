# ProSys Backend — Sistema Experto Respiratorio

API REST desarrollada con **FastAPI**, **SQLAlchemy**, **PostgreSQL (Supabase)**, **pgmpy** y **scikit-learn** para el sistema experto de apoyo al análisis respiratorio **ProSys**.

> **Aviso académico y clínico:** Este repositorio es una versión limpia para portafolio de un **proyecto académico desarrollado en equipo en la Universidad Nacional José Faustino Sánchez Carrión (UNJFSC)** con fines **educativos y demostrativos**. Los modelos probabilísticos operan en estado `CANDIDATO`, **no constituyen diagnóstico médico** ni reemplazan la evaluación de un profesional de la salud.

<!-- TODO: Agregar enlace al repositorio público del Frontend (PROSYS_FRONTEND) -->
- **Frontend asociado:** `<!-- TODO: https://github.com/<usuario>/PROSYS_FRONTEND -->`

---

## Arquitectura y stack tecnológico

- **Framework API:** FastAPI + Uvicorn + Pydantic v2
- **Base de datos y ORM:** PostgreSQL (Supabase) + SQLAlchemy 2.0 (`psycopg2-binary`)
- **Autenticación y seguridad:** JWT (`PyJWT`, HS256, expiración 60 min) + hashing `bcrypt` con rehash progresivo en segundo plano + control de acceso basado en roles (`admin`, `especialista`, `estudiante`)
- **Inferencia probabilística:** Redes Bayesianas con `pgmpy` (4 modelos clínicos base en `app/modelos_bayesianos/` + 12 modelos sintéticos experimentales en `app/modelos_bayesianos_sinteticos/`)
- **Clustering de pacientes:** K-Medoids con distancia de Gower (`scikit-learn` / `numpy` / `pandas`) con persistencia en PostgreSQL
- **Pruebas:** `pytest` y `unittest` (sobre SQLite en memoria para aislamiento)
- **Despliegue:** Render (`render.yaml`, Python `3.14.7`) + GitHub Actions (keep-alive a `/health`)

---

## Funcionalidades principales

- **Autenticación y RBAC:** registro público de especialistas en estado `pendiente`, aprobación/rechazo por administrador, gestión granular de roles (`admin`, `especialista`, `estudiante`) y cambio/restablecimiento de contraseña con auditoría (`auditoria.detalle`, nunca almacena contraseñas).
- **Gestión clínica y consultas:** CRUD de pacientes, registro de signos vitales, síntomas (tri-estado), antecedentes respiratorios y almacenamiento de conclusiones clínicas e inferencias.
- **Motor bayesiano multi-etiqueta:** evaluación independiente de patologías respiratorias (neumonía, insuficiencia respiratoria, EPOC y asma) más catálogo administrativo e inspección de grafos/CPDs.
- **Clustering no supervisado persistente:** segmentación K-Medoids con distancia de Gower y reentrenamiento administrativo.
- **Observabilidad y seguridad:** endpoint `/health` público, CORS configurable con caché de 24 h y endpoint de diagnóstico `/test-db` **deshabilitado fuera de desarrollo** (solo activo si `APP_ENV` es `dev`, `development` o `local`).

---

## Estructura del proyecto

```text
PROSYS_BACKEND/
├── .github/workflows/          # Keep-alive del endpoint /health en Render
├── app/
│   ├── core/                   # Seguridad JWT/bcrypt y dependencias RBAC
│   ├── modelos_bayesianos/     # 4 modelos clínicos base (CANDIDATO) + catálogo CIE-10
│   ├── modelos_bayesianos_sinteticos/ # 12 modelos sintéticos experimentales
│   ├── models/                 # Modelos ORM SQLAlchemy + utilidades CLI de auditoría/cohortes
│   ├── routers/                # Endpoints FastAPI (auth, admin, pacientes, consulta, diagnostico, clusters...)
│   ├── schemas/                # Esquemas Pydantic de entrada/salida
│   ├── services/               # Inferencia bayesiana, clustering K-Medoids y pipelines ML
│   ├── database.py             # Motor SQLAlchemy y pooling para Supabase
│   └── main.py                 # Punto de entrada FastAPI, CORS y routers
├── data/mimic/                 # Solo README (datos restringidos estrictamente ignorados)
├── migrations/                 # Migraciones SQL aditivas e idempotentes (001–005)
├── reports/                    # Reportes técnicos agregados sin PII
├── scripts/                    # Generador y SQL de 84 casos 100% sintéticos
├── tests/                      # Suite de pruebas automatizadas
├── .env.example                # Plantilla limpia de variables de entorno
├── render.yaml                 # Configuración declarativa de despliegue en Render
└── requirements.txt            # Dependencias Python fijadas
```

---

## Instalación y ejecución local

### 1. Requisitos previos
- Python `3.14.x` (ver `.python-version`)
- PostgreSQL (local o Supabase) para ejecución completa, o SQLite para pruebas unitarias y generación de SQL sintético.

### 2. Configurar entorno virtual y dependencias

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Configurar variables de entorno

Copia `.env.example` a `.env` y completa tus credenciales reales (**nunca** subas `.env` al repositorio):

```powershell
Copy-Item .env.example .env
```

Variables principales:
- `DATABASE_URL`: cadena de conexión PostgreSQL (`postgresql://usuario:contrasena@host:puerto/base`).
- `SECRET_KEY`: clave secreta aleatoria robusta para firmar tokens JWT (obligatoria; la app no inicia sin ella).
- `FRONTEND_URL`: origen permitido adicional para CORS (ej. `https://tu-frontend.pages.dev`).
- `APP_ENV` *(opcional)*: definir como `dev`, `development` o `local` solo si deseas habilitar `/test-db`.
- `DB_POOL_SIZE`, `DB_MAX_OVERFLOW`, `DB_POOL_TIMEOUT`, `DB_POOL_RECYCLE`, `SUPABASE_USE_TRANSACTION_POOLER` *(opcionales)*.

### 4. Aplicar migraciones SQL (orden recomendado)

Ejecuta en PostgreSQL / Supabase SQL Editor los scripts idempotentes en `migrations/`:
1. `001_persistencia_clinica_completa.sql`
2. `002_auditoria_roles_administrativos.sql`
3. `003_modelo_clustering_persistente.sql`
4. `004_ids_clustering_identity.sql`
5. `005_indices_rendimiento_concurrencia.sql`

### 5. Levantar el servidor

```powershell
uvicorn app.main:app --reload
```

- Documentación interactiva Swagger: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

---

## Datos sintéticos y privacidad de datos clínicos

Para proteger la privacidad y evitar riesgos de licenciamiento de fuentes clínicas externas:

- Los datasets procesados (`prosys_dataset_final_v1.csv`, `prosys_dataset_final_v1.xlsx`, `prosys_cohorte_respiratoria_v2.csv`) y cualquier fuente restringida (MIMIC-IV / SUSALUD) **no se incluyen** en este repositorio y están excluidos en `.gitignore`.
- Se incluye un generador reproducible de **84 pacientes y consultas 100% ficticios** para probar el flujo clínico, el historial y el clustering (`scripts/generar_lote_sintetico.py` y `scripts/lote_84_prosys.sql`), vinculados a una cuenta genérica configurable **Especialista Demo** (`id_especialista=1`, `id_usuario=1`). Consulta [scripts/README_lote_84.md](scripts/README_lote_84.md) para las instrucciones paso a paso.

Regenerar el lote sintético en local sin necesitar credenciales reales:

```powershell
$env:DATABASE_URL = 'sqlite://'
$env:SECRET_KEY = 'clave-local-solo-generacion'
python -m scripts.generar_lote_sintetico
```

---

## Despliegue

El archivo `render.yaml` define el servicio web en Render (`uvicorn app.main:app --host 0.0.0.0 --port $PORT --timeout-keep-alive 30`). Las variables sensibles (`DATABASE_URL`, `SECRET_KEY`) están declaradas con `sync: false` para configurarse únicamente en el panel del proveedor.

El workflow `.github/workflows/keep-render-awake.yml` realiza pings periódicos exclusivamente al endpoint público `/health` para evitar hibernación en el plan gratuito.

---

## Pruebas automatizadas

```powershell
python -m pytest -v
```

Las pruebas que validan la integridad del dataset base `prosys_dataset_final_v1.csv` se omiten automáticamente (`skipped`) cuando el archivo no existe en disco, y las verificaciones sobre datasets locales ignorados por Git (MIMIC, SUSALUD y cohortes sintéticas) solo se exigen si dichas carpetas están presentes localmente, por lo que la suite completa se ejecuta en verde al clonar este repositorio.

---

## Mi participación

<!-- TODO: Completa esta sección con tu rol y contribuciones específicas dentro del equipo -->
- **Rol:** `[Completa tu rol, ej. Desarrollador Backend / Arquitectura API / Despliegue]`
- **Aportes clave:**
  - `[Ej. Diseño y optimización de endpoints FastAPI, pooling SQLAlchemy y autenticación JWT/bcrypt]`
  - `[Ej. Integración de modelos probabilísticos bayesianos y despliegue en Render]`
  - `[Ej. Pruebas automatizadas, migraciones SQL y seguridad]`
