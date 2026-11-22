import argparse
import sys
from pathlib import Path

from app.services.arquitectura_modelos_bayesianos import (
    RUTA_CATALOGO_PREDETERMINADO,
    RUTA_DATASET_PREDETERMINADA,
    RUTA_MODELOS_PREDETERMINADA,
)
from app.services.integracion_datos_clinicos import (
    RUTA_DATASET_V2_PREDETERMINADA,
    RUTA_REPORTES_FASE2_PREDETERMINADA,
    ejecutar_integracion_fase2,
)


def build_parser() -> argparse.ArgumentParser:
    """Construye el parser CLI de integración diagnóstica CIE-10 (Fase 2)."""
    parser = argparse.ArgumentParser(
        prog="python -m app.models.build_cie10_dataset",
        description=(
            "Integra diagnósticos CIE-10 reales desde MIMIC-IV, MIMIC-IV-ED o exportación "
            "hospitalaria autorizada sobre prosys_dataset_final_v1.csv sin sobrescribir v1."
        ),
    )
    parser.add_argument(
        "--base-dataset",
        type=Path,
        default=RUTA_DATASET_PREDETERMINADA,
        help="Dataset base procesado v1.",
    )
    parser.add_argument(
        "--diagnoses",
        type=Path,
        default=Path("data/mimic/hosp/diagnoses_icd.csv.gz"),
        help="Archivo de diagnósticos CIE-10 (diagnoses_icd.csv[.gz] o exportación equivalente).",
    )
    parser.add_argument(
        "--dictionary",
        type=Path,
        default=Path("data/mimic/hosp/d_icd_diagnoses.csv.gz"),
        help="Diccionario opcional de descripciones CIE (d_icd_diagnoses.csv[.gz]).",
    )
    parser.add_argument(
        "--patients",
        type=Path,
        default=Path("data/mimic/hosp/patients.csv.gz"),
        help="Tabla opcional patients de MIMIC-IV.",
    )
    parser.add_argument(
        "--admissions",
        type=Path,
        default=Path("data/mimic/hosp/admissions.csv.gz"),
        help="Tabla opcional admissions para verificar cobertura y admisiones.",
    )
    parser.add_argument(
        "--edstays",
        type=Path,
        default=Path("data/mimic/ed/edstays.csv.gz"),
        help="Tabla opcional edstays para mapear stay_id -> hadm_id en urgencias.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RUTA_DATASET_V2_PREDETERMINADA,
        help="Ruta de salida para el nuevo dataset versionado v2 (.csv + .xlsx + _manifest.json).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=RUTA_REPORTES_FASE2_PREDETERMINADA,
        help="Directorio de informes de Fase 2 (sin sobrescribir Fase 1).",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=RUTA_CATALOGO_PREDETERMINADO,
        help="Catálogo JSON versionado de enfermedades respiratorias.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=RUTA_MODELOS_PREDETERMINADA,
        help="Directorio de modelos bayesianos (solo crea configuraciones nuevas viables, sin .pkl).",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=50000,
        help="Tamaño de bloque para lectura por chunks de archivos grandes.",
    )
    parser.add_argument(
        "--min-positive-patients",
        type=int,
        default=20,
        help="Mínimo de pacientes positivos únicos para considerar viable un modelo.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Máximo de nuevos modelos viables a seleccionar.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla determinista.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Permite sobrescribir salidas de Fase 2 existentes (nunca sobrescribe v1 ni los 4 modelos).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    print("=== INTEGRACIÓN CLÍNICA CIE-10 — FASE 2 ===")
    print(f"Dataset base     : {args.base_dataset}")
    print(f"Diagnósticos     : {args.diagnoses}")
    print(f"Diccionario      : {args.dictionary}")
    print(f"Admisiones       : {args.admissions}")
    print(f"ED stays         : {args.edstays}")
    print(f"Salida v2        : {args.output}")
    print(f"Directorio rep.  : {args.reports_dir}")
    print(f"Semilla / Top-N  : seed={args.seed}, min_pos={args.min_positive_patients}, top_n={args.top_n}")

    try:
        resultado = ejecutar_integracion_fase2(
            base_dataset_path=args.base_dataset,
            diagnoses_path=args.diagnoses,
            dictionary_path=args.dictionary,
            patients_path=args.patients,
            admissions_path=args.admissions,
            edstays_path=args.edstays,
            output_path=args.output,
            reports_dir=args.reports_dir,
            catalogo_path=args.catalog,
            models_dir=args.models_dir,
            chunksize=args.chunksize,
            min_positive_patients=args.min_positive_patients,
            top_n=args.top_n,
            seed=args.seed,
            force=args.force,
            comando_usado=" ".join(["python -m app.models.build_cie10_dataset", *(argv or sys.argv[1:])]),
        )
    except (FileNotFoundError, FileExistsError, ValueError) as err:
        print(f"\n[ERROR] {err}", file=sys.stderr)
        return 1

    if resultado["estado_general"] == "BLOQUEADO_POR_FUENTE":
        print("\n[ESTADO GENERAL: BLOQUEADO_POR_FUENTE]")
        print("No se encontraron las fuentes diagnósticas CIE-10 requeridas; no se generó dataset v2 falso.")
        print("Archivos faltantes / requeridos:")
        for item in resultado["inspeccion_fuentes"]["fuentes_faltantes"]:
            req = "OBLIGATORIO" if item["obligatorio"] else "Opcional"
            cols = ", ".join(item["columnas_requeridas"])
            print(f"  - [{req}] {item['rol']}: ubicar en '{item['ruta_esperada']}' (columnas: {cols})")
        print(f"\nInformes de diagnóstico generados en: {args.reports_dir}")
        for rep in resultado["archivos_reportes"]:
            print(f"  - {rep}")
        print(
            "\nComando para ejecutar cuando coloque los archivos autorizados (PowerShell):\n"
            "  .\\venv\\Scripts\\python.exe -m app.models.build_cie10_dataset `\n"
            f"    --base-dataset {args.base_dataset} `\n"
            f"    --diagnoses {args.diagnoses} `\n"
            f"    --dictionary {args.dictionary} `\n"
            f"    --patients {args.patients} `\n"
            f"    --admissions {args.admissions} `\n"
            f"    --edstays {args.edstays} `\n"
            f"    --output {args.output} `\n"
            f"    --reports-dir {args.reports_dir} `\n"
            f"    --catalog {args.catalog} `\n"
            f"    --min-positive-patients {args.min_positive_patients} `\n"
            f"    --top-n {args.top_n} `\n"
            f"    --seed {args.seed} `\n"
            "    --force"
        )
        return 2

    resumen_join = resultado["resumen_join"]
    aud = resultado["auditoria"]
    print("\n[ESTADO GENERAL: COMPLETADO_CON_DATOS_REALES]")
    print(f"Dataset v2: {resultado['salidas_v2']['ruta_csv']} (SHA-256: {resultado['salidas_v2']['sha256_csv']})")
    print(f"Manifiesto: {resultado['ruta_manifiesto']}")
    print(
        f"Cobertura visitas: {resumen_join['porcentaje_cobertura_visitas']}% | "
        f"Pacientes coincidentes: {resumen_join['pacientes_coincidentes']}/{resumen_join['pacientes_base_unicos']}"
    )
    print(f"Modelos nuevos seleccionados: {[s['modelo_id'] for s in aud['seleccionados']]}")
    print(f"Carpetas de configuración creadas: {aud['carpetas_creadas']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
