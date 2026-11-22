import argparse
import sys
from pathlib import Path

from app.services.arquitectura_modelos_bayesianos import (
    RUTA_CATALOGO_PREDETERMINADO,
    RUTA_RAIZ_BACKEND,
    _ruta_relativa_segura,
)
from app.services.constructor_cohorte_respiratoria import (
    RUTA_COHORTE_V2_PREDETERMINADA,
    RUTA_REPORTES_FASE2B_PREDETERMINADA,
    construir_cohorte_respiratoria_fase2b,
    prevalidar_cohorte_fase2b,
)


def build_parser() -> argparse.ArgumentParser:
    """Construye el parser CLI para la cohorte respiratoria ampliada (Fase 2B)."""
    parser = argparse.ArgumentParser(
        prog="python -m app.models.build_respiratory_cohort",
        description=(
            "Prevalida fuentes MIMIC-IV / MIMIC-IV-ED (--validate-only) o construye "
            "la cohorte respiratoria ampliada (prosys_cohorte_respiratoria_v2.csv) por chunks, "
            "sin modificar prosys_dataset_final_v1.csv ni entrenar ni activar modelos."
        ),
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help=(
            "Ejecuta los 15 controles de prevalidación técnica de fuentes sin construir "
            "la cohorte, sin escribir manifest definitivo ni crear archivos PKL."
        ),
    )
    parser.add_argument(
        "--patients",
        type=Path,
        default=Path("data/mimic/hosp/patients.csv.gz"),
        help="Ruta a patients.csv.gz (MIMIC-IV hosp).",
    )
    parser.add_argument(
        "--admissions",
        type=Path,
        default=Path("data/mimic/hosp/admissions.csv.gz"),
        help="Ruta a admissions.csv.gz (MIMIC-IV hosp).",
    )
    parser.add_argument(
        "--diagnoses",
        type=Path,
        default=Path("data/mimic/hosp/diagnoses_icd.csv.gz"),
        help="Ruta a diagnoses_icd.csv.gz (MIMIC-IV hosp).",
    )
    parser.add_argument(
        "--dictionary",
        type=Path,
        default=Path("data/mimic/hosp/d_icd_diagnoses.csv.gz"),
        help="Ruta opcional a d_icd_diagnoses.csv.gz (MIMIC-IV hosp).",
    )
    parser.add_argument(
        "--edstays",
        type=Path,
        default=Path("data/mimic/ed/edstays.csv.gz"),
        help="Ruta a edstays.csv.gz (MIMIC-IV-ED).",
    )
    parser.add_argument(
        "--triage",
        type=Path,
        default=Path("data/mimic/ed/triage.csv.gz"),
        help="Ruta a triage.csv.gz (MIMIC-IV-ED).",
    )
    parser.add_argument(
        "--vitalsign",
        type=Path,
        default=Path("data/mimic/ed/vitalsign.csv.gz"),
        help="Ruta opcional a vitalsign.csv.gz (MIMIC-IV-ED).",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=RUTA_CATALOGO_PREDETERMINADO,
        help="Catálogo JSON versionado de condiciones respiratorias y cardiorrespiratorias priorizadas.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RUTA_COHORTE_V2_PREDETERMINADA,
        help="Ruta de salida para la cohorte ampliada v2 (.csv + _manifest.json).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=RUTA_REPORTES_FASE2B_PREDETERMINADA,
        help="Directorio de informes de auditoría de Fase 2B.",
    )
    parser.add_argument(
        "--workspace-dir",
        type=Path,
        default=RUTA_RAIZ_BACKEND,
        help="Directorio raíz permitido para validación de rutas seguras (default: raíz del backend).",
    )
    parser.add_argument(
        "--adult-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Restringir la cohorte a pacientes adultos (>=18 años al ingreso). Default: True.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=50000,
        help="Tamaño de bloque (chunksize) para lectura incremental de tablas MIMIC-IV.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla determinista para auditoría de división preliminar por paciente.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Permite sobrescribir salidas previas de Fase 2B (nunca sobrescribe v1 ni los 4 modelos).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    print("=== CONSTRUCCIÓN DE COHORTE RESPIRATORIA AMPLIADA — FASE 2B ===")
    print(f"modo          : {'VALIDATE-ONLY' if args.validate_only else 'CONSTRUCCIÓN'}")
    print(f"patients      : {_ruta_relativa_segura(args.patients)}")
    print(f"admissions    : {_ruta_relativa_segura(args.admissions)}")
    print(f"diagnoses     : {_ruta_relativa_segura(args.diagnoses)}")
    print(f"dictionary    : {_ruta_relativa_segura(args.dictionary)}")
    print(f"edstays       : {_ruta_relativa_segura(args.edstays)}")
    print(f"triage        : {_ruta_relativa_segura(args.triage)}")
    print(f"vitalsign     : {_ruta_relativa_segura(args.vitalsign)}")
    print(f"catalog       : {_ruta_relativa_segura(args.catalog)}")
    print(f"output        : {_ruta_relativa_segura(args.output)}")
    print(f"reports_dir   : {_ruta_relativa_segura(args.reports_dir)}")
    print(f"adult_only    : {args.adult_only} | chunksize={args.chunksize} | seed={args.seed}")

    if args.chunksize <= 0:
        print("\n[ERROR] --chunksize debe ser un entero positivo.", file=sys.stderr)
        return 1

    if args.validate_only:
        rep = prevalidar_cohorte_fase2b(
            patients_path=args.patients,
            admissions_path=args.admissions,
            diagnoses_path=args.diagnoses,
            dictionary_path=args.dictionary,
            edstays_path=args.edstays,
            triage_path=args.triage,
            vitalsign_path=args.vitalsign,
            catalogo_path=args.catalog,
            output_path=args.output,
            reports_dir=args.reports_dir,
            force=args.force,
            workspace_permitido=args.workspace_dir,
        )
        print(f"\n[PREVALIDACIÓN (--validate-only): {rep['estado_general']}]")
        print(f"Espacio libre en disco : {rep['espacio_disco']['libre_mb']} MB")
        if rep["fuentes_faltantes"]:
            print("Fuentes faltantes:")
            for item in rep["fuentes_faltantes"]:
                req = "OBLIGATORIO" if item["obligatorio"] else "Opcional"
                cols = ", ".join(item["columnas_requeridas"])
                print(f"  - [{req}] {item['rol']}: ubicar en '{item['ruta_esperada']}' (columnas: {cols})")
        for label in ("errores_esquema", "errores_integridad", "errores_seguridad", "advertencias"):
            if rep[label]:
                print(f"{label}:")
                for msg in rep[label]:
                    print(f"  - {msg}")
        if rep.get("ruta_reporte_prevalidacion"):
            print(f"Reporte técnico generado: {rep['ruta_reporte_prevalidacion']}")
        return int(rep["codigo_salida"])

    try:
        resultado = construir_cohorte_respiratoria_fase2b(
            patients_path=args.patients,
            admissions_path=args.admissions,
            diagnoses_path=args.diagnoses,
            dictionary_path=args.dictionary,
            edstays_path=args.edstays,
            triage_path=args.triage,
            vitalsign_path=args.vitalsign,
            catalogo_path=args.catalog,
            output_path=args.output,
            reports_dir=args.reports_dir,
            adult_only=bool(args.adult_only),
            chunksize=args.chunksize,
            seed=args.seed,
            force=args.force,
            comando_usado=" ".join(["python -m app.models.build_respiratory_cohort", *(argv or sys.argv[1:])]),
        )
    except (FileNotFoundError, FileExistsError, ValueError) as err:
        print(f"\n[ERROR] {err}", file=sys.stderr)
        return 1

    if resultado["estado_general"] == "BLOQUEADO_POR_FUENTE":
        print("\n[ESTADO GENERAL: BLOQUEADO_POR_FUENTE]")
        print(f"Motivo: {resultado['motivo_bloqueo']}")
        print(
            "conteos_disponibles = false | No se generó prosys_cohorte_respiratoria_v2.csv ni manifest definitivo."
        )
        print("Archivos faltantes / requeridos:")
        for item in resultado["validacion_fuentes"]["fuentes_faltantes"]:
            req = "OBLIGATORIO" if item["obligatorio"] else "Opcional"
            cols = ", ".join(item["columnas_requeridas"])
            print(f"  - [{req}] {item['rol']}: ubicar en '{item['ruta_esperada']}' (columnas: {cols})")
        print(f"\nInformes de diagnóstico generados en: {_ruta_relativa_segura(args.reports_dir)}")
        for rep in resultado["archivos_reportes"]:
            print(f"  - {rep}")
        return 2

    if resultado["estado_general"] == "FUENTES_INVALIDAS":
        print("\n[ESTADO GENERAL: FUENTES_INVALIDAS]", file=sys.stderr)
        for err in resultado["validacion_fuentes"]["errores_esquema"]:
            print(f"  - {err}", file=sys.stderr)
        return 3

    tam = resultado["tamano_cohorte"]
    entrenables = [r["modelo_id"] for r in resultado["ranking"] if r["entrenable_nuevo"]]
    print("\n[ESTADO GENERAL: COMPLETADO_CON_DATOS_REALES]")
    print(f"Cohorte v2     : {resultado['ruta_csv']} (SHA-256: {resultado['sha256_csv']})")
    print(f"Manifiesto     : {resultado['ruta_manifiesto']}")
    print(
        f"Atenciones     : {tam['atenciones_cohorte_final']} | "
        f"Pacientes únicos: {tam['pacientes_unicos_cohorte_final']} | "
        f"Admisiones únicas: {tam['admisiones_unicas_cohorte_final']}"
    )
    print(f"Cobertura dx   : {resultado['auditoria_joins']['porcentaje_cobertura_visitas']}%")
    print(f"Modelos nuevos entrenables (>=20 pos/neg + split): {entrenables}")
    print("Confirmación   : Ningún modelo fue entrenado ni activado en Fase 2B.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
