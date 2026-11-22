import argparse
import sys
from pathlib import Path

from app.services.arquitectura_modelos_bayesianos import _ruta_relativa_segura
from app.services.cohorte_susalud import (
    RUTA_FUENTES_SUSALUD_DEFECTO,
    RUTA_REPORTES_SUSALUD_DEFECTO,
    RUTA_SALIDA_SUSALUD_DEFECTO,
    construir_cohorte_susalud,
    prevalidar_fuentes_susalud,
)


def build_parser() -> argparse.ArgumentParser:
    """Construye el parser CLI para la cohorte epidemiológica canónica SUSALUD."""
    parser = argparse.ArgumentParser(
        prog="python -m app.models.build_susalud_cohort",
        description=(
            "Prevalida (--validate-only) o construye, normaliza y audita la cohorte "
            "epidemiológica canónica SUSALUD 2025 (sep-dic) por chunks, sin entrenar "
            "modelos, crear PKLs ni modificar los 4 modelos clínicos v1."
        ),
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help=(
            "Ejecuta solo la prevalidación técnica de fuentes sin crear cohorte, "
            "particiones ni archivos PKL."
        ),
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=RUTA_FUENTES_SUSALUD_DEFECTO,
        help="Directorio que contiene los cuatro CSV oficiales de SUSALUD.",
    )
    parser.add_argument(
        "--files",
        type=Path,
        nargs="+",
        default=None,
        help="Rutas explícitas opcionales de archivos CSV de SUSALUD en orden cronológico.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RUTA_SALIDA_SUSALUD_DEFECTO,
        help="Directorio de salida no versionado para la cohorte canónica y su manifiesto.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=RUTA_REPORTES_SUSALUD_DEFECTO,
        help="Directorio versionable de informes epidemiológicos agregados.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=100000,
        help="Tamaño de bloque (chunksize) para lectura incremental. Default: 100000.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla determinista para propuesta de partición agrupada por paciente.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Permite sobrescribir salidas previas de SUSALUD (nunca sobrescribe fuentes ni PKLs).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    print("=== COHORTE EPIDEMIOLÓGICA CANÓNICA SUSALUD 2025 (SEP-DIC) ===")
    print(f"modo        : {'VALIDATE-ONLY' if args.validate_only else 'CONSTRUCCIÓN Y AUDITORÍA'}")
    print(f"input_dir   : {_ruta_relativa_segura(args.input_dir)}")
    if args.files:
        print(f"files       : {[_ruta_relativa_segura(p) for p in args.files]}")
    print(f"output_dir  : {_ruta_relativa_segura(args.output_dir)}")
    print(f"reports_dir : {_ruta_relativa_segura(args.reports_dir)}")
    print(f"chunksize   : {args.chunksize} | seed={args.seed}")

    if args.chunksize <= 0:
        print("\n[ERROR] --chunksize debe ser un entero positivo.", file=sys.stderr)
        return 1

    if args.validate_only:
        rep = prevalidar_fuentes_susalud(
            input_dir=args.input_dir,
            files=args.files,
            output_dir=args.output_dir,
            reports_dir=args.reports_dir,
            force=args.force,
        )
        print(f"\n[PREVALIDACIÓN (--validate-only): {rep['estado_general']}]")
        print(f"Espacio libre en disco : {rep['espacio_disco_libre_mb']} MB")
        print(f"Formato previsto       : {rep['formato_salida_previsto']} ({rep['dependencia_parquet_nota']})")
        for a in rep["archivos"]:
            if a.get("valido"):
                print(
                    f"  - [OK] {a['archivo']} | {a['esquema']} | {a['codificacion']} | "
                    f"sep={a['separador']!r} | cols={a['cantidad_columnas']} | {a['tamano_mb']} MB"
                )
            else:
                print(f"  - [ERROR] {a['archivo']} | motivo={a.get('motivo')}")
        if rep["errores_validacion"]:
            print("Errores detectados:")
            for err in rep["errores_validacion"]:
                print(f"  - {err}")
        print(f"Reporte prevalidación: {rep.get('ruta_reporte_relativa')}")
        return int(rep["codigo_salida"])

    try:
        res = construir_cohorte_susalud(
            input_dir=args.input_dir,
            files=args.files,
            output_dir=args.output_dir,
            reports_dir=args.reports_dir,
            chunksize=args.chunksize,
            seed=args.seed,
            force=args.force,
            comando_usado=" ".join(["python -m app.models.build_susalud_cohort", *(argv or sys.argv[1:])]),
        )
    except (FileExistsError, FileNotFoundError, ValueError) as err:
        print(f"\n[ERROR] {err}", file=sys.stderr)
        return 1

    if res["codigo_salida"] != 0:
        print(f"\n[ESTADO: {res['estado_general']}]", file=sys.stderr)
        for err in res.get("errores_validacion", []):
            print(f"  - {err}", file=sys.stderr)
        return int(res["codigo_salida"])

    resumen = res["resumen"]
    print("\n[ESTADO GENERAL: COHORTE_CONSTRUIDA_Y_AUDITADA]")
    print(f"Cohorte      : {res['ruta_cohorte_relativa']} (SHA-256: {res['sha256_cohorte']})")
    print(f"Manifiesto   : {res['ruta_manifest_cohorte_relativa']}")
    print(
        f"Prestaciones : {resumen['filas_totales_prestaciones']:,} | "
        f"Pacientes únicos: {resumen['pacientes_anonimizados_unicos']:,} | "
        f"CIE-10 únicos: {resumen['codigos_cie10_normalizados_unicos']:,}"
    )
    print(
        f"Duplicados   : exactos={res['calidad']['duplicados_exactos']:,}, "
        f"correlativo={res['calidad']['duplicados_correlativo']:,}"
    )
    print(
        f"Confirmación : entrenamiento_ejecutado={resumen['entrenamiento_ejecutado']} | "
        f"pkl_creados={resumen['pkl_creados']} | clinicos_intactos=4"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
