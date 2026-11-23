import argparse
import sys
from pathlib import Path

from app.services.arquitectura_modelos_bayesianos import (
    RUTA_MODELOS_PREDETERMINADA,
    _ruta_relativa_segura,
)
from app.services.entrenamiento_epidemiologico import (
    RUTA_COHORTE_SUSALUD_DEFECTO,
    RUTA_MODELOS_EPIDEMIOLOGICOS_DEFECTO,
    RUTA_MODELOS_EXPERIMENTALES_DEFECTO,
    RUTA_PARTICIONES_SUSALUD_DEFECTO,
    RUTA_REPORTES_ENTRENAMIENTO_DEFECTO,
    ejecutar_entrenamiento_epidemiologico,
)


def build_parser() -> argparse.ArgumentParser:
    """[HISTORICO_NO_OPERATIVO] Parser histórico para entrenamiento SUSALUD (reemplazado por modelos sintéticos)."""
    parser = argparse.ArgumentParser(
        prog="python -m app.models.train_susalud_epidemiological_models",
        description=(
            "[HISTORICO_NO_OPERATIVO] Entrenamiento y evaluación epidemiológica SUSALUD 2025; "
            "los artefactos operativos fueron reemplazados por los 12 modelos sintéticos EXPERIMENTAL_EN_MEJORA."
        ),
    )
    parser.add_argument(
        "--cohort-path",
        type=Path,
        default=RUTA_COHORTE_SUSALUD_DEFECTO,
        help="Ruta a la cohorte SUSALUD (.csv.gz).",
    )
    parser.add_argument(
        "--partitions-dir",
        type=Path,
        default=RUTA_PARTICIONES_SUSALUD_DEFECTO,
        help="Directorio no versionado para particiones por paciente.",
    )
    parser.add_argument(
        "--epi-dir",
        type=Path,
        default=RUTA_MODELOS_EPIDEMIOLOGICOS_DEFECTO,
        help="Directorio de salida para modelos epidemiológicos operativos aprobados.",
    )
    parser.add_argument(
        "--exp-dir",
        type=Path,
        default=RUTA_MODELOS_EXPERIMENTALES_DEFECTO,
        help="Directorio de salida para modelos experimentales, limitados, bloqueados y diseño sintético.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=RUTA_REPORTES_ENTRENAMIENTO_DEFECTO,
        help="Directorio de informes agregados de evaluación.",
    )
    parser.add_argument(
        "--models-clinicos-dir",
        type=Path,
        default=RUTA_MODELOS_PREDETERMINADA,
        help="Directorio de los 4 modelos clínicos v1 usados para regresión antes/después.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla determinista para partición, submuestreo y bootstrap. Default: 42.",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=500,
        help="Número de repeticiones bootstrap agrupadas por paciente. Default: 500.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=100000,
        help="Tamaño de bloque para lectura de cohorte. Default: 100000.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Permite regenerar particiones y artefactos epidemiológicos previos.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    print("=== ENTRENAMIENTO EPIDEMIOLÓGICO PROSYS (SUSALUD 2025) ===")
    print(f"cohorte        : {_ruta_relativa_segura(args.cohort_path)}")
    print(f"particiones    : {_ruta_relativa_segura(args.partitions_dir)}")
    print(f"epi_dir        : {_ruta_relativa_segura(args.epi_dir)}")
    print(f"exp_dir        : {_ruta_relativa_segura(args.exp_dir)}")
    print(f"reports_dir    : {_ruta_relativa_segura(args.reports_dir)}")
    print(f"seed={args.seed} | bootstrap={args.bootstrap} | chunksize={args.chunksize} | force={args.force}")

    if args.bootstrap < 10 or args.chunksize <= 0:
        print("[ERROR] --bootstrap >= 10 y --chunksize > 0 requeridos.", file=sys.stderr)
        return 1

    res = ejecutar_entrenamiento_epidemiologico(
        cohort_path=args.cohort_path,
        partitions_dir=args.partitions_dir,
        epi_dir=args.epi_dir,
        exp_dir=args.exp_dir,
        reports_dir=args.reports_dir,
        models_clinicos_dir=args.models_clinicos_dir,
        seed=args.seed,
        n_bootstrap=args.bootstrap,
        chunksize=args.chunksize,
        force=args.force,
    )
    resumen = res["resumen"]
    part = resumen["particion"]
    print(f"\n[ESTADO GENERAL: {res['estado_general']}]")
    print(
        f"Partición (seed={args.seed}): train={part['pacientes_train']:,} | "
        f"val={part['pacientes_validation']:,} | test={part['pacientes_test']:,} | "
        f"intersecciones=({part['interseccion_train_val']},{part['interseccion_train_test']},{part['interseccion_val_test']})"
    )
    print(f"Aprobados operativos (PRINCIPAL) : {resumen['modelos_aprobados_operativos']}")
    print(f"Experimentales limitados         : {resumen['modelos_experimentales_limitados']}")
    print(f"Bloqueados insuficientes         : {resumen['modelos_bloqueados_insuficientes']}")
    print(f"Solo diseño conceptual (0 PKL)   : {resumen['modelo_solo_diseno_sintetico']}")
    print(
        f"Regresión 4 modelos clínicos v1  : {resumen['regresion_modelos_clinicos_aprobada']} "
        f"(max_abs_diff={res['regresion_clinica']['max_abs_diff_global']})"
    )
    return int(res["codigo_salida"])


if __name__ == "__main__":
    sys.exit(main())
