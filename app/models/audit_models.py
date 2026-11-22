import argparse
import sys
from pathlib import Path

from app.services.arquitectura_modelos_bayesianos import (
    RUTA_CATALOGO_PREDETERMINADO,
    RUTA_DATASET_PREDETERMINADA,
    RUTA_MODELOS_PREDETERMINADA,
    RUTA_REPORTES_PREDETERMINADA,
    ejecutar_auditoria_fase1,
)


def build_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos CLI para la auditoría de Fase 1."""
    parser = argparse.ArgumentParser(
        prog="python -m app.models.audit_models",
        description=(
            "Audita el dataset clínico de ProSys, normaliza enfermedades respiratorias "
            "y genera el ranking e informes de Fase 1 sin activar modelos nuevos."
        ),
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=RUTA_DATASET_PREDETERMINADA,
        help="Ruta al archivo CSV del dataset a auditar.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RUTA_REPORTES_PREDETERMINADA,
        help="Directorio de salida para los informes JSON, CSV y Markdown.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=RUTA_MODELOS_PREDETERMINADA,
        help="Directorio base de modelos bayesianos (solo crea carpetas para nuevos viables).",
    )
    parser.add_argument(
        "--catalogo",
        type=Path,
        default=RUTA_CATALOGO_PREDETERMINADO,
        help="Ruta al catálogo JSON de normalización diagnóstica.",
    )
    parser.add_argument(
        "--min-positive-patients",
        type=int,
        default=20,
        help="Cantidad mínima de pacientes positivos únicos para considerar viable un modelo nuevo.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Cantidad máxima de modelos nuevos viables a seleccionar.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla reproducible registrada en configuración y particiones por paciente.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Sobrescribe archivos de informes o carpetas de preparación Fase 1 (nunca sobrescribe .pkl).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada CLI de la auditoría de Fase 1."""
    parser = build_parser()
    args = parser.parse_args(argv)

    resultado = ejecutar_auditoria_fase1(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        models_dir=args.models_dir,
        catalogo_path=args.catalogo,
        min_positive_patients=args.min_positive_patients,
        top_n=args.top_n,
        seed=args.seed,
        force=args.force,
    )

    cap = resultado["auditoria"]["resumen_capacidad"]
    est = resultado["auditoria"]["estructura_dataset"]
    print("=== AUDITORÍA DE MODELOS RESPIRATORIOS — FASE 1 ===")
    print(f"Dataset: {resultado['auditoria']['dataset']['ruta_dataset']}")
    print(f"SHA-256: {resultado['auditoria']['dataset']['sha256']}")
    print(
        f"Filas: {est['total_filas']} | Columnas: {est['total_columnas']} | "
        f"Pacientes únicos ({est['columna_paciente']}): {est['pacientes_unicos']}"
    )
    print(
        f"Enfermedades evaluadas: {cap['total_enfermedades_evaluadas']} | "
        f"Existentes preservados: {cap['modelos_existentes']} | "
        f"Nuevos viables (>= {args.min_positive_patients} pac. pos.): "
        f"{cap['modelos_nuevos_viables']}"
    )
    print(f"Carpetas nuevas creadas: {cap['carpetas_nuevas_creadas'] or 'Ninguna'}")
    print("Informes generados:")
    for ruta in resultado["archivos_generados"]:
        print(f"  - {ruta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
