import argparse
import json
from pathlib import Path

from app.services.generador_datos_sinteticos_respiratorios import (
    REGISTROS_POR_MODELO_DEFECTO,
    RUTA_DATASETS_SINTETICOS_DEFECTO,
    RUTA_DICCIONARIO_SINTETICO_V1,
    SEMILLA_DEFECTO,
    generar_todas_las_cohortes_sinteticas,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Genera cohortes sintéticas experimentales independientes para los 12 modelos "
            "respiratorios sin mezclar datos reales de SUSALUD o MIMIC."
        )
    )
    parser.add_argument(
        "--n-registros",
        type=int,
        default=REGISTROS_POR_MODELO_DEFECTO,
        help="Número de registros sintéticos por modelo (default: 20000).",
    )
    parser.add_argument(
        "--semilla",
        type=int,
        default=SEMILLA_DEFECTO,
        help="Semilla aleatoria reproducible (default: 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RUTA_DATASETS_SINTETICOS_DEFECTO,
        help="Directorio destino para las cohortes .csv.gz sintéticas.",
    )
    parser.add_argument(
        "--diccionario",
        type=Path,
        default=RUTA_DICCIONARIO_SINTETICO_V1,
        help="Ruta del diccionario sintético versionado JSON.",
    )
    args = parser.parse_args()

    resultado = generar_todas_las_cohortes_sinteticas(
        n_registros=args.n_registros,
        semilla=args.semilla,
        ruta_salida=args.output_dir,
        ruta_diccionario=args.diccionario,
        escribir_archivos=True,
    )
    print(json.dumps(resultado, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
