import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.models.diccionario_clinico import DiccionarioClinico
from app.models.modelo_bayesiano import ModeloBayesiano
from app.models.nodo_red import NodoRed
from app.models.probabilidad import Probabilidad
from app.models.relacion_red import RelacionRed


RUTA_MODELOS_BAYESIANOS = (
    Path(__file__).resolve().parents[1]
    / "modelos_bayesianos"
)

ENFERMEDADES_DISPONIBLES = (
    "neumonia",
    "insuficiencia_respiratoria",
    "epoc",
    "asma",
)


def convertir_a_tipo_nativo(valor: Any) -> Any:
    """
    Convierte objetos NumPy y otras estructuras
    en valores compatibles con JSON y PostgreSQL JSONB.
    """

    if isinstance(valor, np.generic):
        return valor.item()

    if isinstance(valor, np.ndarray):
        return convertir_a_tipo_nativo(
            valor.tolist()
        )

    if isinstance(valor, dict):
        return {
            str(clave): convertir_a_tipo_nativo(contenido)
            for clave, contenido in valor.items()
        }

    if isinstance(valor, (list, tuple, set)):
        return [
            convertir_a_tipo_nativo(elemento)
            for elemento in valor
        ]

    return valor


def cargar_json(ruta_archivo: Path) -> dict:
    """
    Carga un archivo JSON utilizando UTF-8.
    """

    if not ruta_archivo.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo: {ruta_archivo}"
        )

    with open(
        ruta_archivo,
        "r",
        encoding="utf-8",
    ) as archivo:
        contenido = json.load(archivo)

    if not isinstance(contenido, dict):
        raise ValueError(
            "El archivo no contiene un objeto JSON: "
            f"{ruta_archivo}"
        )

    return convertir_a_tipo_nativo(contenido)


def obtener_rutas_modelo(
    enfermedad: str,
) -> dict[str, Path]:
    """
    Construye las rutas de los archivos
    correspondientes a una enfermedad.
    """

    carpeta = (
        RUTA_MODELOS_BAYESIANOS
        / enfermedad
    )

    return {
        "carpeta": carpeta,
        "modelo": (
            carpeta
            / f"modelo_{enfermedad}_v1.pkl"
        ),
        "configuracion": (
            carpeta
            / "configuracion.json"
        ),
        "metricas": (
            carpeta
            / "metricas.json"
        ),
        "comparacion_umbrales": (
            carpeta
            / "comparacion_umbrales.json"
        ),
    }


def cargar_recursos_modelo(
    enfermedad: str,
) -> tuple[Any, dict, dict, dict, dict[str, Path]]:
    """
    Carga el PKL y los archivos JSON
    correspondientes a una enfermedad.
    """

    if enfermedad not in ENFERMEDADES_DISPONIBLES:
        raise ValueError(
            f"Enfermedad no admitida: {enfermedad}. "
            "Valores permitidos: "
            f"{', '.join(ENFERMEDADES_DISPONIBLES)}"
        )

    rutas = obtener_rutas_modelo(enfermedad)

    for nombre, ruta in rutas.items():
        if nombre == "carpeta":
            continue

        if not ruta.exists():
            raise FileNotFoundError(
                f"No se encontró {nombre}: {ruta}"
            )

    modelo_pgmpy = joblib.load(
        rutas["modelo"]
    )

    if not modelo_pgmpy.check_model():
        raise ValueError(
            f"El modelo de {enfermedad} "
            "no superó check_model()."
        )

    configuracion = cargar_json(
        rutas["configuracion"]
    )

    metricas = cargar_json(
        rutas["metricas"]
    )

    comparacion_umbrales = cargar_json(
        rutas["comparacion_umbrales"]
    )

    return (
        modelo_pgmpy,
        configuracion,
        metricas,
        comparacion_umbrales,
        rutas,
    )


def obtener_umbral_experimental(
    comparacion_umbrales: dict,
    metricas: dict,
) -> float:
    """
    Obtiene el umbral experimental.

    Prioridad:
    1. mejor_umbral_por_f1.umbral
    2. metricas.umbral
    3. valor predeterminado 0.50
    """

    mejor_f1 = comparacion_umbrales.get(
        "mejor_umbral_por_f1"
    )

    if isinstance(mejor_f1, dict):
        umbral = mejor_f1.get("umbral")

        if umbral is not None:
            return float(umbral)

    umbral_metricas = metricas.get("umbral")

    if umbral_metricas is not None:
        return float(umbral_metricas)

    return 0.50


def convertir_fecha(
    valor: Any,
) -> datetime | None:
    """
    Convierte una cadena ISO 8601
    en un objeto datetime.
    """

    if valor is None:
        return None

    if isinstance(valor, datetime):
        return valor

    if isinstance(valor, str):
        return datetime.fromisoformat(valor)

    raise ValueError(
        f"Fecha de entrenamiento inválida: {valor}"
    )


def serializar_cpt(cpt: Any) -> dict:
    """
    Convierte una TabularCPD de pgmpy
    en un diccionario compatible con JSONB.
    """

    variables = [
        str(variable)
        for variable in cpt.variables
    ]

    estados = {}

    for variable, valores in cpt.state_names.items():
        estados[str(variable)] = [
            convertir_a_tipo_nativo(valor)
            for valor in valores
        ]

    definicion = {
        "tipo": type(cpt).__name__,
        "variable": str(cpt.variable),
        "variables": variables,
        "variables_condicionantes": variables[1:],
        "cardinalidad": convertir_a_tipo_nativo(
            cpt.cardinality
        ),
        "estados": estados,
        "valores": convertir_a_tipo_nativo(
            cpt.get_values()
        ),
    }

    if hasattr(cpt, "variable_card"):
        definicion["cardinalidad_variable"] = int(
            cpt.variable_card
        )

    return definicion


def buscar_o_crear_concepto(
    db: Session,
    categoria: str,
    nombre: str,
) -> DiccionarioClinico:
    """
    Busca un concepto por categoría y nombre
    normalizados. Si no existe, lo crea.
    """

    categoria_limpia = categoria.strip().upper()
    nombre_limpio = nombre.strip()

    concepto = (
        db.query(DiccionarioClinico)
        .filter(
            func.lower(
                func.trim(
                    DiccionarioClinico.categoria
                )
            )
            == categoria_limpia.lower(),
            func.lower(
                func.trim(
                    DiccionarioClinico.nombre
                )
            )
            == nombre_limpio.lower(),
        )
        .one_or_none()
    )

    if concepto is not None:
        return concepto

    concepto = DiccionarioClinico(
        categoria=categoria_limpia,
        nombre=nombre_limpio,
    )

    db.add(concepto)
    db.flush()

    return concepto


def buscar_modelo_existente(
    db: Session,
    enfermedad: str,
    version: str,
) -> ModeloBayesiano | None:
    """
    Busca un modelo por enfermedad y versión,
    ignorando mayúsculas y espacios.
    """

    return (
        db.query(ModeloBayesiano)
        .filter(
            func.lower(
                func.trim(
                    ModeloBayesiano.enfermedad
                )
            )
            == enfermedad.strip().lower(),
            func.lower(
                func.trim(
                    ModeloBayesiano.version
                )
            )
            == version.strip().lower(),
        )
        .one_or_none()
    )


def asignar_metadatos_modelo(
    registro: ModeloBayesiano,
    configuracion: dict,
    metricas: dict,
    comparacion_umbrales: dict,
) -> None:
    """
    Asigna los metadatos del entrenamiento
    a una entidad ModeloBayesiano.
    """

    registro.nombre = configuracion["nombre"]
    registro.enfermedad = configuracion["enfermedad"]
    registro.version = configuracion["version"]
    registro.objetivo = configuracion["objetivo"]

    registro.tipo_modelo = configuracion.get(
        "tipo_modelo",
        "DiscreteBayesianNetwork",
    )

    registro.estructura = configuracion.get(
        "estructura",
        "Naive Bayes",
    )

    registro.estimador = configuracion.get(
        "estimador"
    )

    registro.prior = configuracion.get(
        "prior"
    )

    registro.equivalent_sample_size = (
        configuracion.get(
            "equivalent_sample_size"
        )
    )

    registro.semilla_utilizada = configuracion.get(
        "semilla_utilizada"
    )

    registro.proporcion_prueba = configuracion.get(
        "proporcion_prueba"
    )

    registro.casos_entrenamiento = configuracion.get(
        "casos_entrenamiento"
    )

    registro.casos_prueba = configuracion.get(
        "casos_prueba"
    )

    registro.pacientes_entrenamiento = (
        configuracion.get(
            "pacientes_entrenamiento"
        )
    )

    registro.pacientes_prueba = configuracion.get(
        "pacientes_prueba"
    )

    registro.positivos_entrenamiento = (
        configuracion.get(
            "positivos_entrenamiento"
        )
    )

    registro.positivos_prueba = configuracion.get(
        "positivos_prueba"
    )

    registro.umbral_experimental = (
        obtener_umbral_experimental(
            comparacion_umbrales,
            metricas,
        )
    )

    registro.metricas = convertir_a_tipo_nativo(
        metricas
    )

    registro.comparacion_umbrales = (
        convertir_a_tipo_nativo(
            comparacion_umbrales
        )
    )

    registro.configuracion = (
        convertir_a_tipo_nativo(
            configuracion
        )
    )

    registro.estado = configuracion.get(
        "estado",
        "CANDIDATO",
    )

    registro.fecha_entrenamiento = convertir_fecha(
        configuracion.get(
            "fecha_entrenamiento"
        )
    )


def crear_o_actualizar_modelo(
    db: Session,
    configuracion: dict,
    metricas: dict,
    comparacion_umbrales: dict,
) -> tuple[ModeloBayesiano, bool]:
    """
    Crea un modelo o actualiza
    una versión existente.
    """

    registro = buscar_modelo_existente(
        db=db,
        enfermedad=configuracion["enfermedad"],
        version=configuracion["version"],
    )

    fue_creado = registro is None

    if fue_creado:
        registro = ModeloBayesiano()
        db.add(registro)

    asignar_metadatos_modelo(
        registro=registro,
        configuracion=configuracion,
        metricas=metricas,
        comparacion_umbrales=(
            comparacion_umbrales
        ),
    )

    db.flush()

    return registro, fue_creado


def eliminar_estructura_anterior(
    db: Session,
    id_modelo: int,
) -> None:
    """
    Elimina los nodos anteriores de un modelo.

    Las relaciones y CPT se eliminan mediante
    ON DELETE CASCADE en PostgreSQL.
    """

    (
        db.query(NodoRed)
        .filter(
            NodoRed.id_modelo == id_modelo
        )
        .delete(
            synchronize_session=False
        )
    )

    db.flush()


def crear_nodos(
    db: Session,
    modelo_pgmpy: Any,
    registro_modelo: ModeloBayesiano,
    objetivo: str,
) -> dict[str, NodoRed]:
    """
    Crea los nodos de la red y devuelve un mapa
    con nombre de variable y entidad NodoRed.
    """

    nodos_creados: dict[str, NodoRed] = {}

    for nombre_nodo in modelo_pgmpy.nodes():
        nombre_nodo = str(nombre_nodo)

        es_objetivo = nombre_nodo == objetivo

        categoria = (
            "DIAGNOSTICO"
            if es_objetivo
            else "VARIABLE_CLINICA"
        )

        tipo_origen = (
            "OBJETIVO"
            if es_objetivo
            else "EVIDENCIA"
        )

        concepto = buscar_o_crear_concepto(
            db=db,
            categoria=categoria,
            nombre=nombre_nodo,
        )

        nodo = NodoRed(
            id_concepto=concepto.id_concepto,
            tipo_origen=tipo_origen,
            id_modelo=registro_modelo.id_modelo,
        )

        db.add(nodo)
        db.flush()

        nodos_creados[nombre_nodo] = nodo

    return nodos_creados


def crear_relaciones(
    db: Session,
    modelo_pgmpy: Any,
    nodos_creados: dict[str, NodoRed],
) -> int:
    """
    Registra las aristas del DAG.
    """

    cantidad = 0

    for padre, hijo in modelo_pgmpy.edges():
        padre = str(padre)
        hijo = str(hijo)

        if padre not in nodos_creados:
            raise ValueError(
                f"No se encontró el nodo padre: {padre}"
            )

        if hijo not in nodos_creados:
            raise ValueError(
                f"No se encontró el nodo hijo: {hijo}"
            )

        relacion = RelacionRed(
            id_nodo_padre=(
                nodos_creados[padre].id_nodo_red
            ),
            id_nodo_hijo=(
                nodos_creados[hijo].id_nodo_red
            ),
        )

        db.add(relacion)
        cantidad += 1

    db.flush()

    return cantidad


def crear_probabilidades(
    db: Session,
    modelo_pgmpy: Any,
    nodos_creados: dict[str, NodoRed],
) -> int:
    """
    Serializa y registra una CPT por nodo.
    """

    cantidad = 0

    for cpt in modelo_pgmpy.get_cpds():
        variable = str(cpt.variable)

        if variable not in nodos_creados:
            raise ValueError(
                f"La CPT de {variable} no tiene "
                "un nodo registrado."
            )

        definicion = serializar_cpt(cpt)

        matriz_texto = json.dumps(
            definicion,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        probabilidad = Probabilidad(
            id_nodo_red=(
                nodos_creados[
                    variable
                ].id_nodo_red
            ),
            matriz_probabilidad=matriz_texto,
            definicion_cpt=definicion,
        )

        db.add(probabilidad)
        cantidad += 1

    db.flush()

    return cantidad


def validar_cantidades(
    configuracion: dict,
    cantidad_nodos: int,
    cantidad_relaciones: int,
    cantidad_cpt: int,
) -> None:
    """
    Compara las cantidades procesadas
    con las declaradas en configuracion.json.
    """

    esperado_nodos = configuracion.get(
        "numero_nodos"
    )

    esperado_relaciones = configuracion.get(
        "numero_relaciones"
    )

    esperado_cpt = configuracion.get(
        "numero_cpt"
    )

    if (
        esperado_nodos is not None
        and cantidad_nodos != esperado_nodos
    ):
        raise ValueError(
            "Cantidad de nodos inconsistente. "
            f"Esperados: {esperado_nodos}. "
            f"Obtenidos: {cantidad_nodos}."
        )

    if (
        esperado_relaciones is not None
        and cantidad_relaciones != esperado_relaciones
    ):
        raise ValueError(
            "Cantidad de relaciones inconsistente. "
            f"Esperadas: {esperado_relaciones}. "
            f"Obtenidas: {cantidad_relaciones}."
        )

    if (
        esperado_cpt is not None
        and cantidad_cpt != esperado_cpt
    ):
        raise ValueError(
            "Cantidad de CPT inconsistente. "
            f"Esperadas: {esperado_cpt}. "
            f"Obtenidas: {cantidad_cpt}."
        )


def validar_recursos_sin_persistir(
    enfermedad: str,
) -> dict:
    """
    Valida el PKL y los JSON sin escribir
    información en Supabase.
    """

    (
        modelo_pgmpy,
        configuracion,
        metricas,
        comparacion_umbrales,
        rutas,
    ) = cargar_recursos_modelo(enfermedad)

    cantidad_nodos = len(
        list(modelo_pgmpy.nodes())
    )

    cantidad_relaciones = len(
        list(modelo_pgmpy.edges())
    )

    cantidad_cpt = len(
        modelo_pgmpy.get_cpds()
    )

    validar_cantidades(
        configuracion=configuracion,
        cantidad_nodos=cantidad_nodos,
        cantidad_relaciones=cantidad_relaciones,
        cantidad_cpt=cantidad_cpt,
    )

    for cpt in modelo_pgmpy.get_cpds():
        serializar_cpt(cpt)

    return {
        "enfermedad": enfermedad,
        "nombre": configuracion["nombre"],
        "version": configuracion["version"],
        "modelo_valido": modelo_pgmpy.check_model(),
        "cantidad_nodos": cantidad_nodos,
        "cantidad_relaciones": cantidad_relaciones,
        "cantidad_cpt": cantidad_cpt,
        "umbral_experimental": (
            obtener_umbral_experimental(
                comparacion_umbrales,
                metricas,
            )
        ),
        "ruta_modelo": str(
            rutas["modelo"]
        ),
    }


def persistir_modelo(
    enfermedad: str,
    db: Session | None = None,
) -> dict:
    """
    Persiste un modelo completo en Supabase.

    Si existe la misma enfermedad y versión,
    actualiza los metadatos y reconstruye sus
    nodos, relaciones y CPT.
    """

    sesion_propia = db is None

    if sesion_propia:
        db = SessionLocal()

    try:
        (
            modelo_pgmpy,
            configuracion,
            metricas,
            comparacion_umbrales,
            _,
        ) = cargar_recursos_modelo(enfermedad)

        registro_modelo, fue_creado = (
            crear_o_actualizar_modelo(
                db=db,
                configuracion=configuracion,
                metricas=metricas,
                comparacion_umbrales=(
                    comparacion_umbrales
                ),
            )
        )

        eliminar_estructura_anterior(
            db=db,
            id_modelo=registro_modelo.id_modelo,
        )

        nodos_creados = crear_nodos(
            db=db,
            modelo_pgmpy=modelo_pgmpy,
            registro_modelo=registro_modelo,
            objetivo=configuracion["objetivo"],
        )

        cantidad_relaciones = crear_relaciones(
            db=db,
            modelo_pgmpy=modelo_pgmpy,
            nodos_creados=nodos_creados,
        )

        cantidad_cpt = crear_probabilidades(
            db=db,
            modelo_pgmpy=modelo_pgmpy,
            nodos_creados=nodos_creados,
        )

        cantidad_nodos = len(
            nodos_creados
        )

        validar_cantidades(
            configuracion=configuracion,
            cantidad_nodos=cantidad_nodos,
            cantidad_relaciones=cantidad_relaciones,
            cantidad_cpt=cantidad_cpt,
        )

        resultado = {
            "resultado": (
                "CREADO"
                if fue_creado
                else "ACTUALIZADO"
            ),
            "id_modelo": registro_modelo.id_modelo,
            "nombre": registro_modelo.nombre,
            "enfermedad": registro_modelo.enfermedad,
            "version": registro_modelo.version,
            "estado": registro_modelo.estado,
            "umbral_experimental": float(
                registro_modelo.umbral_experimental
            ),
            "cantidad_nodos": cantidad_nodos,
            "cantidad_relaciones": cantidad_relaciones,
            "cantidad_cpt": cantidad_cpt,
        }

        db.commit()

        return resultado

    except Exception:
        db.rollback()
        raise

    finally:
        if sesion_propia:
            db.close()

def persistir_todos_los_modelos() -> list[dict]:
    """
    Registra los cuatro modelos, procesándolos
    de manera individual.
    """

    resultados: list[dict] = []

    for enfermedad in ENFERMEDADES_DISPONIBLES:
        resultado = persistir_modelo(
            enfermedad=enfermedad,
        )

        resultados.append(resultado)

    return resultados

    

def imprimir_resultado(
    resultado: dict,
) -> None:
    """
    Imprime un resultado como JSON legible.
    """

    print(
        json.dumps(
            resultado,
            ensure_ascii=False,
            indent=4,
            default=str,
        )
    )


def ejecutar_cli() -> None:
    """
    Interfaz de línea de comandos.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Valida y persiste modelos "
            "bayesianos de ProSys."
        )
    )

    parser.add_argument(
        "--enfermedad",
        choices=ENFERMEDADES_DISPONIBLES,
        help=(
            "Enfermedad que se validará "
            "o persistirá."
        ),
    )

    parser.add_argument(
        "--todos",
        action="store_true",
        help="Procesa los cuatro modelos.",
    )

    parser.add_argument(
        "--solo-validar",
        action="store_true",
        help=(
            "Valida los archivos sin escribir "
            "en Supabase."
        ),
    )

    argumentos = parser.parse_args()

    if argumentos.todos:
        enfermedades = ENFERMEDADES_DISPONIBLES

    elif argumentos.enfermedad:
        enfermedades = (
            argumentos.enfermedad,
        )

    else:
        parser.error(
            "Debes indicar --enfermedad "
            "o utilizar --todos."
        )

    if argumentos.solo_validar:
        resultados = [
            validar_recursos_sin_persistir(
                enfermedad
            )
            for enfermedad in enfermedades
        ]

    else:
        resultados = [
            persistir_modelo(
                enfermedad
            )
            for enfermedad in enfermedades
        ]

    imprimir_resultado(
        {
            "operacion": (
                "VALIDACION"
                if argumentos.solo_validar
                else "PERSISTENCIA"
            ),
            "cantidad_modelos": len(
                resultados
            ),
            "resultados": resultados,
        }
    )


if __name__ == "__main__":
    ejecutar_cli()