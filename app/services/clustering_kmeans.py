"""
Clustering de pacientes con K-Medoids y distancia de Gower.

Sigue el diagrama de flujo del proyecto:
  1. Consultar y consolidar datos     -> cargar_datos()
  2. Transformar y armar vectores     -> cargar_datos() / datos_demo()
  3. Definir k y medoides iniciales   -> elegir_k() / _medoides_iniciales()
  4. Calcular distancias y asignar    -> matriz_gower() / _asignar()
  5. Elegir nuevo medoide por grupo   -> _actualizar_medoides()
  6. ¿Cambió algún medoide?           -> bucle de kmedoids()
  7. Guardar resultados               -> guardar_resultados()

El núcleo numérico se prueba sin base de datos. SQLAlchemy guarda el modelo
en PostgreSQL para que todas las instancias del backend compartan la corrida:

    python -m app.services.clustering_kmeans
"""
from dataclasses import dataclass, field
from datetime import date, datetime
import unicodedata

import numpy as np
from sqlalchemy import func

# ---------------------------------------------------------------------------
# Configuración (ajustar aquí, no dentro de las funciones)
# ---------------------------------------------------------------------------

# Peso de cada bloque de variables en la distancia final.
# Sin pesos, los síntomas (muchas columnas) dominarían a los signos vitales.
PESOS = {
    "demografico": 1.0,   # edad y sexo
    "signos": 2.0,        # SpO2, frecuencia respiratoria, temperatura
    "sintomas": 3.0,
    "antecedentes": 2.0,
}

# Valores de diccionario_clinico.categoria que corresponden a síntomas.
# Se comparan sin tildes ni mayúsculas. VERIFICAR con los datos reales.
CATEGORIAS_SINTOMA = {"sintoma", "sintomas"}
CATEGORIAS_ANTECEDENTE = {"antecedente_respiratorio"}

K_MAXIMO = 9           # mayor k que se prueba en elegir_k()
MIN_PACIENTES = 10
MAX_ITERACIONES = 100  # tope del bucle (el diagrama no lo muestra, pero hace falta)


# ---------------------------------------------------------------------------
# Estructura con los datos ya transformados (paso 2)
# ---------------------------------------------------------------------------

@dataclass
class DatosClustering:
    ids: list                    # id_paciente de cada fila
    edad: np.ndarray             # (n,) años; NaN si falta
    sexo: np.ndarray             # (n,) 0/1; NaN si falta
    signos: np.ndarray           # (n, 3) SpO2, FR, temperatura; NaN si falta
    sintomas: np.ndarray         # (n, m) 0/1; NaN si no se evaluó
    antecedentes: np.ndarray     # (n, p) 0/1; NaN si no se evaluó
    nombres_sintomas: list
    nombres_antecedentes: list
    ids_sintomas: list[int] = field(default_factory=list)
    ids_antecedentes: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Distancia de Gower (paso 4)
# ---------------------------------------------------------------------------

def _rango_valido(valores: np.ndarray) -> float:
    """Devuelve el rango observado durante el entrenamiento."""
    validos = valores[~np.isnan(valores)]
    return float(validos.max() - validos.min()) if validos.size else 0.0


def ajustar_rangos(datos: DatosClustering) -> dict:
    """Fija la escala numérica para entrenamiento y clasificación posterior."""
    return {
        "edad": _rango_valido(datos.edad),
        "signos": [_rango_valido(datos.signos[:, j]) for j in range(datos.signos.shape[1])],
    }


def _distancia_bloque_numerico(columnas, es_categorica, rangos, destino):
    """Distancia entre dos conjuntos; omite pares sin valores comparables."""
    suma = np.zeros((len(columnas[0]), len(destino[0])))
    comparables = np.zeros_like(suma)

    for x, y, categorica, rango in zip(columnas, destino, es_categorica, rangos):
        ok = (~np.isnan(x))[:, None] & (~np.isnan(y))[None, :]
        if not categorica and rango <= 0:
            continue
        if categorica:
            distancia = (x[:, None] != y[None, :]).astype(float)
        else:
            distancia = np.minimum(np.abs(x[:, None] - y[None, :]) / rango, 1.0)
        suma += np.where(ok, distancia, 0.0)
        comparables += ok

    return np.divide(suma, comparables, out=np.full_like(suma, np.nan), where=comparables > 0)


def _distancia_jaccard(origen: np.ndarray, destino: np.ndarray) -> np.ndarray:
    """Jaccard asimétrico: ausencias conjuntas y datos no evaluados no aportan."""
    presentes_x = (origen == 1).astype(float)
    presentes_y = (destino == 1).astype(float)
    validos_x = (~np.isnan(origen)).astype(float)
    validos_y = (~np.isnan(destino)).astype(float)
    interseccion = presentes_x @ presentes_y.T
    union = presentes_x @ validos_y.T + validos_x @ presentes_y.T - interseccion
    coincidencia = np.divide(interseccion, union, out=np.zeros_like(union), where=union > 0)
    distancia = 1.0 - coincidencia
    distancia[union == 0] = np.nan
    return distancia


def distancia_gower(origen: DatosClustering, destino: DatosClustering, rangos: dict,
                    pesos: dict = PESOS) -> np.ndarray:
    """Compara pacientes con la escala fijada en el entrenamiento."""
    signos_x = [origen.signos[:, j] for j in range(origen.signos.shape[1])]
    signos_y = [destino.signos[:, j] for j in range(destino.signos.shape[1])]
    bloques = {
        "demografico": _distancia_bloque_numerico(
            [origen.edad, origen.sexo], [False, True], [rangos["edad"], 1.0],
            [destino.edad, destino.sexo],
        ),
        "signos": _distancia_bloque_numerico(
            signos_x, [False] * len(signos_x), rangos["signos"], signos_y,
        ),
        "sintomas": _distancia_jaccard(origen.sintomas, destino.sintomas),
        "antecedentes": _distancia_jaccard(origen.antecedentes, destino.antecedentes),
    }

    suma = np.zeros((len(origen.ids), len(destino.ids)))
    peso_total = np.zeros_like(suma)
    for nombre, bloque in bloques.items():
        comparable = ~np.isnan(bloque)
        suma += np.where(comparable, bloque * pesos[nombre], 0.0)
        peso_total += np.where(comparable, pesos[nombre], 0.0)

    return np.divide(suma, peso_total, out=np.ones_like(suma), where=peso_total > 0)


def matriz_gower(datos: DatosClustering, pesos: dict = PESOS, rangos: dict | None = None) -> np.ndarray:
    """Matriz simétrica de distancias; usa rangos existentes si se proporcionan."""
    distancia = distancia_gower(datos, datos, rangos if rangos is not None else ajustar_rangos(datos), pesos)
    np.fill_diagonal(distancia, 0.0)
    return distancia


# ---------------------------------------------------------------------------
# K-Medoids (pasos 3, 4, 5 y 6)
# ---------------------------------------------------------------------------

def _medoides_iniciales(D, k):
    """Paso 3: k pacientes reales, elegidos de forma determinista (fase BUILD de PAM)."""
    medoides = [int(np.argmin(D.sum(axis=1)))]          # el paciente más "central"
    while len(medoides) < k:
        actual = D[:, medoides].min(axis=1)             # distancia al medoide más cercano
        ganancia = np.maximum(actual[:, None] - D, 0.0).sum(axis=0)
        ganancia[medoides] = -1.0                       # no repetir
        medoides.append(int(np.argmax(ganancia)))
    return medoides


def _asignar(D, medoides):
    """Paso 4: cada paciente va al medoide más cercano."""
    etiquetas = np.argmin(D[:, medoides], axis=1)
    etiquetas[medoides] = np.arange(len(medoides))      # cada medoide pertenece a su grupo
    return etiquetas


def _actualizar_medoides(D, etiquetas, medoides):
    """Paso 5: en cada grupo, el paciente con menor suma de distancias a los demás."""
    nuevos = list(medoides)
    for c in range(len(medoides)):
        miembros = np.where(etiquetas == c)[0]
        if len(miembros) == 0:
            continue
        costos = D[np.ix_(miembros, miembros)].sum(axis=1)
        nuevos[c] = int(miembros[np.argmin(costos)])
    return nuevos


def kmedoids(D, k, max_iter=MAX_ITERACIONES):
    """Devuelve (medoides, etiquetas, iteraciones). medoides[c] es la fila del paciente-centro del grupo c."""
    if not 2 <= k <= len(D):
        raise ValueError(f"k debe estar entre 2 y {len(D)}")
    medoides = _medoides_iniciales(D, k)

    for iteracion in range(1, max_iter + 1):
        etiquetas = _asignar(D, medoides)
        nuevos = _actualizar_medoides(D, etiquetas, medoides)
        if nuevos == medoides:                          # paso 6: no cambió ninguno -> terminar
            return medoides, etiquetas, iteracion
        medoides = nuevos

    return medoides, _asignar(D, medoides), max_iter


# ---------------------------------------------------------------------------
# Elección de k con el coeficiente de silueta (paso 3)
# ---------------------------------------------------------------------------

def silueta(D, etiquetas) -> float:
    """Silueta promedio: cercana a 1 = grupos bien separados; cercana a 0 = grupos mezclados."""
    n = len(D)
    grupos = np.unique(etiquetas)
    if len(grupos) < 2:
        return 0.0

    posicion = np.searchsorted(grupos, etiquetas)       # índice del grupo de cada paciente
    tamanos = np.array([(etiquetas == g).sum() for g in grupos])
    medias = np.zeros((n, len(grupos)))
    for j, g in enumerate(grupos):
        miembros = etiquetas == g
        divisor = np.full(n, tamanos[j], dtype=float)
        divisor[miembros] = np.maximum(tamanos[j] - 1, 1)   # el propio paciente no cuenta
        medias[:, j] = D[:, miembros].sum(axis=1) / divisor

    filas = np.arange(n)
    a = medias[filas, posicion]
    medias[filas, posicion] = np.inf
    b = medias.min(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = (b - a) / np.maximum(a, b)
    s = np.nan_to_num(s)
    s[tamanos[posicion] == 1] = 0.0
    return float(s.mean())


def elegir_k(D, k_maximo=K_MAXIMO):
    """Prueba k = 2..k_maximo y devuelve (mejor_k, {k: silueta})."""
    n = len(D)
    if n < MIN_PACIENTES:
        raise ValueError(f"Se necesitan al menos {MIN_PACIENTES} pacientes con datos para agrupar.")
    puntajes = {}
    for k in range(2, min(k_maximo, n - 1) + 1):
        _, etiquetas, _ = kmedoids(D, k)
        puntajes[k] = silueta(D, etiquetas)
    mejor = max(puntajes, key=puntajes.get)
    return mejor, puntajes


# ---------------------------------------------------------------------------
# Pasos 1 y 2: leer la base de datos y armar los vectores
# ---------------------------------------------------------------------------

def _sin_tildes(texto):
    normalizado = unicodedata.normalize("NFD", (texto or "").strip().lower())
    return "".join(caracter for caracter in normalizado if unicodedata.category(caracter) != "Mn")


def _a_float(valor):
    return float("nan") if valor is None else float(valor)


def _codificar_sexo(valor: str | None) -> float:
    """Codifica M/F sin convertir cualquier texto no vacío en verdadero."""
    return {"F": 0.0, "M": 1.0}.get((valor or "").strip().upper(), float("nan"))


def _cargar_datos_de_pacientes(
    db,
    ids_pacientes_filtro: list[int] | None = None,
    conceptos_override: list | None = None,
) -> DatosClustering:
    """Une paciente, signos_vitales, consulta/detalle_consulta y paciente_antecedente."""
    from app.models import (
        Consulta, DetalleConsulta, DiccionarioClinico, Paciente,
        PacienteAntecedente, SignosVitales,
    )

    usar_filtro_sql = bool(ids_pacientes_filtro) and hasattr(db, "bind")

    # --- Consulta más reciente de cada paciente ---
    ultima_consulta = {}
    q_consultas = db.query(Consulta)
    if usar_filtro_sql:
        q_consultas = q_consultas.filter(Consulta.id_paciente.in_(ids_pacientes_filtro))
    consultas = q_consultas.order_by(
        Consulta.fecha_hora.nullsfirst(), Consulta.id_consulta
    ).all()
    consultas_por_id = {c.id_consulta: c for c in consultas}
    for c in consultas:
        ultima_consulta[c.id_paciente] = c
    consulta_a_paciente = {c.id_consulta: idp for idp, c in ultima_consulta.items()}

    # Los signos de una consulta deben provenir de esa misma consulta.
    ultimo_signo = {}
    q_signos = db.query(SignosVitales)
    if usar_filtro_sql:
        q_signos = q_signos.filter(SignosVitales.id_paciente.in_(ids_pacientes_filtro))
    for s in q_signos.order_by(SignosVitales.fecha_toma, SignosVitales.id_signos).all():
        consulta = ultima_consulta.get(s.id_paciente)
        if (consulta is not None and s.id_consulta == consulta.id_consulta) or (
            consulta is None and s.id_consulta is None
        ):
            ultimo_signo[s.id_paciente] = s

    # --- Vocabulario de síntomas (columnas) ---
    conceptos = conceptos_override if conceptos_override is not None else db.query(DiccionarioClinico).all()
    sintomas_vocab = {
        c.id_concepto: c.nombre for c in conceptos
        if _sin_tildes(c.categoria) in CATEGORIAS_SINTOMA
    }
    # El catálogo SINTOMA nace cuando se guarda la primera consulta con síntomas.

    # --- Síntomas evaluados en la última consulta de cada paciente ---
    sintomas_por_paciente = {}
    q_detalles = db.query(DetalleConsulta)
    if usar_filtro_sql:
        if consulta_a_paciente:
            q_detalles = q_detalles.filter(DetalleConsulta.id_consulta.in_(list(consulta_a_paciente.keys())))
            detalles = q_detalles.all()
        else:
            detalles = []
    else:
        detalles = q_detalles.all()
    for d in detalles:
        paciente = consulta_a_paciente.get(d.id_consulta)
        if paciente is not None and d.id_concepto in sintomas_vocab:
            sintomas_por_paciente.setdefault(paciente, {})[d.id_concepto] = float(d.presente)

    # --- Antecedentes ---
    antecedentes_vocab = {
        c.id_concepto: c.nombre for c in conceptos
        if _sin_tildes(c.categoria) in CATEGORIAS_ANTECEDENTE
    }
    antecedentes_por_paciente = {}
    q_ant = db.query(PacienteAntecedente)
    if usar_filtro_sql:
        q_ant = q_ant.filter(PacienteAntecedente.id_paciente.in_(ids_pacientes_filtro))
    antecedentes_ordenados = sorted(
        q_ant.all(),
        key=lambda a: (
            consultas_por_id[a.id_consulta].fecha_hora.date()
            if a.id_consulta in consultas_por_id
            and consultas_por_id[a.id_consulta].fecha_hora else date.min,
            a.id_pac_ant,
        ),
    )
    for a in antecedentes_ordenados:
        if a.id_concepto not in antecedentes_vocab:
            continue
        consulta = ultima_consulta.get(a.id_paciente)
        origen = consultas_por_id.get(a.id_consulta) if a.id_consulta is not None else None
        if a.id_consulta is not None and (origen is None or origen.id_paciente != a.id_paciente):
            continue
        if origen and consulta and origen.fecha_hora and consulta.fecha_hora and (
            origen.fecha_hora > consulta.fecha_hora
        ):
            continue
        estado = (a.estado or "").strip().upper()
        if estado in {"SI", "NO"}:
            antecedentes_por_paciente.setdefault(a.id_paciente, {})[a.id_concepto] = float(estado == "SI")
    ids_antecedentes = sorted(antecedentes_vocab)

    # --- Solo pacientes con algún dato clínico ---
    q_pacientes = db.query(Paciente)
    if usar_filtro_sql:
        q_pacientes = q_pacientes.filter(Paciente.id_paciente.in_(ids_pacientes_filtro))
    pacientes = [
        p for p in q_pacientes.order_by(Paciente.id_paciente).all()
        if p.id_paciente in ultimo_signo or p.id_paciente in ultima_consulta
    ]

    ids_sintomas = sorted(sintomas_vocab)
    hoy = date.today()
    n = len(pacientes)
    edad = np.full(n, np.nan)
    sexo = np.full(n, np.nan)
    signos = np.full((n, 3), np.nan)
    sintomas = np.full((n, len(ids_sintomas)), np.nan)
    antecedentes = np.full((n, len(ids_antecedentes)), np.nan)

    for i, p in enumerate(pacientes):
        consulta = ultima_consulta.get(p.id_paciente)
        fecha_referencia = (
            consulta.fecha_hora.date() if consulta and consulta.fecha_hora
            else ultimo_signo[p.id_paciente].fecha_toma if p.id_paciente in ultimo_signo
            and ultimo_signo[p.id_paciente].fecha_toma else hoy
        )
        if p.fecha_nacim:
            edad[i] = (fecha_referencia - p.fecha_nacim).days / 365.25
        sexo[i] = _codificar_sexo(p.sexo)
        s = ultimo_signo.get(p.id_paciente)
        if s:
            signos[i] = [_a_float(s.saturacion_o2), _a_float(s.frec_respiratoria), _a_float(s.temperatura)]
        for j, idc in enumerate(ids_sintomas):
            sintomas[i, j] = sintomas_por_paciente.get(p.id_paciente, {}).get(idc, np.nan)
        for j, idc in enumerate(ids_antecedentes):
            antecedentes[i, j] = antecedentes_por_paciente.get(p.id_paciente, {}).get(idc, np.nan)

    return DatosClustering(
        ids=[p.id_paciente for p in pacientes],
        edad=edad, sexo=sexo, signos=signos, sintomas=sintomas, antecedentes=antecedentes,
        nombres_sintomas=[sintomas_vocab[i] for i in ids_sintomas],
        nombres_antecedentes=[antecedentes_vocab[i] for i in ids_antecedentes],
        ids_sintomas=ids_sintomas,
        ids_antecedentes=ids_antecedentes,
    )


def cargar_datos(db) -> DatosClustering:
    """Une paciente, signos_vitales, consulta/detalle_consulta y paciente_antecedente."""
    return _cargar_datos_de_pacientes(db)


def _contar_pacientes_con_datos_clinicos(db) -> int:
    """Cuenta rápidamente cuántos pacientes tienen al menos una consulta o signo vital."""
    from app.models import Consulta, SignosVitales

    if not hasattr(db, "bind"):
        return len(cargar_datos(db).ids)

    ids_c = {
        int(row[0])
        for row in db.query(Consulta.id_paciente).distinct().all()
        if row[0] is not None
    }
    ids_s = {
        int(row[0])
        for row in db.query(SignosVitales.id_paciente).distinct().all()
        if row[0] is not None
    }
    return len(ids_c | ids_s)


def _seleccionar_filas(datos: DatosClustering, indices: list[int]) -> DatosClustering:
    """Conserva solo los pacientes medoides y el orden del vocabulario."""
    return DatosClustering(
        ids=[datos.ids[i] for i in indices],
        edad=datos.edad[indices],
        sexo=datos.sexo[indices],
        signos=datos.signos[indices],
        sintomas=datos.sintomas[indices],
        antecedentes=datos.antecedentes[indices],
        nombres_sintomas=datos.nombres_sintomas,
        nombres_antecedentes=datos.nombres_antecedentes,
        ids_sintomas=datos.ids_sintomas,
        ids_antecedentes=datos.ids_antecedentes,
    )


def _serializar_medoides(datos: DatosClustering) -> dict:
    """Convierte matrices con valores faltantes en JSON válido para PostgreSQL."""
    def lista(array):
        return np.where(np.isnan(array), None, array.astype(object)).tolist()

    return {
        "ids": datos.ids,
        "edad": lista(datos.edad),
        "sexo": lista(datos.sexo),
        "signos": lista(datos.signos),
        "sintomas": lista(datos.sintomas),
        "antecedentes": lista(datos.antecedentes),
        "nombres_sintomas": datos.nombres_sintomas,
        "nombres_antecedentes": datos.nombres_antecedentes,
        "ids_sintomas": datos.ids_sintomas,
        "ids_antecedentes": datos.ids_antecedentes,
    }


def _deserializar_medoides(payload: dict) -> DatosClustering:
    """Recupera la instantánea sin consultar datos clínicos modificados después."""
    return DatosClustering(
        ids=payload["ids"],
        edad=np.array(payload["edad"], dtype=float),
        sexo=np.array(payload["sexo"], dtype=float),
        signos=np.array(payload["signos"], dtype=float),
        sintomas=np.array(payload["sintomas"], dtype=float),
        antecedentes=np.array(payload["antecedentes"], dtype=float),
        nombres_sintomas=payload["nombres_sintomas"],
        nombres_antecedentes=payload["nombres_antecedentes"],
        ids_sintomas=payload["ids_sintomas"],
        ids_antecedentes=payload["ids_antecedentes"],
    )


def _modelo_vigente(db) -> dict:
    """Carga el modelo desde la base compartida por todas las instancias."""
    from app.models import ClusterModelo

    fila = db.query(ClusterModelo).order_by(ClusterModelo.id_modelo.desc()).first()
    if fila is None:
        raise FileNotFoundError("No hay un modelo de clustering entrenado.")
    modelo = dict(fila.payload)
    if modelo.get("version") != 1:
        raise ValueError("La versión del modelo de clustering no es compatible.")
    modelo["fecha_entrenamiento"] = fila.fecha_entrenamiento
    modelo["pacientes_entrenamiento"] = fila.pacientes_entrenamiento
    modelo["medoides"] = _deserializar_medoides(modelo["medoides"])
    return modelo


# ---------------------------------------------------------------------------
# Paso 7: guardar resultados
# ---------------------------------------------------------------------------

def guardar_resultados(db, datos: DatosClustering, medoides, etiquetas, rangos: dict):
    """
    Crea un cluster_perfil por grupo y un paciente_cluster por paciente.
    No borra nada: cada corrida queda como una nueva fecha, lo que conserva el
    historial. La instantánea de rangos y medoides se guarda en PostgreSQL.
    """
    from app.models import ClusterModelo, ClusterPerfil, PacienteCluster

    ahora = datetime.now()
    try:
        perfiles = []
        for c, fila_medoide in enumerate(medoides):
            perfil = ClusterPerfil(
                nombre_perfil=f"Perfil {c + 1} ({ahora:%Y-%m-%d})",
                fecha_actualizacion=ahora,
                id_paciente_medoid=datos.ids[fila_medoide],
            )
            db.add(perfil)
            perfiles.append(perfil)
        db.flush()  # asigna id_cluster a cada perfil

        for fila, grupo in enumerate(etiquetas):
            db.add(PacienteCluster(
                id_cluster=perfiles[int(grupo)].id_cluster,
                id_paciente=datos.ids[fila],
                fecha_asignacion=ahora.date(),
            ))
        modelo = {
            "version": 1,
            "rangos": rangos,
            "medoides": _serializar_medoides(_seleccionar_filas(datos, list(medoides))),
            "ids_cluster": [perfil.id_cluster for perfil in perfiles],
        }
        db.add(ClusterModelo(
            fecha_entrenamiento=ahora,
            pacientes_entrenamiento=len(datos.ids),
            payload=modelo,
        ))
        db.commit()
    except Exception:
        db.rollback()
        raise


# ---------------------------------------------------------------------------
# Función principal (la que llamaría un endpoint)
# ---------------------------------------------------------------------------

def entrenar_clustering(db, k=None, guardar=True) -> dict:
    """Corre los 7 pasos. Si k es None se elige con la silueta."""
    datos = cargar_datos(db)
    if len(datos.ids) < MIN_PACIENTES:
        raise ValueError(f"Se necesitan al menos {MIN_PACIENTES} pacientes con datos para agrupar.")
    if k is not None and not 2 <= k <= min(K_MAXIMO, len(datos.ids) - 1):
        raise ValueError(f"k debe estar entre 2 y {min(K_MAXIMO, len(datos.ids) - 1)}.")
    rangos = ajustar_rangos(datos)
    D = matriz_gower(datos, rangos=rangos)

    puntajes = {}
    if k is None:
        k, puntajes = elegir_k(D)
    medoides, etiquetas, iteraciones = kmedoids(D, k)

    if guardar:
        guardar_resultados(db, datos, medoides, etiquetas, rangos)

    return {
        "k": k,
        "silueta": silueta(D, etiquetas),
        "siluetas_por_k": puntajes,
        "iteraciones": iteraciones,
        "pacientes": len(datos.ids),
        "medoides": [datos.ids[m] for m in medoides],
        "tamanos": [int((etiquetas == c).sum()) for c in range(k)],
    }


def obtener_asignacion_vigente(db, id_paciente: int):
    """Devuelve la asignación de la corrida más reciente de un paciente."""
    from app.models import ClusterModelo, ClusterPerfil, PacienteCluster

    modelo = db.query(ClusterModelo).order_by(ClusterModelo.id_modelo.desc()).first()
    if modelo is None:
        return None
    return (
        db.query(PacienteCluster)
        .join(ClusterPerfil, PacienteCluster.id_cluster == ClusterPerfil.id_cluster)
        .filter(
            PacienteCluster.id_paciente == id_paciente,
            ClusterPerfil.fecha_actualizacion == modelo.fecha_entrenamiento,
        )
        .order_by(PacienteCluster.id_asignacion.desc())
        .first()
    )


def obtener_perfil_paciente(db, id_paciente: int) -> dict | None:
    """Resume la asignación vigente sin recalcular la distancia del paciente."""
    from app.models import PacienteCluster

    asignacion = obtener_asignacion_vigente(db, id_paciente)
    if asignacion is None:
        return None
    id_cluster = asignacion.id_cluster
    tamano = db.query(func.count(func.distinct(PacienteCluster.id_paciente))).filter(
        PacienteCluster.id_cluster == id_cluster
    ).scalar()
    diagnosticos, total = _diagnosticos_frecuentes(db, id_cluster)
    return {
        "id_paciente": id_paciente,
        "id_cluster": id_cluster,
        "tamano_cluster": int(tamano),
        "confianza": "baja" if tamano < 5 else "normal",
        "pacientes_con_diagnostico": total,
        "diagnosticos_frecuentes": diagnosticos,
    }


def registrar_asignacion(db, id_paciente: int) -> dict:
    """Clasifica y registra una sola asignación por paciente en la corrida vigente."""
    from app.models import PacienteCluster

    existente = obtener_perfil_paciente(db, id_paciente)
    if existente is not None:
        return existente
    datos = _cargar_datos_de_pacientes(db, ids_pacientes_filtro=[id_paciente])
    if id_paciente not in datos.ids:
        raise ValueError("El paciente no tiene datos clínicos para clasificar.")
    fila = datos.ids.index(id_paciente)
    paciente = {
        "edad": float(datos.edad[fila]),
        "sexo": "M" if datos.sexo[fila] == 1 else "F",
        "saturacion_o2": float(datos.signos[fila, 0]),
        "frec_respiratoria": float(datos.signos[fila, 1]),
        "temperatura": float(datos.signos[fila, 2]),
        "sintomas": {
            idc: bool(valor) for idc, valor in zip(datos.ids_sintomas, datos.sintomas[fila])
            if not np.isnan(valor)
        },
        "antecedentes": {
            idc: bool(valor) for idc, valor in zip(datos.ids_antecedentes, datos.antecedentes[fila])
            if not np.isnan(valor)
        },
    }
    resultado = clasificar_paciente(db, paciente)
    try:
        db.add(PacienteCluster(
            id_cluster=resultado["id_cluster"],
            id_paciente=id_paciente,
            fecha_asignacion=date.today(),
        ))
        db.commit()
    except Exception:
        db.rollback()
        raise
    return obtener_perfil_paciente(db, id_paciente)


def reentrenar_si_corresponde(db, lote: int = 20) -> dict | None:
    """Reentrena después de un lote de pacientes incorporados desde la última corrida."""
    if lote < 1:
        raise ValueError("El tamaño del lote debe ser positivo.")
    try:
        modelo = _modelo_vigente(db)
    except FileNotFoundError:
        return None
    entrenados = modelo.get("pacientes_entrenamiento")
    if entrenados is None:
        return None
    if _contar_pacientes_con_datos_clinicos(db) - entrenados >= lote:
        return entrenar_clustering(db)
    return None


def actualizar_clustering_tras_consulta(db, id_paciente: int) -> dict | None:
    """Inicia el modelo al llegar al mínimo; luego asigna y reentrena por lotes."""
    from app.models import ClusterModelo

    if db.query(func.count(ClusterModelo.id_modelo)).scalar() == 0:
        if _contar_pacientes_con_datos_clinicos(db) >= MIN_PACIENTES:
            entrenar_clustering(db)
            return obtener_perfil_paciente(db, id_paciente)
        return None
    resultado = registrar_asignacion(db, id_paciente)
    if reentrenar_si_corresponde(db) is not None:
        return obtener_perfil_paciente(db, id_paciente)
    return resultado


def _datos_paciente_nuevo(paciente: dict, medoides: DatosClustering) -> DatosClustering:
    """Alinea la entrada con el vocabulario de la corrida entrenada."""
    evaluados = paciente.get("sintomas") or {}
    if not isinstance(evaluados, dict):
        raise ValueError("sintomas debe ser un mapa de id_concepto a presente/ausente/no evaluado.")
    sintomas = np.full((1, len(medoides.ids_sintomas)), np.nan)
    for j, id_concepto in enumerate(medoides.ids_sintomas):
        valor = evaluados.get(id_concepto, evaluados.get(str(id_concepto)))
        if valor is not None:
            if not isinstance(valor, bool):
                raise ValueError("Los síntomas evaluados deben tener valores booleanos.")
            sintomas[0, j] = float(valor)

    antecedentes_evaluados = paciente.get("antecedentes") or {}
    if not isinstance(antecedentes_evaluados, dict):
        raise ValueError("antecedentes debe ser un mapa de id_concepto a sí/no/no evaluado.")
    antecedentes = np.full((1, len(medoides.ids_antecedentes)), np.nan)
    for j, id_concepto in enumerate(medoides.ids_antecedentes):
        valor = antecedentes_evaluados.get(id_concepto, antecedentes_evaluados.get(str(id_concepto)))
        if valor is not None:
            if not isinstance(valor, bool):
                raise ValueError("Los antecedentes evaluados deben tener valores booleanos.")
            antecedentes[0, j] = float(valor)
    return DatosClustering(
        ids=[0],
        edad=np.array([_a_float(paciente.get("edad"))]),
        sexo=np.array([_codificar_sexo(paciente.get("sexo"))]),
        signos=np.array([[
            _a_float(paciente.get("saturacion_o2")),
            _a_float(paciente.get("frec_respiratoria")),
            _a_float(paciente.get("temperatura")),
        ]]),
        sintomas=sintomas,
        antecedentes=antecedentes,
        nombres_sintomas=medoides.nombres_sintomas,
        nombres_antecedentes=medoides.nombres_antecedentes,
        ids_sintomas=medoides.ids_sintomas,
        ids_antecedentes=medoides.ids_antecedentes,
    )


def _diagnosticos_frecuentes(
    db, id_cluster: int, excluir_id_paciente: int | None = None
) -> tuple[list[dict], int]:
    """Cuenta la última conclusión específica de cada paciente del grupo."""
    from app.models import Consulta, PacienteCluster

    ultimas = (
        db.query(
            Consulta.id_paciente.label("id_paciente"),
            Consulta.diagnostico_principal.label("diagnostico"),
            func.row_number().over(
                partition_by=Consulta.id_paciente,
                order_by=(Consulta.fecha_hora.desc(), Consulta.id_consulta.desc()),
            ).label("orden"),
        )
        .subquery()
    )
    diagnostico = func.lower(func.trim(ultimas.c.diagnostico))
    cantidad = func.count(func.distinct(PacienteCluster.id_paciente))
    consulta = (
        db.query(diagnostico.label("diagnostico"), cantidad.label("cantidad"))
        .join(PacienteCluster, PacienteCluster.id_paciente == ultimas.c.id_paciente)
        .filter(
            PacienteCluster.id_cluster == id_cluster,
            ultimas.c.orden == 1,
            diagnostico.notin_(("", "otro", "sin_conclusion")),
        )
    )
    if excluir_id_paciente is not None:
        consulta = consulta.filter(PacienteCluster.id_paciente != excluir_id_paciente)
    filas = (
        consulta
        .group_by(diagnostico)
        .order_by(cantidad.desc(), diagnostico)
        .all()
    )
    total = sum(int(fila.cantidad) for fila in filas)
    frecuentes = [
        {
            "diagnostico": fila.diagnostico,
            "pacientes": int(fila.cantidad),
            "porcentaje": round(100 * fila.cantidad / total, 1),
        }
        for fila in filas[:5]
    ] if total else []
    return frecuentes, total


def clasificar_paciente(db, paciente: dict, excluir_id_paciente: int | None = None) -> dict:
    """Asigna un perfil usando únicamente los medoides y rangos entrenados."""
    from app.models import ClusterPerfil, PacienteCluster

    modelo = _modelo_vigente(db)
    fecha_vigente = db.query(func.max(ClusterPerfil.fecha_actualizacion)).scalar()
    if fecha_vigente != modelo["fecha_entrenamiento"]:
        raise RuntimeError("El modelo local no coincide con la última corrida de la base de datos.")

    nuevo = _datos_paciente_nuevo(paciente, modelo["medoides"])
    if (
        np.isnan(nuevo.edad).all()
        and np.isnan(nuevo.sexo).all()
        and np.isnan(nuevo.signos).all()
        and np.isnan(nuevo.sintomas).all()
        and not (nuevo.antecedentes == 1).any()
    ):
        raise ValueError("Se necesita al menos una variable evaluada para clasificar al paciente.")
    distancias = distancia_gower(nuevo, modelo["medoides"], modelo["rangos"])[0]
    posicion = int(np.argmin(distancias))
    id_cluster = int(modelo["ids_cluster"][posicion])
    miembros = (
        db.query(func.count(PacienteCluster.id_asignacion))
        .filter(PacienteCluster.id_cluster == id_cluster)
    )
    if excluir_id_paciente is not None:
        miembros = miembros.filter(PacienteCluster.id_paciente != excluir_id_paciente)
    tamano = miembros.scalar()
    diagnosticos, total_con_diagnostico = _diagnosticos_frecuentes(db, id_cluster, excluir_id_paciente)
    return {
        "id_cluster": id_cluster,
        "distancia_al_medoid": float(distancias[posicion]),
        "tamano_cluster": int(tamano),
        "confianza": "baja" if tamano < 5 else "normal",
        "pacientes_con_diagnostico": total_con_diagnostico,
        "diagnosticos_frecuentes": diagnosticos,
    }


def previsualizar_cluster_desde_consulta(
    db, paciente, datos_consulta, fecha: date | None = None
) -> dict:
    """Compara los datos actuales con los medoides sin guardar asignaciones."""
    from app.models import DiccionarioClinico

    conceptos = db.query(DiccionarioClinico).all()
    vocabulario = {
        (_sin_tildes(c.categoria), _sin_tildes(c.nombre)): c.id_concepto
        for c in conceptos
    }
    sintomas = {}
    for item in datos_consulta.sintomas:
        nombre = _sin_tildes(item.nombre)
        id_concepto = None
        for categoria in CATEGORIAS_SINTOMA:
            id_concepto = vocabulario.get((categoria, nombre))
            if id_concepto is not None:
                break
        if id_concepto is not None:
            sintomas[id_concepto] = item.presente

    respiratorios = datos_consulta.antecedentes.respiratorios
    nombres = {
        "neumonia": "Antecedente de neumonía",
        "insuficiencia_respiratoria": "Antecedente de insuficiencia respiratoria",
        "epoc": "Antecedente de EPOC",
        "asma": "Antecedente de asma",
    }
    antecedentes = {}
    for variable, nombre in nombres.items():
        valor = getattr(respiratorios, variable)
        id_concepto = vocabulario.get(("antecedente_respiratorio", _sin_tildes(nombre)))
        if id_concepto is not None and valor in {"SI", "NO"}:
            antecedentes[id_concepto] = valor == "SI"

    signos = datos_consulta.signos_vitales
    referencia = fecha or date.today()
    entrada = {
        "edad": (referencia - paciente.fecha_nacim).days / 365.25,
        "sexo": paciente.sexo,
        "saturacion_o2": signos.saturacion_o2,
        "frec_respiratoria": signos.frecuencia_respiratoria,
        "temperatura": signos.temperatura,
        "sintomas": sintomas,
        "antecedentes": antecedentes,
    }
    return {
        "id_paciente": paciente.id_paciente,
        **clasificar_paciente(db, entrada, excluir_id_paciente=paciente.id_paciente),
    }


# ---------------------------------------------------------------------------
# Datos inventados para probar sin base de datos
# ---------------------------------------------------------------------------

def datos_demo(n_por_perfil=30, semilla=0):
    """Tres perfiles clínicos simulados. Devuelve (datos, perfil_real_de_cada_paciente)."""
    rng = np.random.default_rng(semilla)
    sintomas_nombres = ["tos", "fiebre", "disnea", "sibilancias", "dolor torácico", "congestión", "esputo"]
    antecedentes_nombres = ["asma", "EPOC", "hipertensión", "tabaquismo"]

    # (edad, SpO2, FR, temperatura, prob. de cada síntoma, prob. de cada antecedente)
    perfiles = [
        (65, 90, 28, 39, [0.9, 0.9, 0.8, 0.1, 0.5, 0.2, 0.8], [0.1, 0.4, 0.5, 0.6]),   # tipo neumonía
        (25, 97, 20, 37, [0.6, 0.1, 0.5, 0.9, 0.1, 0.2, 0.1], [0.8, 0.0, 0.0, 0.1]),   # tipo asma
        (35, 98, 16, 37, [0.4, 0.1, 0.0, 0.0, 0.0, 0.9, 0.1], [0.0, 0.0, 0.1, 0.1]),   # tipo resfrío
    ]

    filas, real = [], []
    for idx, (edad, spo2, fr, temp, p_sint, p_ant) in enumerate(perfiles):
        for _ in range(n_por_perfil):
            filas.append((
                rng.normal(edad, 8),
                rng.integers(0, 2),
                [rng.normal(spo2, 1.5), rng.normal(fr, 2.5), round(rng.normal(temp, 0.6))],  # la BD guarda la temperatura sin decimales
                (rng.random(len(p_sint)) < p_sint).astype(np.uint8),
                (rng.random(len(p_ant)) < p_ant).astype(np.uint8),
            ))
            real.append(idx)

    n = len(filas)
    datos = DatosClustering(
        ids=list(range(1, n + 1)),
        edad=np.array([f[0] for f in filas]),
        sexo=np.array([f[1] for f in filas], dtype=float),
        signos=np.array([f[2] for f in filas], dtype=float),
        sintomas=np.array([f[3] for f in filas]),
        antecedentes=np.array([f[4] for f in filas]),
        nombres_sintomas=sintomas_nombres,
        nombres_antecedentes=antecedentes_nombres,
    )
    return datos, np.array(real)


if __name__ == "__main__":
    datos, real = datos_demo()
    D = matriz_gower(datos)
    k, puntajes = elegir_k(D)
    print("Silueta por k:", {kk: round(v, 3) for kk, v in puntajes.items()})
    print("k elegido:", k)

    medoides, etiquetas, iteraciones = kmedoids(D, k)
    print(f"Convergió en {iteraciones} iteraciones. Medoides (id_paciente): {[datos.ids[m] for m in medoides]}")
    for c in range(k):
        perfiles_reales = np.bincount(real[etiquetas == c], minlength=3)
        print(f"  Grupo {c + 1}: {int((etiquetas == c).sum())} pacientes | perfil real (neumonía/asma/resfrío): {perfiles_reales.tolist()}")
