"""
Clustering de pacientes con K-Medoids (PAM) y distancia de Gower.

Sigue el diagrama de flujo del proyecto:
  1. Consultar y consolidar datos     -> cargar_datos()
  2. Transformar y armar vectores     -> cargar_datos() / datos_demo()
  3. Definir k y medoides iniciales   -> elegir_k() / _medoides_iniciales()
  4. Calcular distancias y asignar    -> matriz_gower() / _asignar()
  5. Elegir nuevo medoide por grupo   -> _actualizar_medoides()
  6. ¿Cambió algún medoide?           -> bucle de kmedoids()
  7. Guardar resultados               -> guardar_resultados()

Solo necesita numpy. El algoritmo (matriz_gower, kmedoids, elegir_k) no usa la
base de datos, así que se puede probar sin conexión:

    python -m app.services.clustering_kmeans
"""
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np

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
CATEGORIAS_SINTOMA = {"sintoma", "síntoma", "sintomas", "síntomas"}

K_MAXIMO = 8           # mayor k que se prueba en elegir_k()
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
    sintomas: np.ndarray         # (n, m) 0/1 síntoma presente
    antecedentes: np.ndarray     # (n, p) 0/1 antecedente registrado
    nombres_sintomas: list
    nombres_antecedentes: list


# ---------------------------------------------------------------------------
# Distancia de Gower (paso 4)
# ---------------------------------------------------------------------------

def _distancia_bloque_numerico(columnas, es_categorica):
    """Gower para columnas numéricas/categóricas. NaN donde no hay nada comparable."""
    n = len(columnas[0])
    suma = np.zeros((n, n))
    comparables = np.zeros((n, n))

    for x, categorica in zip(columnas, es_categorica):
        valido = ~np.isnan(x)
        if valido.sum() < 2:
            continue
        if categorica:
            d = (x[:, None] != x[None, :]).astype(float)       # 0 si igual, 1 si distinto
        else:
            rango = np.nanmax(x) - np.nanmin(x)
            if rango == 0:
                continue
            d = np.abs(x[:, None] - x[None, :]) / rango        # diferencia normalizada 0..1
        ok = valido[:, None] & valido[None, :]
        suma += np.where(ok, d, 0.0)
        comparables += ok

    with np.errstate(invalid="ignore", divide="ignore"):
        D = suma / comparables
    D[comparables == 0] = np.nan
    return D


def _distancia_jaccard(B):
    """Gower para binarias asimétricas: que ambos NO tengan un síntoma no los acerca."""
    B = B.astype(float)
    interseccion = B @ B.T
    s = B.sum(axis=1)
    union = s[:, None] + s[None, :] - interseccion
    with np.errstate(invalid="ignore", divide="ignore"):
        D = 1.0 - interseccion / union
    D[union == 0] = np.nan   # ninguno de los dos tiene nada marcado: no hay qué comparar
    return D


def matriz_gower(datos: DatosClustering, pesos=PESOS) -> np.ndarray:
    """Matriz (n x n) de distancias entre pacientes, de 0 (idénticos) a 1 (nada en común)."""
    bloques = {
        "demografico": _distancia_bloque_numerico([datos.edad, datos.sexo], [False, True]),
        "signos": _distancia_bloque_numerico(
            [datos.signos[:, j] for j in range(datos.signos.shape[1])], [False] * datos.signos.shape[1]
        ),
        "sintomas": _distancia_jaccard(datos.sintomas),
        "antecedentes": _distancia_jaccard(datos.antecedentes),
    }

    n = len(datos.ids)
    suma = np.zeros((n, n))
    peso_total = np.zeros((n, n))
    for nombre, Db in bloques.items():
        ok = ~np.isnan(Db)
        suma += np.where(ok, Db * pesos[nombre], 0.0)
        peso_total += np.where(ok, pesos[nombre], 0.0)

    # Si dos pacientes no tienen ningún dato comparable, se consideran lejanos (1.0)
    D = np.where(peso_total > 0, suma / np.where(peso_total > 0, peso_total, 1.0), 1.0)
    np.fill_diagonal(D, 0.0)
    return D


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
    if n < 3:
        raise ValueError("Se necesitan al menos 3 pacientes con datos para agrupar.")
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
    return (texto or "").strip().lower()


def _a_float(valor):
    return float("nan") if valor is None else float(valor)


def cargar_datos(db) -> DatosClustering:
    """Une paciente, signos_vitales, consulta/detalle_consulta y paciente_antecedente."""
    from app.models import (
        Consulta, DetalleConsulta, DiccionarioClinico, Paciente,
        PacienteAntecedente, SignosVitales,
    )

    # --- Signos vitales: el registro más reciente de cada paciente ---
    ultimo_signo = {}
    filas = db.query(SignosVitales).order_by(SignosVitales.fecha_toma, SignosVitales.id_signos).all()
    for s in filas:
        ultimo_signo[s.id_paciente] = s

    # --- Consulta más reciente de cada paciente ---
    ultima_consulta = {}
    for c in db.query(Consulta).order_by(Consulta.fecha_hora, Consulta.id_consulta).all():
        ultima_consulta[c.id_paciente] = c.id_consulta
    consulta_a_paciente = {idc: idp for idp, idc in ultima_consulta.items()}

    # --- Vocabulario de síntomas (columnas) ---
    conceptos = db.query(DiccionarioClinico).all()
    sintomas_vocab = {
        c.id_concepto: c.nombre for c in conceptos
        if _sin_tildes(c.categoria) in CATEGORIAS_SINTOMA
    }
    if not sintomas_vocab:
        categorias = sorted({c.categoria for c in conceptos})
        raise ValueError(
            "No hay conceptos de síntomas en diccionario_clinico. "
            f"Categorías encontradas: {categorias}. Ajusta CATEGORIAS_SINTOMA."
        )

    # --- Síntomas presentes en la última consulta de cada paciente ---
    sintomas_por_paciente = {}
    detalles = db.query(DetalleConsulta).filter(DetalleConsulta.presente.is_(True)).all()
    for d in detalles:
        paciente = consulta_a_paciente.get(d.id_consulta)
        if paciente is not None and d.id_concepto in sintomas_vocab:
            sintomas_por_paciente.setdefault(paciente, set()).add(d.id_concepto)

    # --- Antecedentes ---
    nombre_concepto = {c.id_concepto: c.nombre for c in conceptos}
    antecedentes_por_paciente = {}
    for a in db.query(PacienteAntecedente).all():
        antecedentes_por_paciente.setdefault(a.id_paciente, set()).add(a.id_concepto)
    antecedentes_vocab = sorted({c for s in antecedentes_por_paciente.values() for c in s})

    # --- Solo pacientes con algún dato clínico ---
    pacientes = [
        p for p in db.query(Paciente).order_by(Paciente.id_paciente).all()
        if p.id_paciente in ultimo_signo or p.id_paciente in ultima_consulta
    ]

    ids_sintomas = sorted(sintomas_vocab)
    hoy = date.today()
    n = len(pacientes)
    edad = np.full(n, np.nan)
    sexo = np.full(n, np.nan)
    signos = np.full((n, 3), np.nan)
    sintomas = np.zeros((n, len(ids_sintomas)), dtype=np.uint8)
    antecedentes = np.zeros((n, len(antecedentes_vocab)), dtype=np.uint8)

    for i, p in enumerate(pacientes):
        if p.fecha_nacim:
            edad[i] = (hoy - p.fecha_nacim).days / 365.25
        if p.sexo is not None:
            sexo[i] = 1.0 if p.sexo else 0.0
        s = ultimo_signo.get(p.id_paciente)
        if s:
            signos[i] = [_a_float(s.saturacion_o2), _a_float(s.frec_respiratoria), _a_float(s.temperatura)]
        for j, idc in enumerate(ids_sintomas):
            if idc in sintomas_por_paciente.get(p.id_paciente, ()):
                sintomas[i, j] = 1
        for j, idc in enumerate(antecedentes_vocab):
            if idc in antecedentes_por_paciente.get(p.id_paciente, ()):
                antecedentes[i, j] = 1

    return DatosClustering(
        ids=[p.id_paciente for p in pacientes],
        edad=edad, sexo=sexo, signos=signos, sintomas=sintomas, antecedentes=antecedentes,
        nombres_sintomas=[sintomas_vocab[i] for i in ids_sintomas],
        nombres_antecedentes=[nombre_concepto[i] for i in antecedentes_vocab],
    )


# ---------------------------------------------------------------------------
# Paso 7: guardar resultados
# ---------------------------------------------------------------------------

def guardar_resultados(db, datos: DatosClustering, medoides, etiquetas):
    """
    Crea un cluster_perfil por grupo y un paciente_cluster por paciente.
    No borra nada: cada corrida queda como una nueva fecha, lo que conserva el
    historial (la asignación vigente de un paciente es la de fecha más reciente).
    """
    from app.models import ClusterPerfil, PacienteCluster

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
    D = matriz_gower(datos)

    puntajes = {}
    if k is None:
        k, puntajes = elegir_k(D)
    medoides, etiquetas, iteraciones = kmedoids(D, k)

    if guardar:
        guardar_resultados(db, datos, medoides, etiquetas)

    return {
        "k": k,
        "silueta": silueta(D, etiquetas),
        "siluetas_por_k": puntajes,
        "iteraciones": iteraciones,
        "pacientes": len(datos.ids),
        "medoides": [datos.ids[m] for m in medoides],
        "tamanos": [int((etiquetas == c).sum()) for c in range(k)],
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
