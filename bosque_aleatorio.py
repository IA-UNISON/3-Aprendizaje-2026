"""
Implementación de Bosques Aleatorios basada en árboles de decisión numéricos.

Un bosque se representa como una lista de árboles (nodos raíz).
Cada árbol se entrena con un subconjunto bootstrap de los datos y
con un número limitado de variables consideradas en cada nodo.
"""

__author__ = "Tu Nombre"
__date__ = "Febrero 2026"

import random
from collections import Counter
from arboles_numericos import entrena_arbol


def bootstrap(datos):
    """
    Genera un subconjunto bootstrap (muestreo con reemplazo)
    del mismo tamaño que el conjunto original.
    """
    return [random.choice(datos) for _ in range(len(datos))]


def entrena_bosque(
    datos,
    target,
    n_arboles=10,
    max_profundidad=None,
    variables_por_nodo=None,
    acc_nodo=1.0,
    min_ejemplos=0
):
    """
    Entrena un bosque aleatorio.

    Parámetros:
    -----------
    datos : list(dict)
        Conjunto de datos de entrenamiento
    target : str
        Nombre del atributo objetivo
    n_arboles : int
        Número de árboles en el bosque
    max_profundidad : int o None
        Profundidad máxima de cada árbol
    variables_por_nodo : int o None
        Número de variables a considerar en cada nodo
    acc_nodo : float
        Precisión mínima para considerar un nodo como hoja
    min_ejemplos : int
        Número mínimo de ejemplos para dividir un nodo

    Regresa:
    --------
    bosque : list
        Lista de árboles (nodos raíz)
    """

    bosque = []

    for _ in range(n_arboles):
        # Crear subconjunto bootstrap
        datos_bootstrap = bootstrap(datos)

        # Clase por default (mayoría)
        clases = Counter(d[target] for d in datos_bootstrap)
        clase_default = clases.most_common(1)[0][0]

        # Entrenar árbol individual
        arbol = entrena_arbol(
            datos_bootstrap,
            target,
            clase_default,
            max_profundidad=max_profundidad,
            acc_nodo=acc_nodo,
            min_ejemplos=min_ejemplos,
            variables_seleccionadas=variables_por_nodo
        )

        bosque.append(arbol)

    return bosque


def predice_bosque(bosque, datos):
    """
    Realiza predicciones usando votación mayoritaria.
    """
    predicciones_finales = []

    for instancia in datos:
        votos = [arbol.predice(instancia) for arbol in bosque]
        clase_mayoritaria = Counter(votos).most_common(1)[0][0]
        predicciones_finales.append(clase_mayoritaria)

    return predicciones_finales


def evalua_bosque(bosque, datos, target):
    """
    Evalúa la precisión del bosque aleatorio.
    """
    predicciones = predice_bosque(bosque, datos)
    aciertos = sum(
        1 for p, d in zip(predicciones, datos) if p == d[target]
    )
    return aciertos / len(datos)