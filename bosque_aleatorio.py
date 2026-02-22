"""
Implementación de Bosques Aleatorios utilizando árboles de decisión numéricos
basados en entropía.

Un bosque es una lista de árboles entrenados con:
- Muestreo bootstrap (con reemplazo)
- Selección aleatoria de variables en cada nodo
"""

import random
from collections import Counter

from arboles_numericos import entrena_arbol


# --------------------------------------------------
# Entrenamiento del bosque aleatorio
# --------------------------------------------------

def entrena_bosque(
    datos,
    target,
    M=10,
    max_profundidad=None,
    acc_nodo=1.0,
    min_ejemplos=0,
    variables_seleccionadas=None
):
    """
    Entrena un bosque aleatorio como una lista de árboles.

    Parámetros:
    -----------
    datos: list(dict)
        Conjunto de entrenamiento
    target: str
        Atributo clase
    M: int
        Número de árboles del bosque
    max_profundidad: int o None
        Profundidad máxima de cada árbol
    acc_nodo: float
        Precisión mínima para nodo hoja
    min_ejemplos: int
        Mínimo de ejemplos para dividir
    variables_seleccionadas: int
        Número de variables a considerar por nodo

    Regresa:
    --------
    bosque: list
        Lista de árboles (nodos raíz)
    """

    bosque = []

    for _ in range(M):

        # Bootstrap: muestreo con reemplazo
        muestra = [random.choice(datos) for _ in range(len(datos))]

        # Clase por default
        clases = Counter(d[target] for d in muestra)
        clase_default = clases.most_common(1)[0][0]

        # Entrenar árbol
        arbol = entrena_arbol(
            muestra,
            target,
            clase_default,
            max_profundidad=max_profundidad,
            acc_nodo=acc_nodo,
            min_ejemplos=min_ejemplos,
            variables_seleccionadas=variables_seleccionadas
        )

        bosque.append(arbol)

    return bosque


# --------------------------------------------------
# Predicción con bosque aleatorio
# --------------------------------------------------

def predice_bosque(bosque, datos):
    """
    Realiza predicciones usando votación mayoritaria
    """

    predicciones_finales = []

    for d in datos:
        votos = [arbol.predice(d) for arbol in bosque]
        clase = Counter(votos).most_common(1)[0][0]
        predicciones_finales.append(clase)

    return predicciones_finales