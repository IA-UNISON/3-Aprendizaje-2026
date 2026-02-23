
import math
from collections import Counter
import random

from arboles_numericos import entrena_arbol


####

# En el archivo `bosque_aleatorio.py` desarrolla una función para entrenar busques 
# aleatorios, basándose en el uso de la función `entrena_arbol` del modulo 
# `arboles_numericos.py`. El algoritmo deberá:
#
#  1. Separar los datos en subconjuntos con selección aleatoria con repetición  (para `M` subconjuntos).
#
#  2. Por cada subconjunto, entrenar un árbol con un número limitado de variables en cada nodo. 
#     Un bosque se puede representar como una lista de nodos raíz (árboles).
#    
#  3. Una función para poder hacer predicciones a partir del bosque (lista de nodos raíz).
#
# Puedes usar varias funciones, que separen un problema grande en varios más pequeños y tratables.

####

def entrena_bosque(datos, target, clase_default, M, max_profundidad, 
                   acc_nodo, min_ejemplos, variables_seleccionadas):
    
    bosque = [ ]

    for i in range(M):
        subconjunto = [random.choice(datos) for _ in range(len(datos))]

        arbol = entrena_arbol(subconjunto, target, clase_default, 
                             max_profundidad, acc_nodo, min_ejemplos,
                             variables_seleccionadas)
        bosque.append(arbol)

    return bosque

def predice_bosque(bosque, ejemplo):
    votos = Counter()

    for arbol in bosque:
        prediccion = arbol.predice(ejemplo)
        votos[prediccion] += 1

    voto_ganador = votos.most_common(1)[0][0]
    return  voto_ganador
