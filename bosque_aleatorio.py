
import math
from collections import Counter
import random

def entrena_bosque(datos, clase_default, arboles, max_profundidad=None, 
                   acc_nodo=1.0, min_ejemplos=0, variables_seleccionadas=None):
    atributos = list(datos[0].keys())
    atributos.remove(clase_default)

    for i in range(arboles):
