import numpy as np
from collections import Counter
from arboles_numericos import entrena_arbol
def bootstrap_sample(datos):
    """
    Crea una muestra bootstra de los datos
    
    Parámetros:
    -----------
    datos: list(dict)
        Diccionarios con los datos originales
    Regresa:
    --------
    muestra: list(dict)
        Muestra del mismo tamaño que datos, con reemplazo
    """
    n = len(datos)
    indices = np.random.choice(n, size=n, replace=True)
    return [datos[i] for i in indices]


def entrena_bosque(datos, target, M, max_profundidad=None, 
                   acc_nodo=1.0, min_ejemplos=0, variables_por_nodo=None):
    """
    Entrena un bosque aleatorio 
    
    Parámetros:
    -----------
    datos: list(dict)
        Diccionarios con los datos de entrenamiento
    target: str
        Nombre del atributo objetivo 
    M: int
        Número de arboles en el bosque
    max_profundidad: int
        Profundidad máxima de cada arbol
    acc_nodo: float
        Porcentaje de acierto minimo para considerar un nodo como hoja
    min_ejemplos: int
        Número mínimo de ejemplos para considerar un nodo como hoja
    variables_por_nodo: int
        Número de variables a considerar aleatoriamente en cada nodo.
        
        
    Regresa:
    --------
    bosque: list(NodoN)
        Lista con los nodos raíz de cada árbol del bosque
    """
    if variables_por_nodo is None:
        atributos = list(datos[0].keys())
        atributos.remove(target)
        variables_por_nodo = int(np.sqrt(len(atributos)))
    
    bosque = []
    
    for i in range(M):
        muestra = bootstrap_sample(datos)
        
        clases = Counter(d[target] for d in muestra)
        clase_default = clases.most_common(1)[0][0]
        
        arbol = entrena_arbol(
            muestra,
            target,
            clase_default,
            max_profundidad=max_profundidad,
            acc_nodo=acc_nodo,
            min_ejemplos=min_ejemplos,
            variables_seleccionadas=variables_por_nodo
        )
        
        bosque.append(arbol)
        
        if (i + 1) % 10 == 0:
            print(f"Árboles entrenados: {i + 1}/{M}")
    
    return bosque


def predice_bosque(bosque, instancia):
    """
    Hace una predicción usando el bosque aleatorio 
    
    Parámetros:
    -----------
    bosque: list(NodoN)
        Lista con los nodos raíz de cada árbol
    instancia: dict
        Diccionario con los valores de los atributos de la instancia
        
    Regresa:
    --------
    clase: str
        La clase predicha 
    """
    predicciones = [arbol.prediccion(instancia) for arbol in bosque]
    
    conteo = Counter(predicciones)
    clase_predicha = conteo.most_common(1)[0][0]
    
    return clase_predicha


def predice_bosque_dataset(bosque, datos):
    """
    Hace predicciones para un conjunto de datos completo
    
    Parámetros:
    -----------
    bosque: list(NodoN)
        Lista con los nodos raíz de cada árbol
    datos: list(dict)
        Lista de instancias para predecir
        
    Regresa:
    --------
    predicciones: list
        Lista con las predicciones para cada instancia
    """
    return [predice_bosque(bosque, instancia) for instancia in datos]


def precision_bosque(bosque, datos, target):
    """
    Calcula la precisión del bosque en un conjunto de datos
    
    Parámetros:
    -----------
    bosque: list(NodoN)
        Lista con los nodos raíz de cada árbol
    datos: list(dict)
        Lista de instancias con sus clases reales
    target: str
        Nombre del atributo objetivo
        
    Regresa:
    --------
    accuracy: float
        Porcentaje de aciertos
    """
    predicciones = predice_bosque_dataset(bosque, datos)
    correctos = sum(1 for i, d in enumerate(datos) if predicciones[i] == d[target])
    return correctos / len(datos)