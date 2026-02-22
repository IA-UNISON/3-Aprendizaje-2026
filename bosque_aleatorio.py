import random
from collections import Counter
from arboles_numericos import entrena_arbol

def entrena_bosque(
    datos,
    target,
    clase_default,
    n_arboles,
    max_profundidad,
    variables_seleccionadas
):
    bosque = [] #Aqui se quedaran guardados los arboles
    total_datos = len(datos) #Numero de instancias

    for i in range(n_arboles):
        muestra = []

        for j in range(total_datos):
            ejemplo = random.choice(datos) #Permitimos la repeticion
            muestra.append(ejemplo)

        #Entrenamos un arbol
        arbol = entrena_arbol(
            muestra,
            target,
            clase_default,
            max_profundidad=max_profundidad,
            variables_seleccionadas=variables_seleccionadas
        )

        #Guardamos el arbol en el bosque
        bosque.append(arbol)

    return bosque

def predice_bosque(bosque, datos):
    predicciones_finales = []

    for dato in datos:
        votos= []

        for arbol in bosque:
            clase = arbol.predice(dato)
            votos.append(clase)

        clase_final = Counter(votos).most_common(1)[0][0]
        predicciones_finales.append(clase_final)

    return predicciones_finales

def evalua_bosque(bosque, datos, target):
    predicciones = predice_bosque(bosque, datos)
    aciertos = 0

    for i in range(len(datos)):
        if predicciones[i] == datos[i][target]:
            aciertos += 1

    accuracy = aciertos / len(datos)
    return accuracy