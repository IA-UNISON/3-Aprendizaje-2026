"""
Prueba de Bosques Aleatorios con un conjunto de datos real
Base de datos: Breast Cancer Wisconsin (Diagnostic) - UCI

Se analiza el efecto de:
- Número de árboles
- Profundidad máxima
- Número de variables consideradas en cada nodo
"""

import random

from bosque_aleatorio import entrena_bosque, predice_bosque
from arboles_numericos import evalua_arbol


# --------------------------------------------------
# Carga del dataset wdbc.data
# --------------------------------------------------

def carga_wdbc(nombre_archivo):
    """
    Carga la base de datos wdbc.data y la convierte
    a una lista de diccionarios (formato del proyecto)
    """
    datos = []

    with open(nombre_archivo, "r") as f:
        for linea in f:
            partes = linea.strip().split(",")

            # ID = partes[0] (no se usa)
            clase = partes[1]          # M o B
            valores = list(map(float, partes[2:]))

            instancia = {}
            for i, v in enumerate(valores):
                instancia[f"x{i}"] = v

            instancia["clase"] = clase
            datos.append(instancia)

    return datos


# --------------------------------------------------
# División entrenamiento / prueba
# --------------------------------------------------

def divide_datos(datos, proporcion=0.7):
    random.shuffle(datos)
    n = int(len(datos) * proporcion)
    return datos[:n], datos[n:]


# --------------------------------------------------
# Programa principal
# --------------------------------------------------

def main():

    # 1️⃣ Cargar datos reales
    datos = carga_wdbc("wdbc.data")

    # 2️⃣ Separar entrenamiento y prueba
    datos_train, datos_test = divide_datos(datos)

    # 3️⃣ Parámetros a evaluar
    numeros_arboles = [1, 5, 10, 20]
    profundidades = [3, 5, None]
    variables_por_nodo = [2, 5, 10]

    print("Evaluación de Bosques Aleatorios\n")

    # 4️⃣ Experimentos
    for M in numeros_arboles:
        for profundidad in profundidades:
            for vars_nodo in variables_por_nodo:

                bosque = entrena_bosque(
                    datos_train,
                    target="clase",
                    M=M,
                    max_profundidad=profundidad,
                    variables_seleccionadas=vars_nodo
                )

                predicciones = predice_bosque(bosque, datos_test)
                aciertos = sum(
                    1 for p, d in zip(predicciones, datos_test)
                    if p == d["clase"]
                )
                accuracy = aciertos / len(datos_test)

                print(
                    f"Árboles={M:2d} | "
                    f"Profundidad={str(profundidad):>4} | "
                    f"Vars/nodo={vars_nodo:2d} | "
                    f"Accuracy={accuracy:.4f}"
                )


if __name__ == "__main__":
    main()