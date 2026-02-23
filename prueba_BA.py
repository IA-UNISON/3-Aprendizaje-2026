import utileria as ut
import bosque_aleatorio as bn
import os
import random

from bosque_aleatorio import entrena_bosque, predice_bosque

# Descarga y descomprime los datos

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data"
archivo = "datos/wine.data"

# Descarga datos
if not os.path.exists("datos"):
    os.makedirs("datos")
if not os.path.exists(archivo):
    ut.descarga_datos(url, archivo)

atributos = ['Clase'] + [f'feature_{i}' for i in range(1, 14)]

# Extrae datos y convierte a numéricos
datos = ut.lee_csv(
    archivo,
    atributos=atributos,
    separador=","
)
for d in datos:
    d['Clase'] = int(d['Clase'])
    for i in range(1, 14):
        d[f'feature_{i}'] = float(d[f'feature_{i}'])

# Selecciona los atributos
target = 'Clase'
atributos = [target] + [f'feature_{i}' for i in range(1, 14)]

# Selecciona un conjunto de entrenamiento y de validación
random.seed(42)
random.shuffle(datos)

N = int(0.8 * len(datos))

entrenar = datos[:N]
validar = datos[N:]

# Evaluación
print("M\tError Validación")
print("-\t----------------")

for variables in [1, 2, 3, 4, 5, 6, 8, 10, 20, 25, 30, 40, 50, 100]:
    bosque = entrena_bosque(entrenar, target, clase_default=1, M=20, 
                            max_profundidad=10, acc_nodo=0.95, min_ejemplos=5,
                            variables_seleccionadas=variables)
    
    errores = 0

    for d in validar:
        pred = predice_bosque(bosque, d)
        if pred != d[target]:
            errores += 1

    error = errores / len(validar)
    
    print(f"{variables}\t{error:.4f}")

print("Fin de la prueba.")


############### Conclusión de pruebas ##################
# 
#
# Para diferentes números de árboles
#
# for M in [1, 5, 10, 20, 50, 100]:
#    bosque = entrena_bosque(entrenar, target, clase_default=1, M=M, 
#                           max_profundidad=10, acc_nodo=0.95, min_ejemplos=5,
#                            variables_seleccionadas=4)
#
# Mientras más árboles, disminuye el error de validación.
# Alrededor de 20 árboles, se estabiliza el error.
#
#
#
# Para diferentes profundidades
#
# for profundidad in [1, 3, 5, 8, 10, 20]:
#    bosque = entrena_bosque(entrenar, target, clase_default=1, M=20, 
#                           max_profundidad=profundidad, acc_nodo=0.95, min_ejemplos=5,
#                            variables_seleccionadas=2)
#
# Mientras más profundidad, disminuye el error de validación.
# En este caso, al tener más de 1 de profundidad, se estabiliza el error.
# Y se desestabiliza con 4 y 5 de profundidad, pero a partir de 6 se estabiliza.
#
#
#
# Para la cantidad de variables de cada nodo
#
# for variables in [1, 2, 3, 4, 5, 6]:
#    bosque = entrena_bosque(entrenar, target, clase_default=1, M=20, 
#                           max_profundidad=10, acc_nodo=0.95, min_ejemplos=5,
#                            variables_seleccionadas=variables)
#
# Mientras más variables, disminuye el error de validación.
# En este caso, al tener más de 1 de variable, se estabiliza el error.
# Pero concantidades de variables más grandes como el 20 por ejemplo, se empieza
# a desestabilizar. 