import utileria as ut
import bosque_aleatorio as ba
import os
import random

url = "https://archive.ics.uci.edu/static/public/109/wine.zip"
archivo = "datos/wine.zip"
archivo_datos = "datos/wine.data"
atributos = [
    'class', 'Alcohol', 'Malic_acid', 'Ash', 'Alcalinity_of_ash',
    'Magnesium', 'Total_phenols', 'Flavanoids', 'Nonflavanoid_phenols',
    'Proanthocyanins', 'Color_intensity', 'Hue', 'OD280_OD315', 'Proline'
]
target = 'class'

if not os.path.exists('datos'):
    os.makedirs('datos')
if not os.path.exists(archivo):
    ut.descarga_datos(url, archivo)
    ut.descomprime_zip(archivo)

#convertimos a datos numericos
datos = ut.lee_csv(archivo_datos, atributos=atributos, separador=',')
for d in datos:
    for k in d:
        if k != target:
            d[k] = float(d[k])

random.seed(42)
random.shuffle(datos)
N = int(0.8 * len(datos))
datos_entrenamiento = datos[:N]
datos_validacion = datos[N:]
 
clase_default = max(set(d[target] for d in datos_entrenamiento),
                    key=lambda c: sum(1 for d in datos_entrenamiento if d[target] == c))

#numero de arboles
print('Efecto del numero de arboles (prof=5, k=4)')
print('M'.center(10) + 'Ein'.center(15) + 'Eout'.center(15))
print('-' * 40)
for M in [1, 5, 10, 25, 50, 100]:
    bosque = ba.entrena_bosque(datos_entrenamiento, target, clase_default,
                               n_arboles=M, max_profundidad=5,
                               variables_seleccionadas=4)
    ein  = ba.evalua_bosque(bosque, datos_entrenamiento, target)
    eout = ba.evalua_bosque(bosque, datos_validacion, target)
    print(f'{M}'.center(10) + f'{ein:.4f}'.center(15) + f'{eout:.4f}'.center(15))
print('-' * 40 + '\n')

#progundidad maxima
print('Efecto de la profundidad maxima (M=50, k=4)')
print('prof'.center(10) + 'Ein'.center(15) + 'Eout'.center(15))
print('-' * 40)
for prof in [1, 3, 5, 8, None]:
    bosque = ba.entrena_bosque(datos_entrenamiento, target, clase_default,
                               n_arboles=50, max_profundidad=prof,
                               variables_seleccionadas=4)
    ein  = ba.evalua_bosque(bosque, datos_entrenamiento, target)
    eout = ba.evalua_bosque(bosque, datos_validacion, target)
    print(f'{prof}'.center(10) + f'{ein:.4f}'.center(15) + f'{eout:.4f}'.center(15))
print('-' * 40 + '\n')

#variables por nodo
print('Efecto de variables por nodo (M=50, prof=5)')
print('k'.center(10) + 'Ein'.center(15) + 'Eout'.center(15))
print('-' * 40)
for k in [1, 2, 4, 6, 9, 13, None]:
    bosque = ba.entrena_bosque(datos_entrenamiento, target, clase_default,
                               n_arboles=50, max_profundidad=5,
                               variables_seleccionadas=k)
    ein  = ba.evalua_bosque(bosque, datos_entrenamiento, target)
    eout = ba.evalua_bosque(bosque, datos_validacion, target)
    print(f'{k}'.center(10) + f'{ein:.4f}'.center(15) + f'{eout:.4f}'.center(15))
print('-' * 40 + '\n')