import utileria as ut
import bosque_aleatorio as bn
import os
import random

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
    d['Clase'] = 1 if d['Clase'] == 'M' else 0
    for i in range(1, 14):
        d[f'feature_{i}'] = float(d[f'feature_{i}'])
    del(d['ID'])
