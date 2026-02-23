import utileria as ut
import arboles_numericos as an
import bosque_aleatorio as ba
import os
import random
import matplotlib.pyplot as plt

# Descarga y descomprime los datos

url = "https://archive.ics.uci.edu/static/public/51/internet+advertisements.zip"
archivo = "datos/ads.zip"
archivo_datos = "datos/ad.data"

if not os.path.exists("datos"):
    os.makedirs("datos")
if not os.path.exists(archivo):
    ut.descarga_datos(url, archivo)
    ut.descomprime_zip(archivo)

# Leer datos manualmente 
datos = []
with open(archivo_datos, 'r') as f:
    for linea in f:
        linea = linea.strip()
        if not linea:
            continue
        
        valores = linea.split(',')
        instancia = {}
        
        for i in range(len(valores) - 1):
            val = valores[i].strip()
            if val == '?' or val == '   ?':
                val = 0.0
            else:
                try:
                    val = float(val)
                except:
                    val = 0.0
            instancia[f'attr_{i}'] = val
        
        clase = valores[-1].strip()
        instancia['clase'] = clase
        
        datos.append(instancia)

print(f"Total de instancias cargadas: {len(datos)}")
print(f"Total de atributos: {len(datos[0]) - 1}")

# Contar clases
from collections import Counter
clases = Counter(d['clase'] for d in datos)
print(f"Distribución de clases: {dict(clases)}")

# Definir target
target = 'clase'

# Dividir datos en entrenamiento y validación
random.seed(42)
random.shuffle(datos)
#El bueno
#N = int(0.7 * len(datos))
#prueba corta 
N = 200
datos_entrenamiento = datos[:N]
datos_validacion = datos[N:]

print(f"\nDatos de entrenamiento: {len(datos_entrenamiento)}")
print(f"Datos de validación: {len(datos_validacion)}")

# Calcular clase por defecto
clase_default = clases.most_common(1)[0][0]

# =============================================================================
# 2. EXPERIMENTO 1: VARIAR NÚMERO DE ÁRBOLES (M)
# =============================================================================

print("\n" + "="*70)
print("EXPERIMENTO 1: Variando número de árboles (M)")
print("="*70)

lista_M = [1, 5, 10]
errores_M = []

for M in lista_M:
    print(f"\nEntrenando bosque con M={M} árboles...")
    
    bosque = ba.entrena_bosque(
        datos_entrenamiento,
        target,
        M,
        max_profundidad=10,
        variables_por_nodo=40  
    )
    
    acc_train = ba.precision_bosque(bosque, datos_entrenamiento, target)
    acc_val = ba.precision_bosque(bosque, datos_validacion, target)
    
    errores_M.append((M, acc_train, acc_val))
    print(f"  Accuracy entrenamiento: {acc_train:.4f}")
    print(f"  Accuracy validación:    {acc_val:.4f}")

# Mostrar resultados
print('\n' + 'M'.center(10) + 'Acc_train'.center(20) + 'Acc_val'.center(20))
print('-' * 50)
for M, acc_train, acc_val in errores_M:
    print(
        f'{M}'.center(10) 
        + f'{acc_train:.4f}'.center(20) 
        + f'{acc_val:.4f}'.center(20)
    )
print('-' * 50)

# Graficar
plt.style.use('ggplot')

plt.figure(figsize=(10, 6))
Ms, acc_trains, acc_vals = zip(*errores_M)
plt.plot(Ms, acc_trains, 'o-', label='Entrenamiento', linewidth=2, markersize=8)
plt.plot(Ms, acc_vals, 's-', label='Validación', linewidth=2, markersize=8)
plt.xlabel('Número de Árboles (M)', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title('Efecto del Número de Árboles en el Bosque', fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('experimento_M.png', dpi=150)
plt.show()

# =============================================================================
# 3. EXPERIMENTO 2: VARIAR PROFUNDIDAD MÁXIMA
# =============================================================================

print("\n" + "="*70)
print("EXPERIMENTO 2: Variando profundidad máxima")
print("="*70)

lista_prof = [3, 5, 10, None]
errores_prof = []

for prof in lista_prof:
    prof_str = "Sin límite" if prof is None else str(prof)
    print(f"\nEntrenando bosque con profundidad={prof_str}...")
    
    bosque = ba.entrena_bosque(
        datos_entrenamiento,
        target,
        M=10,
        max_profundidad=prof,
        variables_por_nodo =40
    )
    
    acc_train = ba.precision_bosque(bosque, datos_entrenamiento, target)
    acc_val = ba.precision_bosque(bosque, datos_validacion, target)
    
    errores_prof.append((prof, acc_train, acc_val))
    print(f"  Accuracy entrenamiento: {acc_train:.4f}")
    print(f"  Accuracy validación:    {acc_val:.4f}")

# Mostrar resultados
print('\n' + 'Profundidad'.center(15) + 'Acc_train'.center(20) + 'Acc_val'.center(20))
print('-' * 55)
for prof, acc_train, acc_val in errores_prof:
    prof_str = "None" if prof is None else str(prof)
    print(
        f'{prof_str}'.center(15) 
        + f'{acc_train:.4f}'.center(20) 
        + f'{acc_val:.4f}'.center(20)
    )
print('-' * 55)

# Graficar
plt.figure(figsize=(10, 6))
x_labels = [str(p) if p else "None" for p in lista_prof]
x_pos = range(len(lista_prof))
_, acc_trains, acc_vals = zip(*errores_prof)
plt.plot(x_pos, acc_trains, 'o-', label='Entrenamiento', linewidth=2, markersize=8)
plt.plot(x_pos, acc_vals, 's-', label='Validación', linewidth=2, markersize=8)
plt.xticks(x_pos, x_labels)
plt.xlabel('Profundidad Máxima', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title('Efecto de la Profundidad Máxima de los Árboles', fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('experimento_profundidad.png', dpi=150)
plt.show()

# =============================================================================
# 4. EXPERIMENTO 3: VARIAR VARIABLES POR NODO
# =============================================================================

print("\n" + "="*70)
print("EXPERIMENTO 3: Variando número de variables por nodo")
print("="*70)

lista_vars = [5, 20, 80]
errores_vars = []

for vars_nodo in lista_vars:
    print(f"\nEntrenando bosque con {vars_nodo} variables por nodo...")
    
    bosque = ba.entrena_bosque(
        datos_entrenamiento,
        target,
        M=10,
        max_profundidad=10,
        variables_por_nodo=vars_nodo
    )
    
    acc_train = ba.precision_bosque(bosque, datos_entrenamiento, target)
    acc_val = ba.precision_bosque(bosque, datos_validacion, target)
    
    errores_vars.append((vars_nodo, acc_train, acc_val))
    print(f"  Accuracy entrenamiento: {acc_train:.4f}")
    print(f"  Accuracy validación:    {acc_val:.4f}")

# Mostrar resultados
print('\n' + 'Variables'.center(15) + 'Acc_train'.center(20) + 'Acc_val'.center(20))
print('-' * 55)
for vars_nodo, acc_train, acc_val in errores_vars:
    print(
        f'{vars_nodo}'.center(15) 
        + f'{acc_train:.4f}'.center(20) 
        + f'{acc_val:.4f}'.center(20)
    )
print('-' * 55)

# Graficar
plt.figure(figsize=(10, 6))
vars_list, acc_trains, acc_vals = zip(*errores_vars)
plt.plot(vars_list, acc_trains, 'o-', label='Entrenamiento', linewidth=2, markersize=8)
plt.plot(vars_list, acc_vals, 's-', label='Validación', linewidth=2, markersize=8)
plt.xlabel('Número de Variables por Nodo', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title('Efecto del Número de Variables Consideradas por Nodo', fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('experimento_variables.png', dpi=150)
plt.show()

print("\n" + "="*70)
print("EXPERIMENTOS COMPLETADOS")
print("Gráficas guardadas:")
print("  - experimento_M.png")
print("  - experimento_profundidad.png")
print("  - experimento_variables.png")
print("="*70)