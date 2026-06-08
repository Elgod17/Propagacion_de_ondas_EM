### VERSION OPTIMIZADA
### CODIGO PARA SIMULAR ONDAS ELECTROMAGNÉTICAS EN 1D CON FDTD USANDO VECTORIZACION

import numpy as np
import random  
import matplotlib
matplotlib.use('TkAgg')  # o prueba 'Agg' si no vas a mostrar ventanas
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import csv
from scipy.optimize import curve_fit
from numba import njit
import concurrent.futures
executor = concurrent.futures.ProcessPoolExecutor()
import plotly.graph_objects as go



# froma alternativa de muestrear cada m pasos
#ext = ext[::m]
#hyt = hyt[::m]


def onda_cavidad(ex, hy, N, T, l, m):
    """"
    Esto resuelve las ecuaciones de Maxwell en el vacío para una onda propagandose en z
    ex y hy son los campos E y H iniciales, 
    N es el número de puntos espaciales, T el número de pasos temporales,
    l es la longitud de la cavidad y m es el numero de pasos temporales
    que hay entre muestra y muestra de los campos.
    """
    ##se define la malla espacial
    x = np.linspace(0, l, N)

    ## se define el número de pasos temporales que vamos a muestrear
    Tsim = int(T / m)

    ## se definen los arrays de arrays que van a almacenar los campos EM en cada paso temporal
    ext = np.zeros((Tsim,N))
    hyt = np.zeros((Tsim,N))
    ext[0] = ex
    hyt[0] = hy

    ## Aqui se resuelven las ecuaciones de Maxwell en el vacío para cada paso temporal
    for i in range(1, T):

        ex[1:N-1] = ex[1:N-1] + 0.5 * (hy[0:N-2] - hy[1:N-1])

        # esto es para generar un pulso gaussiano en el centro de la cavidad y es opcional
        #t0 = 200
        #spread = 5
        #pulse = np.exp(-0.5 * ((t0- i) / spread) ** 2)
        #ex[int(N/2)] = pulse

        hy[0:N-2] = hy[0:N-2] + 0.5 * (ex[0:N-2] - ex[1:N-1])


        ## Aqui se muestrean los campos cada m pasos temporales
        if i % m == 0:
            isim = i // m
            ext[isim] = ex.copy()
            hyt[isim] = hy.copy()

    return x, ext, hyt



def onda_espacio_libre(ex, hy, N, T, l, m):
    """"
    Esto resuelve las ecuaciones de Maxwell en el vacío para una onda propagandose en z
    ex y hy son los campos E y H iniciales, 
    N es el número de puntos espaciales, T el número de pasos temporales,
    l es la longitud de la cavidad y m es el numero de pasos temporales
    que hay entre muestra y muestra de los campos.
    """
    ## se define la malla espacial
    x = np.linspace(0, l, N)

    ## se define el número de pasos temporales que vamos a muestrear
    Tsim = int(T / m)

    ## se definen los arrays que van a almacenar los campos EM en cada paso temporal
    ext = np.zeros((Tsim, N))
    hyt = np.zeros((Tsim, N))
    ext[0] = ex.copy()
    hyt[0] = hy.copy()

    # --- VARIABLES DE MEMORIA PARA LA FRONTERA ABSORBENTE (SULLIVAN) ---
    # Guardarán los valores de ex de 1 y 2 pasos de tiempo en el pasado
    ex_low_m1 = 0.0
    ex_low_m2 = 0.0
    ex_high_m1 = 0.0
    ex_high_m2 = 0.0

    ## Aquí se resuelven las ecuaciones de Maxwell en el vacío para cada paso temporal
    for i in range(1, T):

        # 1. Se calcula el campo eléctrico en el interior de la matriz
        ex[1:N] = ex[1:N] + 0.5 * (hy[0:N-1] - hy[1:N])

        # 2. SE APLICAN LAS FRONTERAS ABSORBENTES 
        # Borde izquierdo
        ex[0] = ex_low_m2
        ex_low_m2 = ex_low_m1
        ex_low_m1 = ex[1]
        
        # Borde derecho
        ex[N-1] = ex_high_m2
        ex_high_m2 = ex_high_m1
        ex_high_m1 = ex[N-2]

        # (Opcional) Generar un pulso gaussiano en el centro
        # t0 = 200
        # spread = 5
        # pulse = np.exp(-0.5 * ((t0 - i) / spread) ** 2)
        # ex[int(N/2)] = pulse

        # 3. Se calcula el campo magnético
        # IMPORTANTE: Corregí el inicio del rango de 1 a 0.
        hy[0:N-1] = hy[0:N-1] + 0.5 * (ex[0:N-1] - ex[1:N])
        

        ## Aquí se muestrean los campos cada m pasos temporales (submuestreo)
        if i % m == 0:
            isim = i // m

            ext[isim] = ex.copy()
            hyt[isim] = hy.copy()

    return x, ext, hyt




def onda_dielectrico(ex, hy, N, T, l, m, eps_r):
    """"
    Esto resuelve las ecuaciones de Maxwell en el vacío para una onda propagandose en z
    ex y hy son los campos E y H iniciales, 
    N es el número de puntos espaciales, T el número de pasos temporales,
    l es la longitud de la cavidad y m es el numero de pasos temporales
    que hay entre muestra y muestra de los campos.
    """
    ## se define la malla espacial
    x = np.linspace(0, l, N)

    ## se define el número de pasos temporales que vamos a muestrear
    Tsim = int(T / m)

    ## se definen los arrays que van a almacenar los campos EM en cada paso temporal
    ext = np.zeros((Tsim, N))
    hyt = np.zeros((Tsim, N))
    ext[0] = ex.copy()
    hyt[0] = hy.copy()

    # --- VARIABLES DE MEMORIA PARA LA FRONTERA ABSORBENTE (SULLIVAN) ---
    # Guardarán los valores de ex de 1 y 2 pasos de tiempo en el pasado
    ex_low_m1 = 0.0
    ex_low_m2 = 0.0
    ex_high_m1 = 0.0
    ex_high_m2 = 0.0


    eps = np.ones(N)
    
    eps[0:N//2] = 1
    eps[N//2:] = 1/eps_r

    ## Aquí se resuelven las ecuaciones de Maxwell en el vacío para cada paso temporal
    for i in range(1, T):

        # 1. Se calcula el campo eléctrico en el interior de la matriz
        ex[1:N] = ex[1:N] + 0.5 * eps[1:N] * (hy[0:N-1] - hy[1:N])

        # 2. SE APLICAN LAS FRONTERAS ABSORBENTES 
        # Borde izquierdo
        ex[0] = ex_low_m2
        ex_low_m2 = ex_low_m1
        ex_low_m1 = ex[1]
        
        # Borde derecho
        ex[N-1] = ex_high_m2
        ex_high_m2 = ex_high_m1
        ex_high_m1 = ex[N-2]

        # (Opcional) Generar un pulso gaussiano en el centro
        # t0 = 200
        # spread = 5
        # pulse = np.exp(-0.5 * ((t0 - i) / spread) ** 2)
        # ex[int(N/2)] = pulse

        # 3. Se calcula el campo magnético
        # IMPORTANTE: Corregí el inicio del rango de 1 a 0.
        hy[0:N-1] = hy[0:N-1] + 0.5 * (ex[0:N-1] - ex[1:N])
        

        ## Aquí se muestrean los campos cada m pasos temporales (submuestreo)
        if i % m == 0:
            isim = i // m

            ext[isim] = ex.copy()
            hyt[isim] = hy.copy()

    return x, ext, hyt




# numero de puntos de la malla espacial N y temporal T
N = 1000
T = 1000

x = np.linspace(0, 10, N)

# campos gaussianos iniciales
#ex = np.exp(-0.5 * (x - 5) ** 2)
#hy = np.exp(-0.5 * (x - 5) ** 2)




#ex = np.exp(-0.5 * ((x - 2)*5) ** 2)


# campos nulos iniciales. Tener los dos campos iniciales igual a cero solo tiene sentido 
# si se activa el pulso gaussiano en el centro de la cavidad, sino no se va a propagar nada
ex = np.zeros(N)
hy = np.zeros(N)

# longitud de la malla
l = 10

# numero de pasos temporales entre muestra y muestra de los campos
m = 5
eps_r = 5

x, ext, hyt = onda_dielectrico(ex, hy, N, T, l, m, eps_r)
#x, ext, hyt = onda_espacio_libre(ex, hy, N, T, l, m)
#x, ext, hyt =onda_cf_mixtas_frontera_rigida(ex, hy, N, T, l, m)










# ----------------------------------
# Figura
# ----------------------------------

fig, ax = plt.subplots(figsize=(10,5))

lineE, = ax.plot(x, ext[0], label="Ex")
lineH, = ax.plot(x, hyt[0], label="Hy")

ax.legend()

# Escala fija
A = max(
    np.max(np.abs(ext)),
    np.max(np.abs(hyt))
)

ax.set_xlim(x.min(), x.max())
ax.set_ylim(-1.1*A, 1.1*A)

ax.set_xlabel("x")
ax.set_ylabel("Campo")

titulo = ax.set_title("t = 0")

# ----------------------------------
# Actualización
# ----------------------------------

def update(frame):

    lineE.set_ydata(ext[frame])
    lineH.set_ydata(hyt[frame])

    titulo.set_text(f"Frame {frame}")

    return lineE, lineH

# ----------------------------------
# Animación
# ----------------------------------

ani = FuncAnimation(
    fig,
    update,
    frames=len(ext),
    blit=True
)

# ----------------------------------
# Guardar MP4
# ----------------------------------

writer = FFMpegWriter(
    fps=60,          # velocidad del vídeo
    bitrate=3000
)

ani.save(
    "fdtdvectorizado.mp4",
    writer=writer,
    dpi=150
)

print("Vídeo guardado como fdtd.mp4")