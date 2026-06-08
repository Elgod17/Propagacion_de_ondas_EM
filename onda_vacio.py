### VERSION MAS LENTA (USA BUCLES)
### CODIGO PARA SIMULAR ONDAS ELECTROMAGNÉTICAS EN 1D CON FDTD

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

        for k in range(1, N):
            ex[k] = ex[k] + 0.5*(hy[k-1] - hy[k])



        # esto es para generar un pulso gaussiano en el centro de la cavidad y es opcional
        #t0 = 200
        #spread = 5
        #pulse = np.exp(-0.5 * ((t0- i) / spread) ** 2)
        #ex[int(N/2)] = pulse

        for k in range(N-1):
            hy[k] = hy[k] + 0.5*(ex[k] - ex[k+1])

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
        for k in range(1, N):
            ex[k] = ex[k] + 0.5 * (hy[k-1] - hy[k])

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
        for k in range(0, N-1):
            hy[k] = hy[k] + 0.5 * (ex[k] - ex[k+1])

        ## Aquí se muestrean los campos cada m pasos temporales (submuestreo)
        if i % m == 0:
            isim = i // m

            ext[isim] = ex.copy()
            hyt[isim] = hy.copy()

    return x, ext, hyt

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

        for k in range(1, N-1):
            ex[k] = ex[k] + 0.5*(hy[k-1] - hy[k])

        # esto es para generar un pulso gaussiano en el centro de la cavidad y es opcional
        #t0 = 200
        #spread = 5
        #pulse = np.exp(-0.5 * ((t0- i) / spread) ** 2)
        #ex[int(N/2)] = pulse

        for k in range(N-1):
            hy[k] = hy[k] + 0.5*(ex[k] - ex[k+1])

        ## Aqui se muestrean los campos cada m pasos temporales
        if i % m == 0:
            isim = i // m
            ext[isim] = ex.copy()
            hyt[isim] = hy.copy()

    return x, ext[::m], hyt[::m]





def onda_dielectrico(ex, hy, N, T, l, m, eps_r):
    """"
    Esto resuelve las ecuaciones de Maxwell con perfil dielectrico epsilon_r para una onda propagandose en z
    ex y hy son los campos E y H iniciales, 
    N es el número de puntos espaciales, T el número de pasos temporales,
    l es la longitud de la cavidad y m es el numero de pasos temporales
    que hay entre muestra y muestra de los campos.
    eps_r es la permitividad relativa del medio dieléctrico, que se asume que ocupa
    la mitad derecha de la malla. Sin embargo, vuelve a ser vacio al final de la malla,
    lo cual da lugar a otra reflexion en la frontera derecha.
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


    inv_eps = np.ones(N)
    inv_eps[N//2:N] = 1/eps_r
    
    ## Aquí se resuelven las ecuaciones de Maxwell para cada paso temporal
    for i in range(1, T):

        # 1. Se calcula el campo eléctrico en el interior de la matriz
        for k in range(1, N):
            ex[k] = ex[k] + 0.5 * inv_eps[k] * (hy[k-1] - hy[k])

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
        for k in range(0, N-1):
            hy[k] = hy[k] + 0.5 * (ex[k] - ex[k+1])

        ## Aquí se muestrean los campos cada m pasos temporales (submuestreo)
        if i % m == 0:
            isim = i // m

            ext[isim] = ex.copy()
            hyt[isim] = hy.copy()

    return x, ext, hyt




def fuente_seno(i, f, N, l):
    """
    Calcula la amplitud de una fuente forzada oscilatoria.
    
    Parámetros:
    ----------
    i : entero
        Paso temporal
    f : float
        Frecuencia de la componente senoidal. Si es 0, se desactiva.
    -------
    float o np.ndarray
        Amplitud calculada de la fuente en el instante t.
    """
    c = 3e8 # Velocidad de la luz
    dx = l/N # tamaño celda espacial
    dt = dx / (2*c) # longitud del paso temporal

    # Inicializa la fuente en cero 
    fuente = 0.0
    #Componente Oscilatoria (Armónica) -> si f != 0
    if f != 0:
        fuente += np.sin(2 * np.pi * f * dt * i)
   
    return fuente





def onda_conductor(ex, hy, N, T, l, m, eps_r, sigma, f):
    """"
    Esto resuelve las ecuaciones de Maxwell con perfil dielectrico epsilon_r para una onda propagandose en z
    ex y hy son los campos E y H iniciales, 
    N es el número de puntos espaciales, T el número de pasos temporales,
    l es la longitud de la cavidad y m es el numero de pasos temporales
    que hay entre muestra y muestra de los campos.
    eps_r es la permitividad relativa del medio dieléctrico, que se asume que ocupa
    la mitad derecha de la malla. Sin embargo, vuelve a ser vacio al final de la malla,
    lo cual da lugar a otra reflexion en la frontera derecha.
    Y sigma es la conductividad del medio conductor
    f es la frecuencia de la fuente forzada oscilatoria. Si se toma cero, no hay fuente forzada oscilatoria
    """
    ## se define la malla espacial
    x = np.linspace(0, l, N)
    t = np.linspace(0, T, T)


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

    #Definir constantes 
    inv_eps = np.ones(N)
    inv_eps[N//2:N] = 1/eps_r
    c = 3e8 # Velocidad de la luz
    eps = 8.854e-12 # Permitividad del vacío
    dx = l/N # tamaño celda espacial
    dt = dx / (2*c) # longitud del paso temporal
    eaf = dt * sigma / (2 * eps * eps_r)

    fuente = fuente_seno(t, f, N, l)
    ## Aqui se calculan los coeficientes de la discretizacion de la ecuacion de Ampere-Maxwell
    C1 = np.ones(N)
    C2 = np.ones(N) * 0.5
    posicion_frontera = N//2
    C1[posicion_frontera:] = (1- eaf) / (1 + eaf)
    C2[posicion_frontera:] = 0.5 / (eps_r * (1 + eaf))
    
    ## Aquí se resuelven las ecuaciones de Maxwell para cada paso temporal
    for i in range(1, T):

        # 1. Se calcula el campo eléctrico en el interior de la matriz
        for k in range(1, N):
            ex[k] = C1[k] * ex[k] + C2[k] * (hy[k-1] - hy[k])

        ex[3] = ex[3] + fuente[i]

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
        for k in range(0, N-1):
            hy[k] = hy[k] + 0.5 * (ex[k] - ex[k+1])

        ## Aquí se muestrean los campos cada m pasos temporales (submuestreo)
        if i % m == 0:
            isim = i // m

            ext[isim] = ex.copy()
            hyt[isim] = hy.copy()

    return x, ext, hyt






# ----------------------------------
# GENERAR VIDEO
# ----------------------------------



def generar_video_(x, ext, hyt):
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
        "fdtd.mp4",
        writer=writer,
        dpi=150
    )

    print("Vídeo guardado como fdtd.mp4")
    plt.close(fig)



def generar_video(x, ext, hyt, N, eps_val, sigma_val, filename="fdtd_dielectrico.mp4", fps=60):
    """
    Genera y guarda una animación MP4 de la simulación FDTD 1D.
    
    Parámetros:
    - x: Array de posiciones espaciales de la cuadrícula.
    - ext: Matriz de historial del campo eléctrico Ex.
    - hyt: Matriz de historial del campo magnético Hy.
    - N: Número de puntos espaciales (tamaño de la malla).
    - eps_val: Valor de la permitividad relativa (Eps) en el medio.
    - filename: Nombre del archivo de salida (por defecto 'fdtd_dielectrico.mp4').
    - fps: Fotogramas por segundo del video final.
    """
    # 1. Creamos el perfil del medio (escalón) para la línea punteada
    eps_profile = np.zeros_like(x)
    eps_profile[N//2:] = eps_val


    # 2. Configuración de la Figura
    fig, ax = plt.subplots(figsize=(10, 5))

    # Eje secundario para la constante dieléctrica (línea punteada)
    ax2 = ax.twinx()
    line_eps, = ax2.plot(x, eps_profile, '--', color='gray', linewidth=2, label=f"ε = {eps_val} y σ = {sigma_val}")
    ax2.set_ylim(-(eps_val + 1), eps_val + 1)
    ax2.set_ylabel("Permitividad Relativa")

    # Trazamos los campos en el eje principal
    lineE, = ax.plot(x, ext[0], color='blue', label="Ex")
    lineH, = ax.plot(x, hyt[0], color='orange', label="Hy")

    # Unimos las leyendas de ambos ejes para que se vean juntas
    lines_1, labels_1 = ax.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')

    # Escala fija de los ejes principales
    A = max(np.max(np.abs(ext)), np.max(np.abs(hyt)))
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(-1.1*A, 1.1*A)
    ax.set_xlabel("x")
    ax.set_ylabel("Amplitud del Campo")
    
    titulo = ax.set_title("Simulación FDTD - Interacción con Medio Dieléctrico (t = 0)")

    # 3. Función de Actualización para cada Frame
    def update(frame):
        lineE.set_ydata(ext[frame])
        lineH.set_ydata(hyt[frame])
        titulo.set_text(f"Paso Temporal (Frame): {frame}")
        return lineE, lineH

    # 4. Creación de la Animación
    ani = FuncAnimation(
        fig,
        update,
        frames=len(ext),
        blit=True
    )

    # 5. Guardar en MP4
    print(f"Generando video a {fps} fps... por favor espera.")
    writer = FFMpegWriter(fps=fps, bitrate=3000)
    ani.save(filename, writer=writer, dpi=150)
    print(f"¡Vídeo guardado exitosamente como '{filename}'!")
    
    # Cerramos la figura para liberar memoria RAM
    plt.close(fig)









# numero de puntos de la malla espacial N y numero de pasos temporales T
N = 500
T = 1200

x = np.linspace(0, 10, N)

# campos gaussianos iniciales
#ex = np.exp(-0.5 * ((x - 2)*5) ** 2)
#hy = np.exp(-0.5 * (x - 5) ** 2)

# campos nulos iniciales. Tener los dos campos iniciales igual a cero solo tiene sentido 
# si se activa el pulso gaussiano en el centro de la cavidad, sino no se va a propagar nada
ex = np.zeros(N)
hy = np.zeros(N)

# longitud de la malla
l = 10

# numero de pasos temporales entre muestra y muestra de los campos
m = 5
eps_r = 4
sigma = 0.04
f = 700e6

x, ext, hyt = onda_conductor(ex, hy, N, T, l, m, eps_r, sigma, f)
#x, ext, hyt = onda_espacio_libre(ex, hy, N, T, l, m)
#x, ext, hyt =onda_cf_mixtas_frontera_rigida(ex, hy, N, T, l, m)

generar_video(x, ext, hyt, N, eps_r, sigma, filename="fdtd_diel.mp4", fps=60)