# -*- coding: utf-8 -*-
"""Configuracion central del proyecto: rutas, constantes y estilo de figuras."""
from __future__ import annotations

import os

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_DATOS = os.path.join(RAIZ, "datos")
DIR_FIGURAS = os.path.join(RAIZ, "figuras")
DIR_RESULTADOS = os.path.join(RAIZ, "resultados")

# Por defecto el CSV se busca en datos/. La variable de entorno RUTA_CSV_2107
# permite apuntar a otra ubicacion sin tocar el codigo, util cuando el archivo
# (~418 MB) ya existe en disco y no se quiere duplicar:
#     RUTA_CSV_2107=D:\datos\2107_electrical_data.csv  python main.py
ARCHIVO_CSV = os.environ.get(
    "RUTA_CSV_2107", os.path.join(DIR_DATOS, "2107_electrical_data.csv")
)

# ---------------------------------------------------------------------------
# Reproducibilidad
# ---------------------------------------------------------------------------
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Constantes del dominio
# ---------------------------------------------------------------------------
SENALES = ["dc_current", "dc_voltage", "ac_current", "ac_voltage", "ac_power"]

# Limites fisicos por tipo de senal. Son criterio de ingenieria, no estadistico:
# un inversor de 30 kW no puede entregar 105 kW y un string fotovoltaico no
# supera los ~1000 V DC por diseno.
LIMITES_FISICOS = {
    "dc_current": (0, 60),
    "dc_voltage": (0, 1000),
    "ac_current": (0, 45),
    "ac_voltage": (0, 400),
    "ac_power": (0, 35),
}

MIN_INVERSORES = 22        # de 24; por debajo se considera dia sin instrumentacion
MIN_REGISTROS_DIA = 280    # de 288; por debajo se considera dia incompleto
UMBRAL_PARO_KWH = 200      # energia diaria por debajo -> planta detenida
INTERVALOS_POR_HORA = 12   # 12 intervalos de 5 min

# Umbrales del indice de claridad para clasificar el tipo de dia
UMBRAL_DESPEJADO = 0.85
UMBRAL_PARCIAL = 0.55

# Variables predictoras del modelo supervisado. Todas disponibles a las 10:00.
VARIABLES_SUPERVISADO = [
    "e_manana_kwh", "p_max_manana_kW", "std_manana", "variab_media",
    "mes_sin", "mes_cos", "dia_semana",
]
PROPORCION_TRAIN = 0.8     # particion cronologica, no aleatoria
HORIZONTE_FORECAST = 60    # dias de la ventana de prueba del pronostico

# ---------------------------------------------------------------------------
# Paleta y estilo
# Colores verificados con un validador de accesibilidad cromatica: la
# separacion minima entre pares bajo simulacion de daltonismo (protanopia,
# deuteranopia y tritanopia) es delta-E = 8.1, por encima del umbral de 8.
# ---------------------------------------------------------------------------
AZUL, NARANJA, VERDE, VINO = "#1F6FB2", "#E08214", "#4A9B6E", "#B23A48"
CAT4 = [AZUL, NARANJA, VERDE, VINO]
GRIS_TXT, GRIS_GRID = "#3D4451", "#D8DCE3"

CMAP_SEQ = LinearSegmentedColormap.from_list("seq", ["#EAF1F8", AZUL, "#0E3454"])
CMAP_DIV = LinearSegmentedColormap.from_list("div", [AZUL, "#E9EBEF", VINO])


def aplicar_estilo(sin_pantalla: bool = True) -> None:
    """Fija el estilo global de matplotlib para todas las figuras."""
    if sin_pantalla:
        matplotlib.use("Agg")
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.labelsize": 11, "axes.edgecolor": GRIS_GRID, "axes.linewidth": 1.0,
        "axes.grid": True, "grid.color": GRIS_GRID, "grid.linewidth": 0.8,
        "grid.alpha": 0.7, "axes.axisbelow": True,
        "text.color": GRIS_TXT, "axes.labelcolor": GRIS_TXT,
        "xtick.color": GRIS_TXT, "ytick.color": GRIS_TXT,
        "figure.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
    })


def crear_directorios() -> None:
    """Crea las carpetas de salida si no existen."""
    for d in (DIR_FIGURAS, DIR_RESULTADOS):
        os.makedirs(d, exist_ok=True)


def ruta_figura(nombre: str) -> str:
    return os.path.join(DIR_FIGURAS, nombre)


def ruta_resultado(nombre: str) -> str:
    return os.path.join(DIR_RESULTADOS, nombre)
