# -*- coding: utf-8 -*-
"""Diagnostico y analisis predictivo de una planta fotovoltaica (dataset 2107).

Modulos
-------
config          rutas, constantes del dominio y estilo de figuras
carga           lectura del CSV y mapeo de la estructura de columnas
calidad         auditoria de nulos, apagon de instrumentacion y filtro fisico
preparacion     agregacion diaria, control de instrumentacion e ingenieria de variables
benchmark       comparacion de rendimiento entre los 24 inversores
supervisado     regresion de la energia diaria con datos de la manana
no_supervisado  arquetipos de dia mediante PCA + k-means
forecasting     pronostico de energia diaria con modelos de series de tiempo
graficas        generacion de las 12 figuras del proyecto
"""

__version__ = "1.0.0"

from . import (benchmark, calidad, carga, config, forecasting, graficas,
               no_supervisado, preparacion, supervisado)

__all__ = ["benchmark", "calidad", "carga", "config", "forecasting",
           "graficas", "no_supervisado", "preparacion", "supervisado"]
