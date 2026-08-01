# -*- coding: utf-8 -*-
"""Agregacion a energia diaria, control de instrumentacion y variables."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import carga, config


def matriz_potencia(df: pd.DataFrame, mapa: dict) -> pd.DataFrame:
    """Potencia AC de cada inversor, indexada por tiempo. Columnas = inversores."""
    inversores = carga.listar_inversores(mapa)
    cols = [mapa[i]["ac_power"] for i in inversores]
    P = df[cols].copy()
    P.columns = inversores
    P.index = df["measured_on"]
    return P


def potencia_planta(P: pd.DataFrame) -> pd.Series:
    """Suma de la potencia de los 24 inversores."""
    return P.sum(axis=1, min_count=1)


def tabla_diaria(planta: pd.Series) -> pd.DataFrame:
    """Agrega a energia diaria y construye las variables de la manana.

    La agregacion diaria resuelve dos problemas del dato de 5 minutos: la
    colinealidad extrema entre inversores y el hecho de que la mitad de los
    registros son ceros nocturnos sin contenido informativo.
    """
    f = 1 / config.INTERVALOS_POR_HORA          # kW medidos cada 5 min -> kWh

    diaria = pd.DataFrame({
        "energia_kwh": planta.resample("D").sum(min_count=1) * f,
        "n_reg": planta.resample("D").count(),
        "p_max_kW": planta.resample("D").max(),
    })

    # Informacion disponible a las 10:00, la que usa el modelo supervisado.
    manana = planta.between_time("00:00", "09:55")
    diaria["e_manana_kwh"] = manana.resample("D").sum(min_count=1) * f
    diaria["p_max_manana_kW"] = manana.resample("D").max()
    diaria["std_manana"] = manana.resample("D").std()

    # Proxy de nubosidad: cambio absoluto medio durante las horas centrales.
    variab = planta.diff().abs().between_time("08:00", "18:00")
    diaria["variab_media"] = variab.resample("D").mean()

    return diaria[diaria["n_reg"] >= config.MIN_REGISTROS_DIA]


def control_instrumentacion(diaria: pd.DataFrame,
                            P: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Excluye dias en los que faltan inversores, no filas.

    Este es el control critico del proyecto. Filtrar por numero de registros
    diarios NO basta: durante el apagon las 288 filas existen y solo los
    valores son nulos. Como un inversor sigue reportando, sum(min_count=1)
    devuelve su lectura y el dia registra ~250 kWh en lugar de nulo, de modo
    que pasa el filtro disfrazado de dia nublado. Y como esos dias caen al
    final de la serie, contaminan la ventana de prueba del pronostico.
    """
    activos = P.notna().resample("D").sum().gt(0).sum(axis=1)
    diaria = diaria.copy()
    diaria["inv_activos"] = activos.reindex(diaria.index)

    sin_datos = diaria["inv_activos"] < config.MIN_INVERSORES
    excluidos = diaria.loc[sin_datos, ["energia_kwh", "n_reg", "inv_activos"]]
    return diaria.loc[~sin_datos].copy(), excluidos


def indice_claridad(diaria: pd.DataFrame) -> pd.DataFrame:
    """Anade el indice de claridad y la clasificacion del tipo de dia.

    El indice compara la energia observada con la de un dia despejado en esa
    misma epoca del ano. La envolvente de dia despejado se estima con el
    percentil 95 por dia del ano, suavizado, y permite separar la baja
    generacion por nubosidad de la baja generacion por averia.
    """
    diaria = diaria.copy()
    diaria["doy"] = diaria.index.dayofyear
    paro = diaria["energia_kwh"] < config.UMBRAL_PARO_KWH

    envolvente = (diaria.loc[~paro].groupby("doy")["energia_kwh"]
                  .quantile(0.95)
                  .reindex(range(1, 367))
                  .interpolate()
                  .rolling(15, center=True, min_periods=1).mean())

    diaria["e_clara"] = diaria["doy"].map(envolvente)
    diaria["k_claridad"] = (diaria["energia_kwh"] / diaria["e_clara"]).clip(0, 1.2)

    def clasificar(k: float) -> str:
        if k >= config.UMBRAL_DESPEJADO:
            return "Despejado"
        if k >= config.UMBRAL_PARCIAL:
            return "Parcial"
        return "Nublado"

    diaria["tipo_dia"] = diaria["k_claridad"].map(clasificar)
    diaria.loc[paro, "tipo_dia"] = "Paro"
    return diaria


def variables_calendario(diaria: pd.DataFrame) -> pd.DataFrame:
    """Anade las variables temporales.

    El mes se codifica como par seno-coseno y no como entero 1..12: de otro
    modo el modelo trataria diciembre y enero como los meses mas distantes
    entre si, cuando son consecutivos y meteorologicamente equivalentes.
    """
    diaria = diaria.copy()
    diaria["mes"] = diaria.index.month
    diaria["mes_sin"] = np.sin(2 * np.pi * diaria["mes"] / 12)
    diaria["mes_cos"] = np.cos(2 * np.pi * diaria["mes"] / 12)
    diaria["dia_semana"] = diaria.index.dayofweek
    return diaria


def construir_serie_diaria(df: pd.DataFrame,
                           mapa: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Pipeline completo de preparacion.

    Devuelve (tabla diaria completa, dias excluidos por instrumentacion,
    potencia de planta a 5 minutos).
    """
    P = matriz_potencia(df, mapa)
    planta = potencia_planta(P)

    diaria = tabla_diaria(planta)
    diaria, excluidos = control_instrumentacion(diaria, P)
    diaria = indice_claridad(diaria)
    diaria = variables_calendario(diaria)
    return diaria, excluidos, planta


def dias_modelables(diaria: pd.DataFrame) -> pd.DataFrame:
    """Dias validos para modelar: excluye paros de planta."""
    return diaria[diaria["tipo_dia"] != "Paro"].copy()
