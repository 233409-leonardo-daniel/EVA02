# -*- coding: utf-8 -*-
"""Carga del conjunto de datos y mapeo de la estructura de columnas."""
from __future__ import annotations

import os
import re

import pandas as pd

from . import config

PATRON_COLUMNA = re.compile(
    r"^inv_(\d{2})_(dc_current|dc_voltage|ac_current|ac_voltage|ac_power)"
)


def cargar_datos(ruta: str | None = None) -> pd.DataFrame:
    """Lee el CSV, convierte las mediciones a float32 y ordena cronologicamente.

    Se usa float32 en lugar de float64 porque reduce a la mitad el consumo de
    memoria (de ~580 MB a ~292 MB) con precision mas que suficiente para
    magnitudes electricas medidas con dos decimales.
    """
    ruta = ruta or config.ARCHIVO_CSV
    if not os.path.exists(ruta):
        raise FileNotFoundError(
            f"No se encontro el conjunto de datos en {ruta}.\n"
            "El archivo 2107_electrical_data.csv (~418 MB) no se versiona por "
            "superar el limite de GitHub. Colocalo en la carpeta datos/."
        )

    df = pd.read_csv(ruta, parse_dates=["measured_on"])
    for col in df.columns:
        if col != "measured_on":
            df[col] = df[col].astype("float32")
    return df.sort_values("measured_on").reset_index(drop=True)


def mapear_columnas(df: pd.DataFrame) -> dict[str, dict[str, str]]:
    """Devuelve {inversor: {senal: nombre_de_columna}}.

    Los nombres siguen el patron inv_NN_<senal>_inv_<id>. Parsearlos evita
    depender de los identificadores numericos, que no son consecutivos.
    """
    mapa: dict[str, dict[str, str]] = {}
    for col in df.columns:
        m = PATRON_COLUMNA.match(col)
        if m:
            mapa.setdefault(m.group(1), {})[m.group(2)] = col
    return mapa


def listar_inversores(mapa: dict) -> list[str]:
    return sorted(mapa)


def columnas_de_senal(mapa: dict, senal: str) -> list[str]:
    """Columnas de una senal concreta para todos los inversores que la reportan."""
    return [v[senal] for v in mapa.values() if senal in v]


def senales_faltantes(mapa: dict) -> dict[str, list[str]]:
    """Inversores que no reportan alguna de las cinco senales esperadas."""
    faltantes = {}
    for inv, cols in mapa.items():
        ausentes = sorted(set(config.SENALES) - set(cols))
        if ausentes:
            faltantes[inv] = ausentes
    return faltantes


def resumen_estructura(df: pd.DataFrame, mapa: dict) -> dict:
    """Resumen de la estructura del conjunto para el reporte."""
    t = df["measured_on"]
    esperados = int((t.max() - t.min()).total_seconds() / 300) + 1
    return {
        "filas": len(df),
        "columnas": df.shape[1],
        "inversores": len(mapa),
        "columnas_sensor": sum(len(v) for v in mapa.values()),
        "senales_faltantes": senales_faltantes(mapa),
        "inicio": str(t.min()),
        "fin": str(t.max()),
        "filas_esperadas": esperados,
        "cobertura_rejilla_pct": round(len(df) / esperados * 100, 2),
        "timestamps_duplicados": int(t.duplicated().sum()),
        "memoria_mb": round(df.memory_usage(deep=True).sum() / 1024 ** 2, 1),
    }
