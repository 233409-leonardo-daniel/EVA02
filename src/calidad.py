# -*- coding: utf-8 -*-
"""Auditoria de calidad: nulos, apagon de instrumentacion y filtro fisico."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def columnas_sensor(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c != "measured_on"]


def diagnostico_nulos(df: pd.DataFrame) -> dict:
    """Caracteriza el patron de valores nulos.

    Lo relevante no es cuantos nulos hay, sino como se distribuyen: nulos
    dispersos indican ruido de medicion, nulos concentrados en pocas filas
    indican un corte de comunicacion.
    """
    sensor = columnas_sensor(df)
    nul = df[sensor].isnull()
    por_fila = nul.sum(axis=1)
    return {
        "celdas_nulas": int(nul.values.sum()),
        "pct_celdas": round(float(nul.values.mean() * 100), 3),
        "filas_con_nulos": int((por_fila > 0).sum()),
        "perfil_nulos_por_fila": {int(k): int(v)
                                  for k, v in por_fila[por_fila > 0]
                                  .value_counts().items()},
    }


def detectar_apagon(df: pd.DataFrame) -> dict:
    """Localiza el bloque contiguo de filas con perdida masiva de sensores.

    Devuelve tambien que sensores siguieron reportando: el apagon no es total
    y ese detalle es el que hace peligroso el defecto (ver control_instrumentacion
    en el modulo preparacion).
    """
    sensor = columnas_sensor(df)
    por_fila = df[sensor].isnull().sum(axis=1)
    afectadas = df.loc[por_fila > 0, "measured_on"]
    if afectadas.empty:
        return {"filas": 0}

    vivos = df.loc[por_fila > 0, sensor].notna().all()
    return {
        "filas": int(len(afectadas)),
        "inicio": str(afectadas.min()),
        "fin": str(afectadas.max()),
        "dias": round(float((afectadas.max() - afectadas.min())
                            .total_seconds() / 86400), 2),
        "contiguo_5min": bool(afectadas.diff().dropna()
                              .eq(pd.Timedelta("5min")).all()),
        "sensores_siempre_activos": sorted(vivos[vivos].index.tolist()),
    }


def detectar_lecturas_imposibles(df: pd.DataFrame, mapa: dict) -> pd.DataFrame:
    """Localiza lecturas fuera de rango fisico, sin modificar el dataframe."""
    filas = []
    for inv, cols in mapa.items():
        for senal, col in cols.items():
            lo, hi = config.LIMITES_FISICOS[senal]
            mala = ((df[col] < lo) | (df[col] > hi)) & df[col].notna()
            if mala.any():
                filas.append({
                    "inversor": inv,
                    "senal": senal,
                    "n_lecturas": int(mala.sum()),
                    "valor_maximo": float(df.loc[mala, col].max()),
                })
    if not filas:
        return pd.DataFrame(columns=["inversor", "senal", "n_lecturas",
                                     "valor_maximo"])
    return (pd.DataFrame(filas)
            .sort_values("valor_maximo", ascending=False)
            .reset_index(drop=True))


def aplicar_filtro_fisico(df: pd.DataFrame, mapa: dict) -> tuple[pd.DataFrame, int]:
    """Sustituye por NaN las lecturas fuera de rango fisico.

    Se aplica ANTES de cualquier estadistica o modelo: un solo valor de
    1.38e12 contamina irremediablemente medias y desviaciones.
    """
    df = df.copy()
    total = 0
    for inv, cols in mapa.items():
        for senal, col in cols.items():
            lo, hi = config.LIMITES_FISICOS[senal]
            mala = ((df[col] < lo) | (df[col] > hi)) & df[col].notna()
            total += int(mala.sum())
            df.loc[mala, col] = np.nan
    return df, total


def rangos_por_senal(df: pd.DataFrame, mapa: dict) -> pd.DataFrame:
    """Compara percentiles altos contra maximos para cada tipo de senal.

    Si el percentil 99.9 es plausible pero el maximo no, hay fallo puntual de
    sensor y no un fenomeno fisico real.
    """
    filas = []
    for senal in config.SENALES:
        cols = [v[senal] for v in mapa.values() if senal in v]
        if not cols:
            continue
        sub = df[cols]
        filas.append({
            "senal": senal,
            "n_columnas": len(cols),
            "minimo": float(sub.min().min()),
            "p99": float(sub.quantile(0.99).max()),
            "p99_9": float(sub.quantile(0.999).max()),
            "maximo": float(sub.max().max()),
        })
    return pd.DataFrame(filas).set_index("senal")
