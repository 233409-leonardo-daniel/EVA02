# -*- coding: utf-8 -*-
"""Comparacion de rendimiento entre los 24 inversores de la planta.

Este modulo implementa el diagnostico de mayor valor operativo del proyecto.
La logica es la siguiente: los 24 inversores son nominalmente identicos, estan
en el mismo emplazamiento, reciben el mismo clima y comparten seis anos de
historia. Por tanto, cualquier diferencia SOSTENIDA de produccion entre ellos
no puede atribuirse a meteorologia: tiene que venir del estado del equipo.
"""
from __future__ import annotations

import pandas as pd

from . import config


def benchmark_inversores(P: pd.DataFrame,
                         umbral_bajo: float = 97.0) -> pd.DataFrame:
    """Ranking de produccion acumulada de cada inversor frente a la flota.

    Parameters
    ----------
    P : matriz de potencia AC (filas = tiempo, columnas = inversores).
    umbral_bajo : porcentaje de la mediana por debajo del cual se marca un
        inversor como de bajo rendimiento.
    """
    f = 1 / config.INTERVALOS_POR_HORA
    horas_dia = P.between_time("06:00", "20:00")

    bench = pd.DataFrame({
        "energia_MWh": (P.sum() * f / 1000).round(1),
        "p_media_dia_kW": horas_dia.mean().round(2),
        "p99_kW": P.quantile(0.99).round(2),
        "pct_tiempo_activo": ((P > 0.5).mean() * 100).round(1),
    })

    mediana = bench["energia_MWh"].median()
    bench["ratio_pct"] = (bench["energia_MWh"] / mediana * 100).round(1)
    bench["bajo_rendimiento"] = bench["ratio_pct"] < umbral_bajo
    return bench.sort_values("ratio_pct")


def ratio_anual(P: pd.DataFrame) -> pd.DataFrame:
    """Rendimiento relativo de cada inversor ano por ano.

    Permite distinguir una degradacion monotona (que crece de forma sostenida)
    de fallos intermitentes o suciedad acumulada (que aparecen y desaparecen).
    """
    f = 1 / config.INTERVALOS_POR_HORA
    anual = P.resample("YE").sum() * f / 1000
    ratio = anual.div(anual.median(axis=1), axis=0) * 100
    ratio.index = ratio.index.year
    ratio.index.name = "anio"
    return ratio.round(1)


def resumen(bench: pd.DataFrame, imposibles: pd.DataFrame) -> dict:
    """Cruza el ranking de produccion con los sensores defectuosos.

    Si los inversores de menor produccion coinciden con los que registran
    lecturas fisicamente imposibles, hay dos indicios independientes apuntando
    a los mismos equipos y el diagnostico se refuerza.
    """
    bajos = bench.index[bench["bajo_rendimiento"]].tolist()
    con_sensor_malo = (sorted(imposibles["inversor"].unique().tolist())
                       if not imposibles.empty else [])
    return {
        "mediana_flota_MWh": float(bench["energia_MWh"].median()),
        "mejor": bench.index[-1],
        "peor": bench.index[0],
        "ratio_max_pct": float(bench["ratio_pct"].max()),
        "ratio_min_pct": float(bench["ratio_pct"].min()),
        "rango_pct": round(float(bench["ratio_pct"].max()
                                 - bench["ratio_pct"].min()), 1),
        "bajo_rendimiento": bajos,
        "con_sensor_defectuoso": con_sensor_malo,
        "coinciden": sorted(bajos) == sorted(con_sensor_malo),
    }
