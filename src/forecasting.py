# -*- coding: utf-8 -*-
"""Pronostico de energia diaria a partir del historial de la serie.

A diferencia del modelo supervisado, que dispone de diez horas de mediciones
del propio dia, aqui no se dispone de ninguna: hay que predecir dias futuros
solo con el pasado. La formulacion es univariada porque el conjunto no contiene
ninguna variable meteorologica externa.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

from . import config

rmse = lambda real, pred: float(np.sqrt(np.mean((np.asarray(real)
                                                 - np.asarray(pred)) ** 2)))


def preparar_serie(lab: pd.DataFrame) -> pd.Series:
    """Serie diaria de energia con frecuencia regular."""
    s = lab["energia_kwh"].asfreq("D")
    return s.interpolate(limit=3).dropna()


def prueba_estacionariedad(s: pd.Series) -> dict:
    """Dickey-Fuller aumentada.

    Si la serie es estacionaria, el SARIMAX no necesita diferenciacion (d=0).
    Sustantivamente, la ausencia de tendencia de largo plazo indica que no hay
    degradacion detectable de los modulos fotovoltaicos.
    """
    adf = adfuller(s, autolag="AIC")
    return {
        "estadistico": round(float(adf[0]), 4),
        "p_valor": float(adf[1]),
        "estacionaria": bool(adf[1] < 0.05),
    }


def _terminos_fourier(n_inicio: int, n: int, k: int = 3,
                      periodo: float = 365.25) -> np.ndarray:
    """Pares seno/coseno para representar la estacionalidad anual.

    Evita el coste computacional prohibitivo de un SARIMA con periodo s=365.
    """
    t = np.arange(n_inicio, n_inicio + n)
    return np.column_stack([f(2 * np.pi * i * t / periodo)
                            for i in range(1, k + 1)
                            for f in (np.sin, np.cos)])


def ajustar_modelos(train: pd.Series, h: int) -> dict[str, np.ndarray]:
    """Cinco modelos de complejidad creciente, todos con el mismo train."""
    fcs: dict[str, np.ndarray] = {}

    # 1. Persistencia: manana sera igual que hoy. Baseline clasico.
    fcs["Persistencia"] = np.full(h, train.iloc[-1])

    # 2. Media movil del ultimo mes.
    fcs["Media movil 30d"] = np.full(h, train.iloc[-30:].mean())

    # 3. Promedio historico de ese dia del calendario.
    indice_test = pd.date_range(train.index[-1] + pd.Timedelta(days=1),
                                periods=h, freq="D")
    est = train.groupby(train.index.dayofyear).mean()
    fcs["Estacional (dia del anio)"] = np.array(
        [est.get(d, train.mean()) for d in indice_test.dayofyear])

    # 4. Holt-Winters: nivel, tendencia amortiguada y estacionalidad anual.
    try:
        hw = ExponentialSmoothing(train, trend="add", damped_trend=True,
                                  seasonal="add", seasonal_periods=365).fit()
        fcs["Holt-Winters"] = hw.forecast(h).values
    except Exception as exc:                                   # pragma: no cover
        print(f"  [aviso] Holt-Winters no convergio: {exc}")

    # 5. SARIMAX con terminos de Fourier sobre la serie ya estacionaria.
    ex_tr = _terminos_fourier(0, len(train))
    ex_te = _terminos_fourier(len(train), h)
    sar = SARIMAX(train, exog=ex_tr, order=(2, 0, 1), trend="c",
                  enforce_stationarity=False).fit(disp=False)
    fcs["SARIMAX + Fourier"] = sar.forecast(h, exog=ex_te).values

    return fcs


def evaluar(test: pd.Series, fcs: dict[str, np.ndarray]) -> pd.DataFrame:
    filas = []
    for nombre, pred in fcs.items():
        filas.append({
            "modelo": nombre,
            "RMSE": round(rmse(test, pred), 1),
            "MAE": round(mean_absolute_error(test, pred), 1),
            "R2": round(r2_score(test, pred), 4),
            "MAPE_pct": round(float(np.mean(np.abs((test.values - pred)
                                                   / test.values)) * 100), 2),
        })
    return pd.DataFrame(filas).sort_values("RMSE").reset_index(drop=True)


def ejecutar(lab: pd.DataFrame, h: int | None = None):
    """Pipeline completo de pronostico.

    Devuelve (serie, train, test, pronosticos, metricas, prueba ADF).
    """
    h = h or config.HORIZONTE_FORECAST
    s = preparar_serie(lab)
    adf = prueba_estacionariedad(s)
    train, test = s[:-h], s[-h:]
    fcs = ajustar_modelos(train, h)
    metricas = evaluar(test, fcs)
    return s, train, test, fcs, metricas, adf
