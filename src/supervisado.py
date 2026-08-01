# -*- coding: utf-8 -*-
"""Aprendizaje supervisado: predecir la energia del dia con datos de la manana.

Pregunta de negocio: son las 10 de la manana, cuanta energia generara la planta
hoy? Sirve para comprometer energia en el mercado intradiario.

Nota de alcance: seria mucho mas facil predecir la energia diaria usando las
mediciones del DIA COMPLETO, y saldria un R2 cercano a 0.99. Pero eso no es
predecir: la energia diaria es la suma de esas potencias, asi que el modelo solo
reconstruiria una suma a partir de sus sumandos. Ademas no tiene utilidad
operativa, porque cuando esos datos existen el dia ya paso. Por eso el modelo se
restringe a informacion disponible a las 10:00.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config


def rmse(real, pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(real) - np.asarray(pred)) ** 2)))


def particion_cronologica(lab: pd.DataFrame,
                          variables: list[str] | None = None):
    """Divide en entrenamiento y prueba respetando el orden temporal.

    Nunca aleatorio: en una serie temporal, un split aleatorio permitiria
    entrenar con dias posteriores a los que luego se evaluan, filtrando
    informacion del futuro e inflando las metricas.
    """
    variables = variables or config.VARIABLES_SUPERVISADO
    sup = lab.dropna(subset=variables + ["energia_kwh"]).sort_index()
    X, y = sup[variables], sup["energia_kwh"]

    corte = int(len(sup) * config.PROPORCION_TRAIN)
    return (X.iloc[:corte], X.iloc[corte:],
            y.iloc[:corte], y.iloc[corte:], sup.index[corte])


def construir_modelos() -> dict:
    """Cuatro alternativas de complejidad creciente.

    El escalador va dentro del pipeline para que se ajuste solo con el
    conjunto de entrenamiento y no filtre informacion del de prueba.
    """
    return {
        "Baseline (media del train)": None,
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2,
            random_state=config.RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            random_state=config.RANDOM_STATE),
    }


def entrenar_y_evaluar(Xtr, Xte, ytr, yte) -> tuple[pd.DataFrame, dict, dict]:
    """Entrena los modelos y devuelve (metricas, predicciones, modelos)."""
    modelos = construir_modelos()
    filas, predicciones = [], {}

    for nombre, modelo in modelos.items():
        if modelo is None:
            pred = np.full(len(yte), ytr.mean())
        else:
            modelo.fit(Xtr, ytr)
            pred = modelo.predict(Xte)

        predicciones[nombre] = pred
        filas.append({
            "modelo": nombre,
            "RMSE": round(rmse(yte, pred), 1),
            "MAE": round(mean_absolute_error(yte, pred), 1),
            "R2": round(r2_score(yte, pred), 4),
            "MAPE_pct": round(float(np.mean(np.abs((yte - pred) / yte)) * 100), 2),
        })

    return pd.DataFrame(filas), predicciones, modelos


def importancia_variables(modelos: dict, variables: list[str] | None = None) -> pd.Series:
    """Importancia de variables segun el Random Forest ya entrenado."""
    variables = variables or config.VARIABLES_SUPERVISADO
    rf = modelos["Random Forest"]
    return (pd.Series(rf.feature_importances_, index=variables)
            .sort_values(ascending=False))


def mejor_modelo(metricas: pd.DataFrame) -> str:
    return metricas.loc[metricas["RMSE"].idxmin(), "modelo"]
