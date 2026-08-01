# -*- coding: utf-8 -*-
"""Aprendizaje no supervisado: arquetipos de dia mediante PCA y k-means.

En la preparacion los dias se clasifican con una REGLA IMPUESTA (umbrales sobre
el indice de claridad). Aqui la pregunta es distinta: sin dar ninguna etiqueta,
que tipos de dia emergen solos de los datos?

Cada dia se representa por su curva completa de generacion (288 valores de 5
minutos) normalizada por su maximo, de modo que el agrupamiento se base en la
FORMA del perfil y no en su magnitud.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from . import config


def matriz_perfiles(planta: pd.Series, indice_valido: pd.Index) -> pd.DataFrame:
    """Construye la matriz dias x 288 intervalos de 5 minutos."""
    perfil = planta.to_frame("kw")
    perfil["fecha"] = perfil.index.date
    perfil["slot"] = perfil.index.hour * 12 + perfil.index.minute // 5

    M = perfil.pivot_table(index="fecha", columns="slot", values="kw")
    M = M.reindex(columns=range(288))
    M = M.dropna(thresh=280).interpolate(axis=1, limit_direction="both")
    M.index = pd.to_datetime(M.index)
    return M.loc[M.index.isin(indice_valido)]


def normalizar_forma(M: pd.DataFrame) -> pd.DataFrame:
    """Divide cada dia por su maximo: agrupa por forma, no por magnitud."""
    return M.div(M.max(axis=1).replace(0, np.nan), axis=0).fillna(0)


def reducir_dimension(Mn: pd.DataFrame, n_componentes: int = 10):
    """PCA sobre las curvas normalizadas.

    Agrupar directamente en 288 dimensiones es problematico: las distancias
    euclidianas pierden capacidad discriminante al crecer la dimension.
    """
    pca = PCA(n_components=n_componentes, random_state=config.RANDOM_STATE)
    Z = pca.fit_transform(Mn)
    return pca, Z


def curva_silueta(Z: np.ndarray, ks=range(2, 8), n_comp: int = 5) -> dict[int, float]:
    """Coeficiente de silueta para distintos numeros de grupos."""
    sil = {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE)
        etiquetas = km.fit_predict(Z[:, :n_comp])
        sil[k] = round(float(silhouette_score(Z[:, :n_comp], etiquetas)), 4)
    return sil


def agrupar(Z: np.ndarray, k: int = 4, n_comp: int = 5):
    """Ajusta k-means con el numero de grupos elegido.

    Sobre la eleccion de k: la curva de silueta es casi plana entre k=2 y k=4
    (diferencias < 0.03, dentro del ruido de reinicializacion), asi que la
    metrica no discrimina. Cuando el criterio estadistico no decide, se decide
    por utilidad operativa, y k=4 separa arquetipos que el operador puede
    tratar de forma distinta. Se documenta en lugar de presentarlo como si
    saliera de la metrica.
    """
    km = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE)
    return km, km.fit_predict(Z[:, :n_comp])


def caracterizar(etiquetas: np.ndarray, M: pd.DataFrame,
                 lab: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perfil de cada grupo y contingencia frente a la clasificacion por reglas."""
    sub = lab.loc[M.index]
    grupos = pd.Series(etiquetas, index=M.index, name="grupo")

    resumen = pd.DataFrame({
        "n_dias": grupos.groupby(grupos).size(),
        "energia_media_kwh": sub.groupby(grupos)["energia_kwh"].mean().round(0),
        "k_claridad": sub.groupby(grupos)["k_claridad"].mean().round(3),
        "variabilidad": sub.groupby(grupos)["variab_media"].mean().round(1),
    })
    contingencia = pd.crosstab(grupos, sub["tipo_dia"])
    return resumen, contingencia


def perfiles_medios(etiquetas: np.ndarray, M: pd.DataFrame) -> pd.DataFrame:
    """Curva media de generacion de cada grupo, en kW."""
    cols = [c for c in M.columns if isinstance(c, (int, np.integer))]
    return M[cols].groupby(etiquetas).mean()
