# -*- coding: utf-8 -*-
"""Generacion de todas las figuras del proyecto.

Cada funcion guarda un PNG en figuras/ y devuelve la ruta. Se separan del
analisis para que los modulos de modelado no dependan de matplotlib.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LogNorm

from .config import (AZUL, CAT4, CMAP_DIV, CMAP_SEQ, GRIS_GRID, GRIS_TXT,
                     NARANJA, VERDE, VINO, ruta_figura)


def _cerrar(fig, nombre: str) -> str:
    ruta = ruta_figura(nombre)
    fig.savefig(ruta)
    plt.close(fig)
    return ruta


def serie_diaria(diaria: pd.DataFrame, apagon: dict | None = None) -> str:
    fig, ax = plt.subplots(figsize=(12.5, 4.4))
    ax.plot(diaria.index, diaria["energia_kwh"], color=AZUL, lw=.7, alpha=.85)
    if apagon and apagon.get("filas"):
        ini, fin = pd.Timestamp(apagon["inicio"]), pd.Timestamp(apagon["fin"])
        ax.axvspan(ini, fin, color=VINO, alpha=.35, zorder=3)
        ax.annotate("Apagón SCADA\n6 días", (ini, diaria["energia_kwh"].max() * .95),
                    ha="right", fontsize=9.5, color=VINO, fontweight="bold",
                    xytext=(-70, 0), textcoords="offset points",
                    arrowprops=dict(arrowstyle="->", color=VINO, lw=1.3))
    ax.set_title("Energía diaria generada por la planta (2017–2023)")
    ax.set_xlabel("Fecha"); ax.set_ylabel("Energía diaria (kWh)")
    return _cerrar(fig, "fig01_serie_diaria.png")


def perfil_diario(planta: pd.Series) -> str:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
    m = planta.groupby(planta.index.hour).mean()
    a1.fill_between(m.index, m.values, color=AZUL, alpha=.22)
    a1.plot(m.index, m.values, color=AZUL, lw=2.4)
    a1.set_title("Perfil diario promedio"); a1.set_xlabel("Hora del día")
    a1.set_ylabel("Potencia media de planta (kW)"); a1.set_xticks(range(0, 24, 3))

    datos = [planta[planta.index.hour == i].dropna().values for i in range(24)]
    bp = a2.boxplot(datos, positions=range(24), widths=.65, patch_artist=True,
                    showfliers=False, medianprops=dict(color="white", lw=1.6),
                    whiskerprops=dict(color=GRIS_TXT, lw=1),
                    capprops=dict(color=GRIS_TXT, lw=1))
    for b in bp["boxes"]:
        b.set(facecolor=AZUL, alpha=.8, edgecolor="white", linewidth=1)
    a2.set_title("Dispersión horaria"); a2.set_xlabel("Hora del día")
    a2.set_ylabel("Potencia de planta (kW)")
    a2.set_xticks(range(0, 24, 3)); a2.set_xticklabels(range(0, 24, 3))
    fig.suptitle("Ciclo diurno de la planta", fontweight="bold", y=1.02)
    return _cerrar(fig, "fig02_perfil_diario.png")


def calendario_solar(planta: pd.Series) -> str:
    cal = planta.to_frame("kw")
    cal["fecha"] = cal.index.normalize(); cal["hora"] = cal.index.hour
    piv = (cal.pivot_table(index="fecha", columns="hora", values="kw",
                           aggfunc="mean").resample("W").mean())
    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(piv.values, aspect="auto", cmap=CMAP_SEQ, origin="lower",
                   extent=[0, 24, 0, len(piv)])
    cb = fig.colorbar(im, ax=ax); cb.set_label("Potencia media (kW)")
    cb.outline.set_visible(False)
    paso = max(1, len(piv) // 12)
    ax.set_yticks(range(0, len(piv), paso))
    ax.set_yticklabels([d.strftime("%Y-%m") for d in piv.index[::paso]], fontsize=9)
    ax.set_xticks(range(0, 25, 3)); ax.grid(False)
    ax.set_title("Calendario solar: potencia media por hora y semana")
    ax.set_xlabel("Hora del día"); ax.set_ylabel("Semana")
    return _cerrar(fig, "fig03_calendario.png")


def distribucion_potencia(planta: pd.Series) -> str:
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.hist(planta.dropna(), bins=120, color=AZUL, edgecolor="none")
    ax.set_yscale("log")
    ax.set_title("Distribución de la potencia de planta (5 min)")
    ax.set_xlabel("Potencia de planta (kW)")
    ax.set_ylabel("Frecuencia (escala logarítmica)")
    ax.annotate(f"{(planta == 0).mean()*100:.1f} % en 0 kW\n(noche)",
                (0, len(planta)), xytext=(80, -35), textcoords="offset points",
                fontsize=10, color=GRIS_TXT,
                arrowprops=dict(arrowstyle="->", color=GRIS_TXT, lw=1.2))
    return _cerrar(fig, "fig04_distribucion.png")


def benchmark(bench: pd.DataFrame, umbral: float = 97.0) -> str:
    colores = [VINO if malo else AZUL for malo in bench["bajo_rendimiento"]]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.bar(bench.index, bench["ratio_pct"], color=colores,
           edgecolor="white", linewidth=1.5)
    ax.axhline(100, color=GRIS_TXT, lw=1.4, ls="--", label="Mediana de la flota")
    ax.axhline(umbral, color=NARANJA, lw=1.4, ls=":",
               label=f"Umbral de bajo rendimiento ({umbral:.0f} %)")
    ax.set_ylim(85, 110)
    ax.set_title("Producción de cada inversor respecto a la mediana de la flota")
    ax.set_xlabel("Inversor"); ax.set_ylabel("% de la mediana de la flota")
    ax.legend(frameon=False, loc="upper left")
    for inv, valor, malo in zip(bench.index, bench["ratio_pct"],
                                bench["bajo_rendimiento"]):
        if malo:
            ax.annotate(f"{valor:.1f}", (inv, valor), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=9,
                        color=VINO, fontweight="bold")
    return _cerrar(fig, "fig05_benchmark_inversores.png")


def ratio_anual(ratio: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(12.5, 4.2))
    sns.heatmap(ratio, annot=True, fmt=".0f", cmap=CMAP_DIV, center=100,
                vmin=70, vmax=120, linewidths=1.5, linecolor="white", ax=ax,
                annot_kws={"fontsize": 7.5},
                cbar_kws={"label": "% de la mediana anual"})
    ax.set_title("Evolución anual del rendimiento relativo de cada inversor")
    ax.set_xlabel("Inversor"); ax.set_ylabel("Año")
    plt.setp(ax.get_yticklabels(), rotation=0)
    return _cerrar(fig, "fig06_ratio_anual.png")


def tipos_dia(lab: pd.DataFrame) -> str:
    orden = ["Despejado", "Parcial", "Nublado"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
    cnt = lab["tipo_dia"].value_counts().reindex(orden)
    barras = a1.bar(orden, cnt.values, color=[VERDE, NARANJA, AZUL],
                    edgecolor="white", linewidth=2)
    for b, v in zip(barras, cnt.values):
        a1.annotate(f"{v}\n({v/cnt.sum()*100:.1f} %)",
                    (b.get_x() + b.get_width()/2, v), xytext=(0, 5),
                    textcoords="offset points", ha="center", fontsize=10,
                    color=GRIS_TXT)
    a1.set_ylim(0, cnt.max()*1.22)
    a1.set_title("Clasificación de días por índice de claridad")
    a1.set_ylabel("Nº de días")
    for t, c in zip(orden, [VERDE, NARANJA, AZUL]):
        a2.hist(lab.loc[lab["tipo_dia"] == t, "energia_kwh"], bins=40,
                alpha=.72, label=t, color=c, edgecolor="none")
    a2.set_title("Energía diaria por tipo de día")
    a2.set_xlabel("Energía diaria (kWh)"); a2.set_ylabel("Nº de días")
    a2.legend(frameon=False)
    return _cerrar(fig, "fig07_tipos_dia.png")


def supervisado(yte: pd.Series, pred: np.ndarray, nombre: str, r2: float) -> str:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 8),
                                 gridspec_kw={"height_ratios": [1.15, 1]})
    a1.plot(yte.index, yte.values, color=GRIS_TXT, lw=1.5, label="Real")
    a1.plot(yte.index, pred, color=VINO, lw=1.5, alpha=.85,
            label=f"Predicho ({nombre})")
    a1.set_title("Energía diaria: real frente a predicha con datos hasta las 10:00")
    a1.set_ylabel("Energía (kWh)"); a1.legend(frameon=False)
    a2.scatter(yte, pred, s=16, color=AZUL, alpha=.5, edgecolor="none")
    hi = max(yte.max(), pred.max()) * 1.03
    a2.plot([0, hi], [0, hi], color=VINO, lw=1.6, ls="--",
            label="Predicción perfecta")
    a2.set_title(f"Dispersión predicho–real (R² = {r2:.3f})")
    a2.set_xlabel("Energía real (kWh)"); a2.set_ylabel("Energía predicha (kWh)")
    a2.legend(frameon=False)
    fig.tight_layout()
    return _cerrar(fig, "fig08_supervisado.png")


def importancias(imp: pd.Series) -> str:
    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.barh(imp.index, imp.values * 100, color=AZUL,
            edgecolor="white", linewidth=1.5)
    for i, v in enumerate(imp.values * 100):
        ax.annotate(f"{v:.1f} %", (v, i), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9.5,
                    color=GRIS_TXT)
    ax.set_xlim(0, imp.max() * 118)
    ax.set_title("Importancia de variables (Random Forest)")
    ax.set_xlabel("Importancia (%)")
    return _cerrar(fig, "fig09_importancias.png")


def clusters(Z: np.ndarray, etiquetas: np.ndarray, perfiles: pd.DataFrame) -> str:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for c in sorted(np.unique(etiquetas)):
        m = etiquetas == c
        a1.scatter(Z[m, 0], Z[m, 1], s=12, alpha=.6, color=CAT4[c % 4],
                   edgecolor="none", label=f"Grupo {c} (n={m.sum()})")
    a1.set_title("Días proyectados en las dos primeras componentes")
    a1.set_xlabel("PC1"); a1.set_ylabel("PC2")
    a1.legend(frameon=False, fontsize=9)

    horas = np.arange(perfiles.shape[1]) * 5 / 60
    for c in perfiles.index:
        a2.plot(horas, perfiles.loc[c].values, color=CAT4[int(c) % 4], lw=2.2,
                label=f"Grupo {c}")
    a2.set_title("Perfil medio de generación de cada grupo")
    a2.set_xlabel("Hora del día"); a2.set_ylabel("Potencia de planta (kW)")
    a2.set_xticks(range(0, 25, 4)); a2.legend(frameon=False, fontsize=9)
    fig.suptitle("Arquetipos de día descubiertos por PCA + k-means",
                 fontweight="bold", y=1.03)
    return _cerrar(fig, "fig10_clusters.png")


def forecasting(train: pd.Series, test: pd.Series,
                fcs: dict[str, np.ndarray]) -> str:
    fig, ax = plt.subplots(figsize=(12.5, 5))
    ax.plot(train.index[-90:], train.values[-90:], color=GRIS_GRID, lw=1.4,
            label="Historial")
    ax.plot(test.index, test.values, color=GRIS_TXT, lw=2.2, label="Real")
    estilos = {"Persistencia": (NARANJA, ":"), "Media movil 30d": (VERDE, "-."),
               "Holt-Winters": (VINO, "-"), "SARIMAX + Fourier": (AZUL, "--")}
    for nombre, (color, ls) in estilos.items():
        if nombre in fcs:
            ax.plot(test.index, fcs[nombre], color=color, lw=1.8, ls=ls,
                    label=nombre, alpha=.9)
    ax.set_title("Pronóstico de energía diaria a 60 días")
    ax.set_xlabel("Fecha"); ax.set_ylabel("Energía diaria (kWh)")
    ax.legend(frameon=False, ncol=3, fontsize=9)
    fig.autofmt_xdate()
    return _cerrar(fig, "fig11_forecasting.png")


def comparativa(met_sup: pd.DataFrame, met_fc: pd.DataFrame,
                ganador_sup: str, ganador_fc: str) -> str:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, met, ganador, titulo in (
            (a1, met_sup.sort_values("RMSE"), ganador_sup, "Supervisado"),
            (a2, met_fc.sort_values("RMSE"), ganador_fc, "Forecasting")):
        colores = [VERDE if m == ganador else AZUL for m in met["modelo"]]
        ax.barh(met["modelo"], met["RMSE"], color=colores,
                edgecolor="white", linewidth=1.5)
        for i, v in enumerate(met["RMSE"]):
            ax.annotate(f"{v:,.0f}", (v, i), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=9,
                        color=GRIS_TXT)
        ax.set_xlim(0, met["RMSE"].max() * 1.2)
        ax.set_title(f"{titulo} — RMSE (kWh)"); ax.set_xlabel("RMSE (kWh)")
    fig.suptitle("Comparación de modelos por tarea", fontweight="bold", y=1.03)
    return _cerrar(fig, "fig12_comparativa.png")
