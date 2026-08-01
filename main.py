# -*- coding: utf-8 -*-
"""Pipeline completo del proyecto: de los datos crudos a los resultados.

Uso
---
    python main.py

Requiere 2107_electrical_data.csv en la carpeta datos/ (ver README).
Genera 12 figuras en figuras/ y las tablas de metricas en resultados/.
"""
from __future__ import annotations

import json
import sys
import time
import warnings

import pandas as pd

from src import (benchmark, calidad, carga, config, forecasting, graficas,
                 no_supervisado, preparacion, supervisado)

warnings.filterwarnings("ignore")
pd.set_option("display.width", 120)


def titulo(texto: str) -> None:
    print("\n" + "=" * 74)
    print(texto)
    print("=" * 74)


def main() -> int:
    inicio = time.time()
    config.aplicar_estilo()
    config.crear_directorios()
    resumen_global: dict = {}

    # ---------------------------------------------------------------- 1
    titulo("1. COMPRENSION DEL PROBLEMA")
    try:
        df = carga.cargar_datos()
    except FileNotFoundError as exc:
        print(f"\nERROR: {exc}")
        return 1

    mapa = carga.mapear_columnas(df)
    estructura = carga.resumen_estructura(df, mapa)
    resumen_global["estructura"] = estructura

    print(f"Registros            : {estructura['filas']:,}")
    print(f"Columnas             : {estructura['columnas']}")
    print(f"Inversores           : {estructura['inversores']}")
    print(f"Senales faltantes    : {estructura['senales_faltantes']}")
    print(f"Periodo              : {estructura['inicio']} -> {estructura['fin']}")
    print(f"Cobertura de rejilla : {estructura['cobertura_rejilla_pct']} %")
    print(f"Memoria              : {estructura['memoria_mb']} MB")

    P0 = preparacion.matriz_potencia(df, mapa)
    planta0 = preparacion.potencia_planta(P0)
    noche = planta0[(planta0.index.hour < 5) | (planta0.index.hour > 21)]
    print(f"\nPotencia media nocturna : {noche.mean():.4f} kW")
    print(f"Registros en 0 kW       : {(planta0 == 0).mean()*100:.2f} %")
    print(f"Potencia maxima planta  : {planta0.max():.1f} kW")
    print(f"-> Planta solar fotovoltaica de ~{planta0.max():.0f} kW nominales")

    # ---------------------------------------------------------------- 2
    titulo("2. AUDITORIA DE CALIDAD")
    nulos = calidad.diagnostico_nulos(df)
    print(f"Celdas nulas    : {nulos['celdas_nulas']:,} ({nulos['pct_celdas']} %)")
    print(f"Filas con nulos : {nulos['filas_con_nulos']:,}")
    print(f"Nulos por fila  : {nulos['perfil_nulos_por_fila']}")

    apagon = calidad.detectar_apagon(df)
    print(f"\nApagon: {apagon['filas']:,} filas | {apagon['inicio']} -> {apagon['fin']}")
    print(f"  contiguo cada 5 min      : {apagon['contiguo_5min']}")
    print(f"  sensores siempre activos : {len(apagon['sensores_siempre_activos'])}")

    imposibles = calidad.detectar_lecturas_imposibles(df, mapa)
    print(f"\nLecturas fisicamente imposibles: {int(imposibles['n_lecturas'].sum())}")
    print(imposibles.to_string(index=False))

    df, n_filtradas = calidad.aplicar_filtro_fisico(df, mapa)
    print(f"\nFiltro fisico aplicado: {n_filtradas} lecturas invalidadas")

    resumen_global["nulos"] = nulos
    resumen_global["apagon"] = apagon
    resumen_global["lecturas_imposibles"] = imposibles.to_dict("records")

    # ---------------------------------------------------------------- 3
    titulo("3. PREPARACION DE DATOS")
    diaria, excluidos, planta = preparacion.construir_serie_diaria(df, mapa)
    print(f"Dias excluidos por instrumentacion insuficiente: {len(excluidos)}")
    if len(excluidos):
        print(excluidos.round(1).to_string())

    lab = preparacion.dias_modelables(diaria)
    print(f"\nClasificacion de dias:\n{diaria['tipo_dia'].value_counts().to_string()}")
    print(f"\nDias para modelado : {len(lab)}")
    print(f"Energia diaria     : media {lab['energia_kwh'].mean():,.0f} kWh, "
          f"max {lab['energia_kwh'].max():,.0f} kWh")

    resumen_global["dias_excluidos"] = [str(d.date()) for d in excluidos.index]
    resumen_global["tipos_dia"] = diaria["tipo_dia"].value_counts().to_dict()

    # ---------------------------------------------------------------- 4
    titulo("4. BENCHMARKING DE INVERSORES")
    P = preparacion.matriz_potencia(df, mapa)
    bench = benchmark.benchmark_inversores(P)
    ratio = benchmark.ratio_anual(P)
    diag = benchmark.resumen(bench, imposibles)

    print(bench.to_string())
    print(f"\nMediana de la flota        : {diag['mediana_flota_MWh']:.1f} MWh")
    print(f"Rango                      : {diag['ratio_min_pct']:.1f} % a "
          f"{diag['ratio_max_pct']:.1f} % ({diag['rango_pct']} puntos)")
    print(f"Bajo rendimiento           : {diag['bajo_rendimiento']}")
    print(f"Con sensor defectuoso      : {diag['con_sensor_defectuoso']}")
    print(f"Coinciden ambos conjuntos  : {diag['coinciden']}")
    resumen_global["benchmark"] = diag

    # ---------------------------------------------------------------- 5
    titulo("5. APRENDIZAJE SUPERVISADO")
    Xtr, Xte, ytr, yte, corte = supervisado.particion_cronologica(lab)
    print(f"Train: {len(Xtr)} dias | Test: {len(Xte)} dias (desde {corte.date()})")

    met_sup, preds, modelos = supervisado.entrenar_y_evaluar(Xtr, Xte, ytr, yte)
    print("\n" + met_sup.to_string(index=False))
    ganador_sup = supervisado.mejor_modelo(met_sup)
    imp = supervisado.importancia_variables(modelos)
    print(f"\nGanador: {ganador_sup}")
    print("\nImportancia de variables:")
    print((imp * 100).round(1).to_string())
    resumen_global["supervisado"] = {"ganador": ganador_sup,
                                     "metricas": met_sup.to_dict("records")}

    # ---------------------------------------------------------------- 6
    titulo("6. APRENDIZAJE NO SUPERVISADO")
    M = no_supervisado.matriz_perfiles(planta, lab.index)
    Mn = no_supervisado.normalizar_forma(M)
    pca, Z = no_supervisado.reducir_dimension(Mn)
    var = pca.explained_variance_ratio_
    print(f"Dias: {len(M)} | varianza PC1-3: {var[:3].sum()*100:.1f} %")

    sil = no_supervisado.curva_silueta(Z)
    print(f"Silueta por k: {sil}")
    km, etiquetas = no_supervisado.agrupar(Z, k=4)
    res_ns, cont = no_supervisado.caracterizar(etiquetas, M, lab)
    perfiles = no_supervisado.perfiles_medios(etiquetas, M)
    print("\n" + res_ns.to_string())
    print("\nGrupo descubierto vs clasificacion por umbrales:")
    print(cont.to_string())
    resumen_global["no_supervisado"] = {"silueta": sil, "k": 4,
                                        "grupos": json.loads(res_ns.to_json(orient="index"))}

    # ---------------------------------------------------------------- 7
    titulo("7. FORECASTING")
    s, train, test, fcs, met_fc, adf = forecasting.ejecutar(lab)
    print(f"ADF: estadistico {adf['estadistico']}, p = {adf['p_valor']:.2e} -> "
          f"{'estacionaria' if adf['estacionaria'] else 'NO estacionaria'}")
    print(f"Train: {len(train)} dias | Test: {len(test)} dias "
          f"({test.index.min().date()} a {test.index.max().date()})")
    print("\n" + met_fc.to_string(index=False))
    ganador_fc = met_fc.iloc[0]["modelo"]
    resumen_global["forecasting"] = {"ganador": ganador_fc, "adf": adf,
                                     "metricas": met_fc.to_dict("records")}

    # ---------------------------------------------------------------- 8
    titulo("8. FIGURAS")
    rutas = [
        graficas.serie_diaria(diaria, apagon),
        graficas.perfil_diario(planta),
        graficas.calendario_solar(planta),
        graficas.distribucion_potencia(planta),
        graficas.benchmark(bench),
        graficas.ratio_anual(ratio),
        graficas.tipos_dia(lab),
        graficas.supervisado(yte, preds[ganador_sup], ganador_sup,
                             met_sup.loc[met_sup["modelo"] == ganador_sup,
                                         "R2"].iloc[0]),
        graficas.importancias(imp),
        graficas.clusters(Z, etiquetas, perfiles),
        graficas.forecasting(train, test, fcs),
        graficas.comparativa(met_sup, met_fc, ganador_sup, ganador_fc),
    ]
    for r in rutas:
        print("  -", r.split("figuras")[-1].lstrip("\\/"))

    # ---------------------------------------------------------------- 9
    titulo("9. EXPORTACION DE RESULTADOS")
    diaria.to_csv(config.ruta_resultado("serie_diaria.csv"))
    bench.to_csv(config.ruta_resultado("benchmark_inversores.csv"))
    ratio.to_csv(config.ruta_resultado("ratio_anual_inversores.csv"))
    met_sup.to_csv(config.ruta_resultado("metricas_supervisado.csv"), index=False)
    met_fc.to_csv(config.ruta_resultado("metricas_forecasting.csv"), index=False)
    res_ns.to_csv(config.ruta_resultado("clusters.csv"))
    imposibles.to_csv(config.ruta_resultado("lecturas_imposibles.csv"), index=False)
    with open(config.ruta_resultado("resumen.json"), "w", encoding="utf-8") as fh:
        json.dump(resumen_global, fh, indent=2, ensure_ascii=False, default=str)
    print("Tablas y resumen.json escritos en resultados/")

    # ---------------------------------------------------------------- 10
    titulo("SINTESIS")
    print(f"Planta                  : ~{planta0.max():.0f} kW, "
          f"{estructura['inversores']} inversores")
    print(f"Bajo rendimiento        : {diag['bajo_rendimiento']} "
          f"(coinciden con sensores defectuosos: {diag['coinciden']})")
    r2_sup = met_sup["R2"].max()
    print(f"Supervisado (manana)    : {ganador_sup}, R2 = {r2_sup:.3f}")
    print(f"No supervisado          : 4 arquetipos de dia")
    print(f"Forecasting (historial) : {ganador_fc}, R2 = {met_fc['R2'].max():.3f}")
    print(f"\n10 horas de mediciones del dia valen mas que 6 anos de historial.")
    print(f"\nTiempo total: {time.time() - inicio:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
