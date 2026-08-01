# Diagnóstico y análisis predictivo de una planta fotovoltaica

Código del proyecto de minería de datos sobre `2107_electrical_data.csv`: seis años de
telemetría eléctrica (2017–2023) de una planta solar de 24 inversores, con resolución de
5 minutos.

**Universidad Politécnica de Chiapas** · Minería de Datos · Julio de 2026
Autor: `Leonardo Daniel Velasco Gomez` (`233409`)

Este repositorio contiene **únicamente el código**. El reporte en PDF y el notebook se
entregan por separado.

---

## Qué resuelve

El dataset llega sin documentación ni lista de problemas. La pregunta que se eligió atacar
es la que tiene valor operativo real:

> **¿Cuánta energía va a generar la planta hoy, y qué equipos no están rindiendo lo que
> deberían?**

De ahí salen las tres tareas de modelado del proyecto.

## Ejecución

```bash
pip install -r requirements.txt
```

Coloca `2107_electrical_data.csv` en `datos/` y ejecuta:

```bash
python main.py
```

Si el CSV ya está en otro sitio y no quieres duplicar 418 MB, apunta a él con una variable
de entorno:

```bash
RUTA_CSV_2107=/ruta/a/2107_electrical_data.csv python main.py
```

El pipeline completo tarda unos **20 segundos** y genera 12 figuras en `figuras/` y siete
tablas de métricas en `resultados/`. Ambas carpetas están en `.gitignore` por ser salidas
regenerables.

## Estructura

```
.
├── main.py                    # Orquesta el pipeline completo (9 etapas)
├── src/
│   ├── config.py              # Rutas, constantes del dominio y estilo de figuras
│   ├── carga.py               # Lectura del CSV y mapeo de columnas
│   ├── calidad.py             # Nulos, apagón de instrumentación, filtro físico
│   ├── preparacion.py         # Agregación diaria, control de instrumentación, variables
│   ├── benchmark.py           # Comparación de rendimiento entre los 24 inversores
│   ├── supervisado.py         # Regresión de energía diaria con datos de la mañana
│   ├── no_supervisado.py      # Arquetipos de día vía PCA + k-means
│   ├── forecasting.py         # Pronóstico con modelos de series de tiempo
│   └── graficas.py            # Generación de las 12 figuras
├── datos/                     # Vacía; aquí va el CSV (no se versiona)
├── requirements.txt
├── .gitignore
└── LICENSE
```

Los módulos son independientes entre sí salvo por `config`. `graficas` está separado del
análisis para que los módulos de modelado no dependan de matplotlib.

## Resultados

### Identificación del sistema

Se determinó sin documentación externa, a partir de los datos:

| Evidencia | Valor |
|---|---|
| Potencia media nocturna (22:00–05:00) | 0.0000 kW |
| Registros con potencia exactamente nula | 51.13 % |
| Hora del máximo de producción | 12:00–13:00 |
| Potencia máxima de planta | 721.6 kW |

Producción exactamente cero de noche durante seis años sin excepciones descarta un sistema
eólico. Es una **planta solar fotovoltaica de ~720 kW** con 24 inversores de ~30 kW.

### Hallazgo 1 — Cuatro inversores con bajo rendimiento sostenido

| Inversor | Energía (MWh) | % de la mediana |
|---|---|---|
| `inv_06` | 306.9 | **89.1 %** |
| `inv_07` | 309.3 | **89.8 %** |
| `inv_02` | 315.4 | **91.5 %** |
| `inv_04` | 322.5 | **93.6 %** |
| … 16 inversores entre 97.3 % y 102.7 % … | | |
| `inv_20` | 370.8 | 107.6 % |

Son **exactamente los mismos cuatro** que registran las 8 lecturas físicamente imposibles
del conjunto (hasta 1.38 × 10¹²). Dos indicios independientes apuntan a los mismos equipos.
`main.py` verifica esa coincidencia de forma programática y la reporta como
`coinciden: True`.

Los 24 inversores son idénticos, están en el mismo sitio y comparten el mismo clima, así
que una diferencia sostenida de 18.5 puntos porcentuales durante seis años no puede
explicarse por meteorología. **Recomendación: inspección física prioritaria de 02, 04, 06
y 07.**

### Hallazgo 2 — El apagón SCADA es una trampa de evaluación

Hay 6 días (2023-11-02 a 2023-11-07) en que 23 de 24 inversores dejan de reportar. Pero:

- Las 288 filas diarias **siguen existiendo**; solo los valores son nulos.
- `inv_03` continúa midiendo durante todo el periodo.

Como consecuencia, `sum(min_count=1)` devuelve la lectura de ese único inversor y esos días
registran 166–342 kWh (≈ 1/24 de lo normal), de modo que **parecen días muy nublados** en
lugar de días sin datos. Y caen al final de la serie: dentro de la ventana de prueba de
cualquier pronóstico.

Filtrar por número de registros diarios no los detecta. El control implementado en
`preparacion.control_instrumentacion()` cuenta **inversores activos**, no filas.

Sin ese control, el MAPE de los modelos de pronóstico pasaba de 38–43 % a 125–186 % y el
ordenamiento entre modelos se alteraba.

### Hallazgo 3 — Diez horas de datos valen más que seis años de historia

| Tarea | Información disponible | RMSE | R² |
|---|---|---|---|
| Supervisado | 10 h de mediciones del propio día | **560.7 kWh** | **0.842** |
| Forecasting | 6 años de historial, cero datos del día | 1 055.3 kWh | −0.069 |

Ambas predicen la misma variable. La única diferencia es qué información se permite usar.

**Supervisado** (predecir la energía del día con datos hasta las 10:00):

| Modelo | RMSE (kWh) | MAE (kWh) | R² | MAPE |
|---|---|---|---|---|
| Baseline (media del train) | 1 421.8 | 1 182.2 | −0.018 | 66.7 % |
| Ridge | 616.0 | 491.4 | 0.809 | 19.1 % |
| Random Forest | 590.4 | 354.3 | 0.825 | 13.4 % |
| **Gradient Boosting** | **560.7** | 355.0 | **0.842** | **13.1 %** |

**Forecasting** (60 días, sin datos del día a predecir):

| Modelo | RMSE (kWh) | MAE (kWh) | R² |
|---|---|---|---|
| **Holt-Winters** | **1 055.3** | 755.4 | −0.069 |
| SARIMAX + Fourier | 1 149.7 | 1 052.0 | −0.269 |
| Persistencia | 1 167.0 | 1 043.5 | −0.307 |
| Estacional (día del año) | 1 195.1 | 930.0 | −0.371 |
| Media móvil 30 d | 1 196.9 | **709.7** | −0.375 |

Ningún modelo supera R² = 0. **No es un fallo de implementación: es el techo del
problema.** La variabilidad diaria la domina la nubosidad, que no está en el dataset ni
puede deducirse del pasado de la serie. Que modelos sofisticados apenas superen a una media
móvil indica que faltan variables, no que falte complejidad.

### Hallazgo 4 — Un tipo de día que las reglas de negocio no ven

Agrupamiento no supervisado (PCA + k-means, k = 4) sobre la **forma** de la curva diaria
normalizada, no sobre su magnitud:

| Grupo | Días | Energía media | Claridad | Variabilidad | Lectura |
|---|---|---|---|---|---|
| 2 | 1 124 | 4 895 kWh | 0.920 | 20.7 | Despejado pleno |
| 1 | 488 | 3 495 kWh | 0.857 | 27.4 | Despejado con tarde nublada |
| 3 | 212 | 2 987 kWh | 0.584 | **53.8** | **Intermitente** |
| 0 | 300 | 1 279 kWh | 0.319 | 28.7 | Nublado cerrado |

El **grupo 3** es el resultado valioso: por energía total queda entre los grupos 1 y 0 y una
regla de umbrales lo mezcla con ellos, pero su variabilidad es el doble que la de cualquier
otro. Son los días de nubes de paso rápido, los que más estresan la operación de red. Solo
aparecen al agrupar por forma.

## Decisiones metodológicas

**Por qué no se predice la energía diaria con las mediciones del día completo.** Sería
trivial: la energía diaria es la suma de esas potencias, así que un modelo alimentado con
ellas alcanza R² ≈ 0.99 sin aportar nada. No es predicción, es reconstruir una suma a
partir de sus sumandos, y cuando esos datos existen el día ya pasó.

**Por qué k = 4 y no k = 2.** El coeficiente de silueta es casi plano entre k = 2 y k = 4
(0.487, 0.465, 0.469): diferencias de 0.02 caen dentro del ruido de reinicialización, así
que la métrica no discrimina. Cuando el criterio estadístico no decide, se decide por
utilidad operativa. Queda documentado en `no_supervisado.agrupar()` en lugar de presentar
k = 4 como si saliera de la métrica.

**Por qué los umbrales del filtro físico no salen de los datos.** Son criterio de
ingeniería: un inversor de 30 kW no puede entregar 105 kW y un string fotovoltaico no supera
los ~1 000 V DC por diseño. Están declarados en `config.LIMITES_FISICOS` para que sean
auditables.

## Reproducibilidad

- Semilla fija `RANDOM_STATE = 42` en Random Forest, Gradient Boosting, k-means y PCA.
- **Todas las particiones son cronológicas, nunca aleatorias.** En el modelo supervisado se
  entrena con el primer 80 % de los días y se evalúa con el 20 % posterior; en el
  pronóstico, con todo el historial salvo los últimos 60 días. Un split aleatorio sobre una
  serie temporal filtra información del futuro e infla las métricas.
- El `StandardScaler` va dentro de un `Pipeline`, de modo que se ajusta solo con el
  conjunto de entrenamiento.
- Las figuras usan una paleta verificada con un validador de accesibilidad cromática: la
  separación mínima entre pares bajo simulación de daltonismo (protanopía, deuteranopía y
  tritanopía) es ΔE = 8.1, por encima del umbral recomendado de 8.

## Requisitos

- Python 3.10 o superior
- ~3 GB de RAM libre (el dataset ocupa ~292 MB en memoria como `float32`)
- Tiempo de ejecución: ~20 segundos

## Referencias

- Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.
- Friedman, J. H. (2001). *Greedy Function Approximation: A Gradient Boosting Machine*.
  The Annals of Statistics, 29(5), 1189–1232.
- Rousseeuw, P. J. (1987). *Silhouettes: A Graphical Aid to the Interpretation and
  Validation of Cluster Analysis*. Journal of Computational and Applied Mathematics, 20,
  53–65.
- Dickey, D. A. y Fuller, W. A. (1979). *Distribution of the Estimators for Autoregressive
  Time Series with a Unit Root*. JASA, 74(366), 427–431.
- Hyndman, R. J. y Athanasopoulos, G. (2021). *Forecasting: Principles and Practice*
  (3ª ed.). OTexts.
- Tukey, J. W. (1977). *Exploratory Data Analysis*. Addison-Wesley.
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR, 12,
  2825–2830.
- Seabold, S. y Perktold, J. (2010). *statsmodels: Econometric and Statistical Modeling
  with Python*. Proc. 9th Python in Science Conference.
- McKinney, W. (2010). *Data Structures for Statistical Computing in Python*. Proc. 9th
  Python in Science Conference, 56–61.
- Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment*. CiSE, 9(3), 90–95.

Conjunto de datos proporcionado por el docente de la asignatura.

Todo el código de este repositorio es original. No se reutilizaron notebooks ni código de
terceros, de compañeros, de repositorios públicos ni de plataformas de competición.

## Licencia

MIT. Ver [LICENSE](LICENSE).
