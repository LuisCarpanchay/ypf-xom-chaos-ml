# Dinámica Caótica, Regímenes de Mercado y Pronóstico Financiero: YPF vs. ExxonMobil

Estudio comparativo de series temporales financieras que combina **sistemas dinámicos no lineales (Teorema de Takens y Exponentes de Lyapunov)**, **detección no supervisada de regímenes (K-Means vs. Hidden Markov Models)** y **modelos predictivos estacionarios (Ridge, LightGBM + SHAP y LSTM)** sobre dos activos del mismo sector energético expuestos a entornos macroeconómicos opuestos: **ExxonMobil (XOM)** e **YPF (ADR)**.

> **Nota sobre origen y evolución del proyecto:** La etapa exploratoria inicial nació como Trabajo Final Integrador grupal en la Diplomatura en Ciencia de Datos Aplicada (FCEJyS — UNSa). Esta **Versión 2.0** constituye una reingeniería y extensión individual orientada a producción analítica: corrige problemas de fuga temporal (*look-ahead bias*) y extrapolación de precios en niveles, incorpora modelos HMM de volatilidad, migra el modelado supervisado a retornos estacionarios acotados al horizonte de Lyapunov, agrega explicabilidad con valores SHAP y valida con *Walk-Forward Validation*.

---

## 1. Diagnóstico Estadístico y Topología del Caos (1993–2026)

Sobre más de 30 años de cotización diaria sincronizada (solo *forward-fill* causal, sin *backfill*), las pruebas de **Jarque-Bera**, **ADF** y **KPSS** confirman que los retornos logarítmicos son estacionarios pero fuertemente no normales (colas pesadas y asimetría negativa, especialmente en YPF).

La reconstrucción del espacio de fases mediante Información Mutua $I(\tau)$, Falsos Vecinos Más Cercanos (FNN) y el algoritmo de Rosenstein revela caos determinista en ambos activos, cuantificando el costo de la volatilidad macroeconómica local:

- **ExxonMobil (XOM):** retardo óptimo $\tau = 5$ días, dimensión $m = 6$, horizonte de predictibilidad de Lyapunov $T_L \approx 10.7$ días hábiles.
- **YPF (ADR):** retardo óptimo $\tau = 3$ días, dimensión $m = 6$, horizonte de predictibilidad reducido a $T_L \approx 6.25$ días hábiles (~42% menos memoria predecible que XOM).

---

## 2. Regímenes de Mercado: Nivel (K-Means) vs. Volatilidad (HMM)

Mientras que K-Means sobre el espacio de fases de precios segmenta principalmente niveles históricos (*Crisis / Transición / Auge*), un **Modelo Oculto de Markov Gaussiano (HMM)** sobre tendencia y volatilidad móvil de 20 días captura los regímenes reales de riesgo y turbulencia:

**Perfil de regímenes HMM — YPF (1993–2026):**

| Régimen | Días | Volatilidad Anualizada | Persistencia Diaria (Markov) |
| :--- | :---: | :---: | :---: |
| **0: Calma** | 3.147 | 21,43% | 97,85% |
| **1: Moderado** | 3.526 | 38,35% | 96,71% |
| **2: Turbulencia** | 1.678 | 69,69% | 96,89% |

<img width="1481" height="784" alt="celda4" src="https://github.com/user-attachments/assets/e9984129-27fb-4bb2-a8b1-0dc21f5c9f8c" />

---

## 3. Pronóstico Out-of-Sample en Retornos Estacionarios (2021–2026)

### Resolución del sesgo de extrapolación
Al modelar precios crudos en dólares con `MinMaxScaler`, los modelos no lineales fallan cuando el activo supera máximos históricos fuera del rango de entrenamiento (MAE inicial de 4,33 USD / MAPE 10,83%). Al reformular el problema sobre **retornos logarítmicos estacionarios**, acotando la ventana temporal al horizonte de Lyapunov ($6$ días) y reconstruyendo el precio mediante $\hat{P}_{t+1} = P_t \cdot e^{\hat{r}_{t+1}}$, el sesgo desaparece por completo:

| Modelo (Test Set 2025–2026) | RMSE (USD) | MAE (USD) | MAPE (%) | RMSE Retorno (%) | Acierto Direccional (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LSTM en Retornos (Ventana = 6d)** | **1,1357** | **0,8217** | **2,11%** | **3,117%** | **55,24%** |
| Benchmark Naive (Random Walk) | 1,1428 | 0,8287 | 2,12% | 3,130% | 55,24% |
| Ridge (Retornos + Exógenas) | 1,1456 | 0,8305 | 2,14% | 3,145% | 53,15% |
| LightGBM (Retornos + Exógenas) | 1,1987 | 0,8858 | 2,27% | 3,227% | 44,41% |

### Validación Walk-Forward (5 folds cronológicos)
La evaluación con `TimeSeriesSplit` confirma la hipótesis de eficiencia débil en retornos diarios: los modelos regularizados (Ridge) y de árboles (LightGBM) igualan o superan marginalmente al *Random Walk* en ventanas de tendencia ordenada (por ejemplo, Fold 3 con 57,38% de acierto direccional), pero sufren degradación ante cambios bruscos de régimen.

### Explicabilidad con SHAP Values
El análisis SHAP sobre las 25 variables estacionarias (ETF `ARGT`, `XLE`, `WTI`, `Brent`, `Gas`, `VIX`, `TNX_10Y`, `DXY`, volatilidad móvil y rezagos dentro del horizonte de Lyapunov) muestra que el retorno diario de YPF responde principalmente a la dinámica del mercado argentino (`ret_ARGT`, `ret_ARGT_lag2`) y a la memoria de corto plazo del propio activo (lags 1 a 6), complementada por gas natural, sector energético estadounidense y dólar global (`DXY`).

<img width="769" height="614" alt="celda5" src="https://github.com/user-attachments/assets/06cfcb05-f1a9-4752-b9c9-8fededf3f130" />

<img width="1584" height="484" alt="celda6" src="https://github.com/user-attachments/assets/e0c0f75c-e49d-48cd-9f9b-5ce9dd98e03b" />

---

## 4. Tecnologías y Reproducibilidad

- **Stack:** Python, NumPy, pandas, SciPy, statsmodels, scikit-learn, hmmlearn, LightGBM, SHAP, TensorFlow/Keras, Matplotlib, Seaborn, Plotly, yfinance.
- **Ejecución:**
```bash
pip install -r requirements.txt
jupyter notebook ypf_xom_chaos_ml_v2.ipynb
```
