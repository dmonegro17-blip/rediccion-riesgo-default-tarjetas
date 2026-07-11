# Predicción de riesgo de default en tarjetas de crédito

Modelo de clasificación para identificar, en el momento de la solicitud, qué clientes tienen mayor probabilidad de caer en mora. Primer proyecto end-to-end de Data Science: limpieza de datos, ingeniería de variables, manejo de desbalance de clases, comparación de modelos y selección de threshold de decisión.

## Contexto

En un caso real, este tipo de modelo le sirve a un equipo de riesgo crediticio para decidir a quién aprobar — balanceando dos costos que no son iguales: rechazar a un cliente que sí habría pagado, vs. aprobarle a alguien que terminará en default.

## Datos

Dataset público de Kaggle ([Credit Card Approval Prediction](https://www.kaggle.com/datasets/rikdifos/credit-card-approval-prediction)) — dos tablas (datos del solicitante + historial de pago) unidas por ID. 1,548 solicitantes, 19 variables antes de limpieza.

**Desbalance de clases:** ~91% de clientes sin default, ~9% con default. Esto condiciona casi todas las decisiones del proyecto, desde qué métrica usar hasta cómo dividir train/test.

## Proceso

- Limpieza de nulos con distinta estrategia según el caso: imputación para variables numéricas, categoría explícita para "sin ocupación reportada", eliminación directa donde la proporción de nulos era mínima.
- Tratamiento de outliers (rango intercuartílico).
- Ingeniería de variables: antigüedad laboral, edad, presupuesto familiar per cápita, agrupación de categorías con muestra insuficiente.
- Codificación one-hot y estandarización — el split train/test se hace antes de escalar, y el escalador se ajusta solo sobre entrenamiento, para evitar fuga de información hacia el conjunto de prueba.
- Comparación de tres modelos: regresión logística, árbol de decisión y Random Forest.
- Selección de threshold de decisión vía el estadístico J de Youden sobre la curva ROC, en vez del 0.5 por defecto.
- Diagnóstico de sobreajuste comparando AUC de entrenamiento vs. prueba, con un barrido de hiperparámetros (`max_depth`, `min_samples_leaf`) para los modelos de árbol.
- Interpretabilidad: importancia de variables (Random Forest) y coeficientes (regresión logística).

## Resultados

| Modelo | AUC (test) | Recall (clase 1) | F1-score |
|---|---|---|---|
| Random Forest | 0.800 | 0.588 | 0.522 |
| Árbol de Decisión | 0.712 | 0.490 | 0.490 |
| Regresión Logística | 0.639 | 0.608 | 0.286 |

Random Forest tiene el mejor poder de ranking, pero también la mayor brecha entre AUC train y test — el barrido de hiperparámetros mostró que, para este dataset, ninguna profundidad elimina esa brecha sin sacrificar la mayor parte de su ventaja sobre la regresión logística.

## Limitaciones conocidas

- Dataset pequeño (1,541 clientes tras limpieza, ~9% con default) — con tan pocos positivos en el set de prueba, estas métricas tienen varianza considerable y no deberían leerse como precisas a la tercera cifra decimal.
- El tratamiento de outliers en la antigüedad laboral probablemente mezcla clientes jubilados o sin empleo activo con clientes de antigüedad real similar, perdiendo esa distinción.
- El threshold elegido balancea sensibilidad y especificidad por igual; en un caso de uso real, el costo de rechazar un cliente bueno vs. aprobar uno malo casi nunca es simétrico, y el threshold de producción debería reflejar ese costo real.

## Próximos pasos

- Validar los resultados con validación cruzada en vez de un solo split.
- Incorporar una variable explícita para clientes sin empleo activo, en vez de dejar que el tratamiento de outliers absorba esa señal.
- Definir junto al área de negocio el costo relativo de cada tipo de error para fijar el threshold de producción.

## Herramientas

Python, pandas, scikit-learn, matplotlib, seaborn. Usé Claude como apoyo activo durante el proyecto — para revisar código, encontrar errores metodológicos (fuga de datos, sobreajuste, elección de threshold) y entender el porqué detrás de cada técnica.
