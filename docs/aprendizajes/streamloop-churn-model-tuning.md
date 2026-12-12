# StreamLoop — Ajustando el Modelo de Cancelación
- **Qué pedía el reto:** Establecer una línea base para churn y demostrar un proceso ordenado de tuning con búsqueda aleatoria seguida por rejilla, sin fuga del test. Priorizar la detección de cancelaciones no detectadas.
- **Qué se hizo y decisiones clave:**
  - `src/tuning.py`: carga datos, convierte la variable objetivo y prepara `TotalCharges`; elimina el ID.
  - `src/tuning.py`: `ColumnTransformer` con imputación/codificación vive dentro de un `Pipeline`; split estratificado 80/20 ocurre antes del modelado.
  - `RandomizedSearchCV` cubre amplio espacio; `GridSearchCV` explora alrededor del mejor resultado aleatorio. Ambas usan recall, CV estratificada, `n_jobs=-1`, train solamente y `refit=True`.
  - `notebooks/churn_tuning.ipynb`: narrativa ejecutada documenta la línea base, búsqueda, CV, variabilidad, test final y conclusiones.
  - `tuning_report.md`: compara recall/precision/F1/AUPRC/ROC-AUC y el costo de falsos positivos frente a falsos negativos.
- **Conceptos clave:**
  - Pipeline sin fuga: imputadores y `OneHotEncoder` se ajustan dentro de cada fold de CV.
  - Recall como métrica de negocio: test recall aumenta de 0.4759 a 0.7807; FN caen de 196 a 82, FP suben de 114 a 258.
  - Variabilidad CV: el ganador Grid tiene recall medio 0.7886 y desviación 0.0270 en cinco folds.
  - Test set sellado: solo baseline y modelo final reportan resultados sobre test.
- **Comandos que conviene recordar:** `uv pip install --python .venv/bin/python -r requirements.txt`; `.venv/bin/jupyter nbconvert --to notebook --execute notebooks/churn_tuning.ipynb --output churn_tuning.executed.ipynb`.
- **Errores que aparecieron y cómo se resolvieron:** El notebook ejecutado desde `notebooks/` no tenía el root en `sys.path`; se añadió una resolución explícita de raíz del proyecto para importar `src.tuning` y localizar `data/`.
- **Dónde aplicarlo en el futuro:** Detección de fraude, fallas y riesgos cuando omitir positivos tiene un costo mayor; ajustar recall/umbral con costos de intervención reales.
- **Criterios oficiales y evidencia:**

| Criterio | Evidencia |
|---|---|
| Pipeline incluye preprocessing y clasificador | `src/tuning.py::build_pipeline`; salida notebook imprime pasos. |
| Baseline antes de tuning | `run_experiment`, baseline con parámetros por defecto; outputs ejecutados. |
| Randomized antes de Grid, ambos solo train | `src/tuning.py::run_experiment`; notebook inspecciona ambos `cv_results_`. |
| Métrica deliberada | `SCORING = "recall"`; motivación de costo en notebook y report. |
| Variación entre folds | `mean_test_score`/`std_test_score` de resultados CV en notebook y reporte. |
| Selección justificada | Mejor mean recall, std ~0.027; beneficio de FN contra FP explicado en `tuning_report.md`. |
| Comparación misma métrica | Métricas baseline y tuned evaluadas idénticamente en una sola partición de test. |
