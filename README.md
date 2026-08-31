# tasacion-inmobiliaria-ml
### Tasación automática de inmuebles con Machine Learning
Proyecto de regresión para estimar el precio de venta de inmuebles a partir de sus características (ciudad, superficie, estado, antigüedad, extras). Compara un modelo lineal frente a un Random Forest optimizado con GridSearchCV, valida los resultados con validación cruzada de 5 folds, y analiza qué variables pesan más en la predicción.

### Herramientas
Python · pandas · scikit-learn (Pipeline, ColumnTransformer, GridSearchCV, cross_val_score) · matplotlib

### Resultado principal
- Random Forest: MAE ≈ 58.000 € (≈11,5% de error sobre un precio medio de ~504.000 €), frente a ≈70.000 € del modelo lineal.
- La superficie (m²) concentra ~70% del peso de la predicción, seguida de la ciudad (Madrid y Barcelona).
- El ajuste de hiperparámetros confirmó que el modelo ya operaba cerca de su límite con los datos disponibles — la siguiente mejora pasaría por enriquecer el dataset, no por tocar el modelo.

### Nota sobre los datos
Dataset sintético generado con lógica de mercado realista (no un dataset descargado), para poder controlar el proceso completo y validar el pipeline de principio a fin.
