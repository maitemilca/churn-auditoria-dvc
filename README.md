# Auditoría de reproducibilidad del modelo de churn

Este repositorio simula un proyecto bancario que utiliza Git y DVC. El conjunto de datos se encuentra actualmente en su versión 3, mientras que la auditoría solicita reproducir la métrica obtenida con la versión 1.

## Estructura

- `train.py`: entrena el modelo y genera `metrics.json`.
- `params.json`: contiene los parámetros del entrenamiento.
- `data/customers.csv`: archivo controlado por DVC.
- `data/customers.csv.dvc`: puntero a la versión activa del conjunto de datos.
- `audit/reporte_2026-07-10.md`: registro de la métrica reportada por auditoría.
- `ENUNCIADO.md`: actividad que debe resolverse.

## Preparación del entorno

Se recomienda crear un entorno virtual e instalar las dependencias indicadas en `requirements.txt`. DVC también debe encontrarse instalado y disponible desde la terminal.

El repositorio ya contiene el historial Git, las etiquetas y la caché local de DVC necesarias para desarrollar la actividad. No se requiere configurar almacenamiento remoto.
