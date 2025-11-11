# Fase 6: Detección de Troneras (P1.5) - Solución Semántica

Esta fase se inició para resolver un **desafío crítico** identificado en la Fase 5: la **ambigüedad de la orientación de la mesa**. Debido a la distorsión de la perspectiva, un análisis geométrico simple de las longitudes de los bordes (`ancho_promedio` vs. `alto_promedio`) fallaba al intentar determinar cuál era el "lado largo" y el "lado corto" de la mesa.

La solución fue desarrollar un **segundo modelo de Deep Learning (P1.5)**, un detector especializado cuyo único propósito es encontrar las 6 troneras y clasificarlas como `pocket_corner` (esquina) o `pocket_side` (lateral).

El *output* de este modelo (una lista de coordenadas de troneras) se utiliza como una **característica semántica invariante a la perspectiva** para determinar la orientación real de la mesa en la Fase 8.

---

## Pipeline de Creación del Modelo de Troneras

Para crear este modelo especializado, se replicó la metodología de ingeniería de datos de las Fases 2 y 3.

### `convertir_ls_a_yolo.py` (Paso 2)

* **Propósito:** Traducir las anotaciones de troneras (en formato JSON de Label Studio) al formato YOLO (`.txt`).
* **Metodología y Robustez:** Este script fue fundamental para la calidad del dataset.
    1.  **Saneamiento de Nombres:** Incluye lógica para corregir los nombres de archivo (`.replace(" ", "_")`) y asegurar que las imágenes (`.jpg`) coincidan con sus etiquetas (`.txt`).
    2.  **Robustez de Punto Flotante:** Implementa `numpy.clip()` durante la conversión de coordenadas (LS a YOLO). Esto fuerza a que los valores estén en el rango `[0.0, 1.0]`, eliminando los errores de precisión (`-0.000...`) que de otra manera causaban fallos en la aumentación.
* **Código Clave (Robustez):**
    ```python
    x_min_norm = np.clip(x_min_norm, 0.0, 1.0)
    y_min_norm = np.clip(y_min_norm, 0.0, 1.0)
    # ...
    x_center = (x_min_norm + x_max_norm) / 2.0
    ```

### `aumentar_dataset_pockets.py` (Paso 1)

* **Propósito:** Expandir artificialmente el dataset de troneras (de 52 imágenes a 780) para garantizar que el modelo aprenda a detectar troneras bajo cualquier condición de iluminación, ángulo y rotación.
* **Metodología (Debug Crítico):**
    1.  **Pipeline (Albumentations):** Utiliza un *pipeline* de `albumentations` con `format="yolo"`.
    2.  **Saneamiento de Datos (np.clip):** Durante el proceso de *debugging*, se descubrió un `ValueError` (`Expected y_min... got -4.99e-07`). Se identificó que `albumentations` estaba recreando el error de punto flotante internamente.
    3.  **Solución:** La solución fue "lavar" los datos leídos del `.txt` antes de pasarlos a `albumentations`. El script convierte el formato YOLO a `min/max`, aplica `np.clip` para limpiar los valores, y luego los vuelve a convertir a formato YOLO (`x_clean, y_clean...`).
* **Código Clave (Saneamiento en Carga):**
    ```python
    # Convierte a min/max
    y_min = y_center_norm - (height_norm / 2)
    # Aplica clip
    y_min = np.clip(y_min, 0.0, 1.0)
    # Vuelve a convertir a YOLO
    y_clean = (y_min + y_max) / 2
    # Pasa el dato limpio a albumentations
    bboxes.append([x_clean, y_clean, w_clean, h_clean])
    ```

### `verificar_etiquetas_yolo.py` (Paso 3)

* **Propósito:** Utilidad de **Control de Calidad (QC)** para validar visualmente el dataset de troneras *después* de la conversión y aumentación.
* **Funcionamiento:** Itera sobre el dataset, realiza la conversión inversa (YOLO a Píxel) y dibuja los *bounding boxes* en la imagen (`cv2.rectangle`), permitiendo una inspección humana para confirmar que las etiquetas son correctas antes del entrenamiento.

### `split_dataset.py` (Paso 4)

* **Propósito:** Garantizar la **reproducibilidad** y el **rigor estadístico** del entrenamiento.
* **Funcionamiento:** Toma el conjunto de datos aumentado (780 imágenes) y aplica un barajado aleatorio (`random.shuffle()`) seguido de una división 80/10/10 en las carpetas `train/`, `valid/` y `test/` que YOLO espera.

---

## Entrenamiento y Validación del Modelo

### `train_yolo_model.py` (Paso 5)

* **Propósito:** Entrenar el modelo YOLO (`pocket_detector.pt`) especializado en las 2 clases: `pocket_corner` y `pocket_side`.
* **Metodología:** Utiliza *Transfer Learning* (`yolov8n.pt`) y **Parada Anticipada (`patience=30`)** para seleccionar automáticamente el *checkpoint* con el mejor `mAP` y evitar el sobreajuste.

### `test_model_folder.py` (Paso 6)

* **Propósito:** **Benchmarking y validación funcional** del nuevo modelo de troneras.
* **Funcionamiento:** Ejecuta la inferencia sobre el conjunto de `test/` (imágenes que el modelo nunca ha visto) para generar evidencia visual (`result.save()`) y medir la latencia promedio por imagen. Los resultados de alta confianza (ej. > 0.85) validaron que el modelo estaba listo para la integración.