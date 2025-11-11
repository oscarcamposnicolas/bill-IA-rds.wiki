# Fase 2: Detección de Bolas (P1)

Esta fase representa el núcleo del proyecto: el desarrollo del modelo de Deep Learning (`pool_hybrid.pt`) capaz de detectar y clasificar todas las bolas en la mesa. Esta fase cubre todo el *pipeline* de Machine Learning, desde la preparación de datos hasta el análisis de resultados.

---

## Pipeline Principal (Pasos 1-3)

### `prepare_yolo_dataset.py`
* **Propósito:** Garantizar la **reproducibilidad** y el **rigor estadístico** del entrenamiento. Su objetivo es dividir el conjunto total de imágenes y etiquetas en los tres subconjuntos necesarios: `train` (80%), `valid` (10%), y `test` (10%).
* **Funcionamiento:**
    1.  Crea la jerarquía de carpetas (`images/train`, `labels/train`, etc.).
    2.  Empareja cada imagen (`.jpg`) con su anotación (`.txt`).
    3.  Baraja aleatoriamente (`random.shuffle()`) el conjunto de datos.
    4.  Copia los pares a los directorios de destino.
* **Código Clave:**
    ```python
    train_index = int(total_count * TRAIN_RATIO)
    valid_index = int(total_count * (TRAIN_RATIO + VALID_RATIO))
    random.shuffle(pairs) 
    ```

### `train_yolo_model.py`
* **Propósito:** Entrenar el modelo de **Deep Learning** que detecta y localiza las bolas. Se basa en *Transfer Learning*, utilizando pesos pre-entrenados de la arquitectura YOLO (versión Nano) y ajustándolos al dominio del billar.
* **Metodología:**
    1.  Carga el modelo base (`yolov8n.pt`).
    2.  Utiliza **Parada Anticipada (`patience=30`)**. Esto detiene el entrenamiento si no hay mejora en la métrica de validación (val/loss), ahorrando tiempo y previniendo el **sobreajuste (overfitting)**.
    3.  Asegura que el entrenamiento se delegue a la GPU (`device='0'`).
* **Código Clave:**
    ```python
    model.train(
        data=DATA_YAML_PATH, 
        epochs=EPOCHS, 
        patience=PATIENCE
    )
    ```

### `test_model_folder.py`
* **Propósito:** Es la prueba de estrés (benchmarking) para validar la **robustez** y medir el **rendimiento** del modelo sobre un lote variado de imágenes.
* **Funcionamiento:**
    1.  Carga el modelo YOLO (`best.pt`) una sola vez.
    2.  Itera sobre todas las imágenes en el directorio `TEST_IMAGES_DIR`.
    3.  Calcula el tiempo total (`time.time()`) para derivar la **latencia promedio por imagen**.
    4.  Genera evidencia visual (`result.save()`) guardando las imágenes con los *bounding boxes* dibujados.
* **Código Clave:**
    ```python
    start_time = time.time()
    # ... (lógica de inferencia)
    total_time = end_time - start_time
    print(f"Tiempo promedio por imagen: {(total_time / len(image_files)):.2f} segundos/imagen")
    ```

---

## Utilidades de Análisis y Preparación

### `generate_graphs.py`
* **Propósito:** Utilidad de **Inteligencia de Datos** que transforma el `results.csv` del entrenamiento en gráficos. Es indispensable para el análisis visual de la convergencia y el sobreajuste.
* **Funcionamiento:** Usa `pandas` para leer el CSV y `seaborn` para plotear:
    1.  **Pérdidas de Entrenamiento/Validación:** La divergencia entre ambas curvas es el indicador clave de *overfitting*.
    2.  **Métricas de Detección:** Muestra el progreso de la precisión (`mAP50-95(B)`).
    3.  **Tasas de Aprendizaje:** Visualiza la estrategia del optimizador.
* **Código Clave:**
    ```python
    sns.lineplot(data=df, x="epoch", y="metrics/mAP50-95(B)", label="mAP50-95 (B)")
    ```

### `encontrar_mejor_epoca.py`
* **Propósito:** Utilidad de **análisis post-entrenamiento** para identificar el *checkpoint* del modelo que ofrece el mejor rendimiento. Evita usar el último *checkpoint* (potencialmente sobreajustado) y selecciona el punto de máxima precisión (`mAP`).
* **Funcionamiento:** Carga el `results.csv` con `pandas`, limpia los datos y busca el valor máximo en la columna de la métrica objetivo (ej. `metrics/mAP50(B)`), indicando la ruta al *checkpoint* óptimo (`epoch-N.pt`).
* **Código Clave:**
    ```python
    max_metric_value = df[metric_column].max()
    best_row = df[df[metric_column] == max_metric_value].iloc[0]
    best_epoch = int(best_row['epoch']) + 1
    ```

### `pre-labeling.py`
* **Propósito:** Herramienta de **Human-in-the-Loop (HIL)** para acelerar el etiquetado. Utiliza un *checkpoint* temprano del modelo para generar etiquetas preliminares en imágenes nuevas.
* **Funcionamiento:**
    1.  Carga un modelo YOLO semi-entrenado.
    2.  Ejecuta la predicción sobre imágenes sin etiquetar.
    3.  Filtra por confianza (`CONFIDENCE_THRESHOLD`).
    4.  Guarda las detecciones en formato `.txt`.
    5.  El anotador humano solo necesita *corregir* estas etiquetas, no crearlas desde cero.
* **Código Clave:**
    ```python
    x_center, y_center, w, h = boxes.xywhn[...] # Coordenadas normalizadas
    yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")
    ```

### `traducir_labels_a_schema_hibrido.py`
* **Propósito:** Módulo de **gestión de dataset** para migrar anotaciones de un esquema detallado (ej. 32 clases) a un esquema híbrido optimizado (ej. 16 clases).
* **Funcionamiento:** Utiliza un diccionario (`CLASS_MAPPING`) que define la relación (ej. M:1) entre los IDs de clase antiguos y los nuevos. Al reducir la complejidad de la clasificación, el modelo puede enfocarse mejor en la tarea de localización, mejorando la generalización.
* **Código Clave:**
    ```python
    new_class_id = mapping[old_class_id]
    parts[0] = str(new_class_id)
    new_lines.append(" ".join(parts))
    ```

### `inferencia_con_postproceso.py` y `inferencia_con_postproceso_debug.py`
* **Propósito:** Estos *scripts* son el núcleo de la **Fase 4 (Clasificador Híbrido)**.
* **Funcionamiento:**
    1.  **Detección (DL):** YOLO detecta las bolas.
    2.  **Extracción de Features:** Se construye un vector de conteo (`[be_count, classic_count]`).
    3.  **Clasificación (ML):** Un Random Forest (`.joblib`) consume este vector y predice el contexto ('Classic' o 'BE').
* *(Nota: La documentación completa de estos se moverá a la página del Wiki "Fase 4").*

### `test_model_ok.py` y `test_model.py`
* **Propósito:** Scripts de utilidad para pruebas de integración. `test_model.py` es un **simulador (mock)** que genera datos aleatorios, mientras que `test_model_ok.py` es una **prueba de humo (smoke test)** que carga el modelo real para una única inferencia y calcula los centroides.
* **Funcionamiento:** Usados para depurar el *pipeline* y la interfaz web sin depender de la latencia de la GPU.