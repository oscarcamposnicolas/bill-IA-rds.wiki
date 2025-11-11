# Fase 3: Pipeline de Datos y Gestión (Label Studio)

Esta fase describe el *pipeline* de ingeniería de datos (`ETL`) construido para la adquisición, anotación y gestión del dataset de detección de bolas (P1). El uso de la herramienta **Label Studio** y *scripts* de automatización fue fundamental para crear un dataset de alta calidad y consistencia.

El flujo de trabajo de esta fase es cíclico (Human-in-the-Loop) y se compone de los siguientes pasos:

---

## `generar_json_para_label_studio.py` (Paso 3)

* **Propósito:** Es la etapa de **preparación de metadatos** para el etiquetado masivo. Genera un archivo JSON estructurado que actúa como *manifiesto* de las tareas de anotación, el cual es el formato de importación estándar de Label Studio.
* **Funcionamiento:**
    1.  Escanea el directorio de imágenes sin procesar.
    2.  Formatea cada imagen como una tarea JSON, construyendo la URL/ruta (`image_url`) que el servidor de Label Studio usará para encontrar el archivo.
    3.  El resultado es un array JSON listo para ser importado en la API o la interfaz web de Label Studio.
* **Código Clave:**
    ```python
    task_data = {
        "data": {
            "image_url": image_url
        }
    }
    ```

## `label-studio.py` (Paso 2)

* **Propósito:** Este módulo es la capa de **automatización** que conecta el dataset local con el servidor de anotación. Sitúa el proyecto en una metodología **Human-in-the-Loop (HIL)**.
* **Funcionamiento:**
    1.  Utiliza la **API REST** de Label Studio y la librería `requests` para crear tareas de etiquetado.
    2.  Las imágenes locales se codifican en **Base64** (para archivos pequeños) o se referencian por URL.
    3.  Las tareas se envían en un **lote** al *endpoint* `/api/projects/{id}/import`, eliminando la necesidad de subidas manuales.
* **Código Clave:**
    ```python
    image_data = base64.b64encode(f.read()).decode('utf-8')
    task = {
        "data": {
            "image_url": f"data:image/jpeg;base64,{image_data}"
        }
    }
    ```

## `convertir_ls_a_yolo.py` (Paso 4)

* **Propósito:** Componente de **transformación de datos** que traduce el *output* de Label Studio (JSON) al formato de entrenamiento estándar de YOLO (`.txt`).
* **Funcionamiento:**
    1.  **Traducción de Coordenadas:** Convierte las coordenadas de Label Studio (`X_min`, `Y_min`, `W`, `H` en %) al formato YOLO (`X_center`, `Y_center`, `W`, `H` normalizado).
    2.  **Saneamiento de Nombres:** Limpia los nombres de archivo (`image_filename`) de prefijos o IDs internos de Label Studio.
    3.  **Robustez de Punto Flotante:** Utiliza `numpy.clip()` para forzar que todas las coordenadas estén en el rango `[0.0, 1.0]`, previniendo errores de `ValueError` (`-0.000...`) durante la aumentación.
* **Código Clave:**
    ```python
    x_min_norm = np.clip(x_min_norm, 0.0, 1.0)
    y_min_norm = np.clip(y_min_norm, 0.0, 1.0)
    # ...
    x_center = (x_min_norm + x_max_norm) / 2.0
    ```

## `aumentar_dataset_be.py` (Paso 1)

* **Propósito:** Módulo de **aumentación de datos** para expandir artificialmente el dataset de entrenamiento (ej. Black Edition) y mejorar la robustez del modelo YOLO contra el sobreajuste.
* **Metodología:** Utiliza la librería **Albumentations** por su capacidad para **recalcular automáticamente las coordenadas de las *bounding boxes* (bboxes)** tras cada transformación.
* **Pipeline de Aumentación:**
    1.  **Variación Geométrica:** `ShiftScaleRotate` (simula ángulos de cámara) y `HorizontalFlip`.
    2.  **Variación Fotométrica:** `RandomBrightnessContrast` y `HueSaturationValue` (simula iluminación y sombras).
* **Código Clave:**
    ```python
    TRANSFORM_PIPELINE = A.Compose(
        [
            A.HorizontalFlip(p=0.5), 
            A.ShiftScaleRotate(..., p=0.5), 
            A.RandomBrightnessContrast(..., p=0.5),
        ],
        bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]),
    )
    ```

## `verificar_etiquetas_yolo.py` (Paso 5)

* **Propósito:** Utilidad esencial de **Control de Calidad (QC)** para validar visualmente el resultado del *pipeline* de conversión y aumentación.
* **Funcionamiento:**
    1.  Itera sobre el dataset final (ej. `train/`).
    2.  Lee el archivo `.txt` y realiza la **conversión inversa** (de formato YOLO normalizado a coordenadas de píxeles).
    3.  Utiliza OpenCV (`cv2.rectangle`) para dibujar las *bboxes* sobre la imagen.
    4.  Muestra la imagen al usuario (`cv2.imshow`) para inspección humana, confirmando que las etiquetas no están corruptas o desalineadas.
* **Código Clave:**
    ```python
    w_pix = int(width * img_width)
    x_min = x_center_pix - w_pix // 2
    cv2.rectangle(image, (x_min, y_min), (x_max, y_max), color, 2)
    ```

## `unificar_y_dividir_completo.py` (Paso 6) y `procesador_final.py` (Paso 7)

* **Propósito:** Estos *scripts* son utilidades de **gestión de dataset de alto nivel** para consolidar datos de múltiples fuentes (ej. 'dataset_v1', 'dataset_aumentado_v2') en un único conjunto de datos final.
* **Funcionamiento:**
    1.  **Unificación:** Escanean varios directorios de origen y crean un mapa único de pares imagen/etiqueta para eliminar duplicados.
    2.  **División:** Aplican la división final 80/10/10 (`random.shuffle()`).
    3.  **Limpieza (QC):** El `procesador_final.py` realiza una última pasada para mover archivos "huérfanos" (imágenes sin etiqueta o viceversa) a una carpeta de **cuarentena**, asegurando la máxima integridad del dataset que se envía al entrenamiento.
* **Código Clave (Limpieza):**
    ```python
    # Comprueba la existencia del par
    if base_name not in base_names:
        is_valid = False
        shutil.move(img_path, os.path.join(quarantine_dir, img_filename))
    ```