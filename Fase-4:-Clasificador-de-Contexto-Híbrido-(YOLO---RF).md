# Fase 4: Clasificador de Contexto Híbrido (YOLO + RF)

Esta fase describe la implementación de un **sistema de IA híbrido** avanzado. El objetivo de esta fase era dotar al sistema de la capacidad de **razonamiento de alto nivel** para clasificar el "contexto" de la mesa (ej., si se está jugando con la "Black Edition" o la "Clásica"), una tarea que un simple detector de objetos no puede realizar.

El *pipeline* de esta fase consiste en usar un modelo de Deep Learning (YOLO) como un **extractor de características** y un modelo de Machine Learning Clásico (Random Forest) como un **clasificador de decisión**.

---

## `generar_meta_dataset.py` (Paso 1: Ingeniería de Features)

* **Propósito:** Este módulo es la pieza inicial del sistema híbrido. Su función es construir el conjunto de datos de entrenamiento para el Random Forest, transformando la salida visual (detecciones de YOLO) en un formato de **características numéricas (features)**.
* **Funcionamiento (Feature Engineering):**
    1.  **Detección (DL):** Se utiliza el modelo YOLO (P1) para detectar todas las bolas en un conjunto de imágenes de entrenamiento etiquetadas con el contexto verdadero (*ground truth*).
    2.  **Extracción de Features (Conteo):** La salida de YOLO (los IDs de clase) se traduce inmediatamente a **características de conteo**. El script cuenta cuántas bolas pertenecen al contexto 'Black Edition' (`be_count`) y cuántas al 'Classic' (`classic_count`).
    3.  **Meta-Dataset:** Estos conteos se registran junto con la etiqueta de contexto real en un archivo CSV. Este CSV es el **Meta-Dataset** que se utilizará para entrenar el Random Forest.
* **Código Clave (Puente DL -> ML):**
    ```python
    if class_id in CLASSES_CONTEXT['BE']:
        be_count += 1
    # ...
    record = {
        'feature_be_count': be_count,
        'feature_classic_count': classic_count,
        'target_context': ground_truth_label 
    }
    ```

## `entrenar_clasificador_contexto.py` (Paso 2: Entrenamiento del Clasificador)

* **Propósito:** Este módulo entrena y persiste el modelo de **Random Forest** que clasifica el contexto de la mesa. Es el "cerebro" de decisión de la Fase 4.
* **Metodología:**
    1.  **Input de Features:** El modelo se entrena exclusivamente con el **Meta-Dataset** (el CSV de conteos), no con imágenes.
    2.  **Algoritmo:** Se utiliza **Random Forest** (de `scikit-learn`) por su robustez, su capacidad para manejar la no-linealidad y su alta interpretabilidad.
    3.  **Persistencia:** El modelo entrenado se guarda en el disco (`context_classifier.joblib`) para ser cargado por el motor de inferencia en tiempo real.
    4.  **Validación:** Se realiza una división de datos (Train/Test split) y se evalúa el rendimiento (`accuracy_score`, `classification_report`) para validar la precisión del clasificador.
* **Código Clave:**
    ```python
    rf_model = RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_SEED)
    rf_model.fit(X_train, y_train)
    joblib.dump(rf_model, output_path)
    ```

## `inferencia_sistema_completo.py` (Paso 3: Validación del Pipeline Híbrido)

* **Propósito:** Este módulo es el script de **evaluación final** para el *pipeline* híbrido. Su función es simular el entorno de arbitraje, ejecutando la cadena completa de inferencia (YOLO $\rightarrow$ Extracción de Features $\rightarrow$ Random Forest) y comparando el resultado con una **verdad fundamental (Ground Truth)**.
* **Funcionamiento (Validación de Robustez):**
    1.  **Carga de GT:** Carga un CSV que contiene los nombres de las imágenes de prueba y sus etiquetas de contexto verdaderas (`y_true`).
    2.  **Ejecución de la Cadena:** Por cada imagen, ejecuta la inferencia YOLO, transforma los datos en el vector de conteo (`be_count`, `classic_count`), y predice el contexto con el Random Forest (`y_pred`).
    3.  **Evaluación:** Compara `y_true` vs. `y_pred` y genera un informe final de precisión (`accuracy_score`), proporcionando evidencia numérica de la viabilidad de la solución híbrida.
* **Código Clave (Evaluación):**
    ```python
    accuracy = accuracy_score(y_true, y_pred)
    print(classification_report(y_true, y_pred))
    ```

## `motor_inferencia.py` (Módulo de Producción)

* **Propósito:** Este es el **componente de producción** que combina toda la lógica de la Fase 4 en una única función (`realizar_inferencia_hibrida`) para ser consumida por la aplicación web (`app.py`).
* **Funcionamiento:**
    1.  **Carga Eficiente:** Carga en memoria global los modelos YOLO (`.pt`) y RF (`.joblib`) una sola vez al iniciarse.
    2.  **Output Dual:** Al recibir una imagen, ejecuta el *pipeline* híbrido (YOLO $\rightarrow$ Conteo $\rightarrow$ RF) y devuelve **dos** salidas clave:
        * La **lista de centroides** (para la Homografía de la Fase 5).
        * La **etiqueta de contexto** ('Classic' o 'BE').
* **Código Clave (Output Dual):**
    ```python
    contexto_predicho = RF_CLASSIFIER.predict(features_vector)[0]
    return centroides_bolas, str(contexto_predicho)
    ```