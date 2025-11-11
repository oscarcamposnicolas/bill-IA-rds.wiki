# Fase 8: Refactorización y Aplicación Final (Próximos Pasos)

Esta fase representa la hoja de ruta para la **ingeniería de producción** del proyecto `bill-IA-rds`. El objetivo es migrar de una colección de *scripts* de investigación y validación (Fases 1-7) a una **arquitectura de aplicación modular, robusta y unificada**, lista para la presentación en el concurso.

El trabajo se divide en dos grandes áreas:
1.  **Refactorización del Backend:** Consolidar la lógica de IA en módulos "expertos" reutilizables.
2.  **Desarrollo del Frontend:** Construir la aplicación web interactiva que consumirá dichos módulos.

---

## 1. Refactorización a Arquitectura Modular (`ia_modules/`)

Todo el código de inferencia desarrollado en las fases anteriores se consolidará en una única carpeta `ia_modules/`, donde cada archivo tendrá una responsabilidad especializada:

* **`ia_modules/table_detector.py`**
    * **Origen:** `detect_table/filter_table_borders.py`
    * **Función:** `detectar_esquinas_mesa(imagen_cv)`. Contendrá la **Heurística de "Área Mínima Válida"** y sus funciones auxiliares (Hough, Canny, score, etc.). Su único *output* serán las 4 esquinas del fieltro.

* **`ia_modules/pocket_detector.py`**
    * **Origen:** `detect_pockets/train_yolo_model.py` (los pesos) y `detect_pockets/test_model_folder.py` (la lógica).
    * **Función:** `detectar_troneras(imagen_cv)`. Cargará el modelo YOLO especializado en troneras (`pocket_detector.pt`) y devolverá una lista de los 6 centroides de las troneras.

* **`ia_modules/ball_detector.py`**
    * **Origen:** `detect_balls/motor_inferencia.py` y `RandomForestClassifier/`.
    * **Función:** `detectar_bolas_y_contexto(imagen_cv)`. Cargará el pipeline híbrido (YOLO `pool_hybrid.pt` + RF `context_classifier.joblib`).
    * **Output Dual:** Devolverá los centroides de las bolas Y la etiqueta del contexto (ej. "Classic").

* **`ia_modules/geometry_transformer.py`** (Módulo Nuevo)
    * **Origen:** Lógica de `pygame_table_borders.py` y `perspective_transform.py`.
    * **Función:** Será el "experto matemático" que unirá todo:
        1.  `determinar_orientacion_semantica(esquinas, troneras)`: Implementará la lógica de la Fase 6 para determinar la orientación H/V real.
        2.  `calcular_matriz_homografia(esquinas, orientacion)`: Calculará la matriz $H$ correcta.
        3.  `transformar_coordenadas(lista_puntos, H_matrix)`: Aplicará la transformación.

* **`ia_modules/rag_expert.py`**
    * **Origen:** `llm_rag/preguntar_experto_memoria.py`.
    * **Función:** `inicializar_agente_RAG()` y `consultar_agente(pregunta, historial)`.

---

## 2. El Pipeline de Inferencia Unificado

La aplicación final ejecutará el siguiente flujo de lógica, orquestado por los módulos anteriores:



1.  **Entrada:** El usuario sube una `imagen_original`.
2.  **Paso 1 (Visión):** Se llama a `table_detector.detectar_esquinas_mesa(imagen_original)` $\rightarrow$ Devuelve `esquinas`.
3.  **Paso 2 (Semántica):** Se llama a `pocket_detector.detectar_troneras(imagen_original)` $\rightarrow$ Devuelve `troneras`.
4.  **Paso 3 (Orientación):** Se llama a `geometry_transformer.determinar_orientacion_semantica(esquinas, troneras)` $\rightarrow$ Devuelve `"vertical"` o `"horizontal"`.
5.  **Paso 4 (Mapeo):** Se llama a `geometry_transformer.calcular_matriz_homografia(esquinas, orientacion)` $\rightarrow$ Devuelve la `Matriz H`.
6.  **Paso 5 (Detección):** Se llama a `ball_detector.detectar_bolas_y_contexto(imagen_original)` $\rightarrow$ Devuelve `centroides_bolas_px` y `contexto`.
7.  **Paso 6 (Transformación):** Se llama a `geometry_transformer.transformar_coordenadas(centroides_bolas_px, H_matrix)` $\rightarrow$ Devuelve `coordenadas_finales_mesa`.
8.  **Salida:** La aplicación muestra la `mesa_rectificada`, las `coordenadas_finales_mesa` y la etiqueta de `contexto`.

---

## 3. La Aplicación de Presentación (Streamlit)

Se desarrollará una aplicación web (`presentation_app.py`) usando **Streamlit**. Se elige Streamlit por su capacidad para construir aplicaciones de datos e IA interactivas escribiendo únicamente Python.

La aplicación tendrá dos modos para el jurado del concurso:

### Modo 1: Demo Unificada (Resultado Final)
Una pestaña principal donde el usuario sube una imagen y ve el resultado final del *pipeline* unificado (la mesa aplanada con las bolas en sus coordenadas finales y el contexto detectado).

### Modo 2: Explorador de Fases (Cronología de I+D)
Para cumplir con el requisito de mostrar la evolución del proyecto, la aplicación tendrá un menú lateral que permitirá ejecutar las Fases de forma aislada (tal como se documenta en este Wiki):
* **Fase 2:** Subir una imagen $\rightarrow$ Ejecutar solo `ball_detector.py` $\rightarrow$ Mostrar detección de bolas.
* **Fase 4:** Subir una imagen $\rightarrow$ Ejecutar `ball_detector.py` $\rightarrow$ Mostrar solo el `contexto` predicho por el RF.
* **Fase 5:** Subir una imagen $\rightarrow$ Ejecutar `table_detector.py` $\rightarrow$ Mostrar la imagen con las 4 esquinas magenta detectadas por la heurística.
* **Fase 6:** Subir una imagen $\rightarrow$ Ejecutar `pocket_detector.py` $\rightarrow$ Mostrar las 6 troneras detectadas.
* **Fase 7:** Un *chatbot* para interactuar con el `rag_expert.py`.