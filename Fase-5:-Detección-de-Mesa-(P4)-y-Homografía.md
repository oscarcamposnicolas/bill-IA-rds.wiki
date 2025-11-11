# Fase 5: Detección de Mesa (P4) y Homografía

Esta fase es el núcleo de la **Visión Geométrica** del proyecto. Su objetivo es tomar una imagen 2D distorsionada por la perspectiva y **geolocalizar** la superficie de juego.

El *pipeline* final de esta fase genera la **Matriz de Homografía ($H$)**, una transformación matemática que permite mapear cualquier coordenada de píxel de la imagen a un plano cenital (visto desde arriba) perfecto de la mesa.

---

## Evolución del Pipeline (Del Fracaso a la Robustez)

El desarrollo de esta fase siguió un proceso de refinamiento iterativo, crucial para superar los desafíos del "ruido" visual del mundo real.

### `select_table_corners.py` (Paso 1: Prueba de Concepto Manual)

* **Propósito:** Fue la **primera prueba de concepto** para validar la matemática de la Homografía.
* **Funcionamiento:** Utiliza `cv2.setMouseCallback` para permitir al usuario seleccionar manualmente las 4 esquinas de la mesa. Estos puntos de origen (`source_points`) se usaron para confirmar que `cv2.getPerspectiveTransform` funcionaba correctamente antes de intentar automatizar la detección.

### `find_table_borders.py` (Paso 2: El "Sensor" de CV Clásica)

* **Propósito:** Actúa como el "sensor" primario, aplicando técnicas de CV Clásica para transformar la imagen en un conjunto de **líneas candidatas**.
* **Funcionamiento:**
    1.  **Suavizado Gaussiano:** Reduce el ruido.
    2.  **Detección de Bordes (Canny):** Genera un mapa de bordes binario.
    3.  **Transformada de Hough (`cv2.HoughLinesP`):** Convierte los bordes en segmentos de línea. Se usan umbrales de **alta sensibilidad** (ej. `threshold=30`) para asegurar que los bordes del fieltro (a menudo débiles) se detecten, aceptando conscientemente la detección de ruido (madera, sombras, etc.).
* **Código Clave:**
    ```python
    edges = cv2.Canny(blurred_image, 40, 125)
    lines_raw = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=30, ...)
    ```

### `filter_table_borders.py` (Paso 3: El "Cerebro" de la IA - La Heurística Ganadora)

* **Propósito:** Este es el **cerebro** de la Fase 5. Su función es filtrar las cientos de líneas candidatas de Hough para encontrar las 4 que definen inequívocamente la superficie de juego (el fieltro).
* **Metodología (La Heurística de "Área Mínima Válida"):**
    1.  **Generación de Cuadriláteros:** Se utiliza `itertools.combinations` para generar *todos* los cuadriláteros posibles a partir de las líneas H/V.
    2.  **Puntuación Geométrica:** La función `score_quadrilateral` puntúa cada candidato basándose en el **área** y la **cercanía a la proporción 2:1** de la mesa.
    3.  **Filtro de Ruido (High-Pass):** Se descartan todos los candidatos cuya área sea inferior al 10% del área de la imagen (`MIN_AREA_THRESHOLD`), eliminando el ruido periférico.
    4.  **Selección del Mínimo (La Clave):** De los candidatos restantes (madera, fieltro, sombras), se selecciona el **cuadrilátero con la menor área** (`reverse=False`). Esta inversión lógica garantiza que se seleccione el borde del **fieltro** (el área de juego), ya que es el objeto válido más pequeño en la escena, descartando el borde exterior de la madera, que es más grande.
* **Código Clave (Decisión de la IA):**
    ```python
    valid_candidates = [c for c in all_candidates if c["score"] > MIN_AREA_THRESHOLD]
    # Ordenamos por puntuación (área) ASCENDENTE
    valid_candidates.sort(key=lambda x: x["score"], reverse=False) 
    # Seleccionamos el primer elemento (el más pequeño)
    best_interior_candidate = valid_candidates[0]
    ```

### `perspective_transform.py` (Paso 4: Cálculo de la Matriz $H$)

* **Propósito:** Módulo matemático que calcula la Matriz de Homografía ($H$) de $3 \times 3$.
* **Funcionamiento:** Toma los 4 puntos de origen (`source_points` - ya sean manuales o de la heurística) y los 4 puntos de destino (`destination_points` - el plano ideal, ej. 1000x500) y calcula la matriz de transformación.
* **Código Clave:**
    ```python
    H_matrix = cv2.getPerspectiveTransform(source_points, destination_points)
    ```

### `balls_coord_transform.py` (Paso 5: Mapeo de Coordenadas)

* **Propósito:** Aplica la Matriz $H$ para **traducir** la posición de las bolas (detectadas por YOLO en coordenadas de píxeles) al sistema de coordenadas plano y absoluto de la mesa.
* **Funcionamiento:** Utiliza `cv2.perspectiveTransform()`, que multiplica cada centroide de bola por la matriz $H$, resultando en su coordenada proyectada (`x_mesa`, `y_mesa`). Este es el *output* final para la IA de juego.
* **Código Clave:**
    ```python
    points_to_transform = np.array(image_ball_centers).reshape(-1, 1, 2)
    table_ball_centers = cv2.perspectiveTransform(points_to_transform, H_matrix)
    ```

### `test_model_capture_coords.py` (Paso 7: Test de Integración P1 + P5)

* **Propósito:** Prueba de **viabilidad del sistema de visión completo**.
* **Funcionamiento:** Simula el *pipeline* de la aplicación final uniendo la salida del modelo de detección de bolas (P1) con la transformación de coordenadas (P5) para producir el **dato final y accionable** (`(x_mesa, y_mesa)`).

### `pygame_table_borders.py` (Paso 6: Integración Visual Final)

* **Propósito:** Es el componente de **integración final y presentación visual** de la Fase 5.
* **Funcionamiento:** Une la detección de esquinas (IA), el cálculo de la Homografía (matemáticas) y la **corrección de orientación** (lógica de negocio) para producir y mostrar la vista rectificada y cenital de la mesa. El resultado se renderiza con `pygame` para una presentación interactiva.
* **Desafío Resuelto:** Este script introduce la lógica para detectar la orientación (vertical/horizontal) de la mesa y aplica una rotación (`cv2.rotate`) después de la homografía, garantizando que la salida sea *siempre* una vista horizontal estándar (ej. 1000x500).