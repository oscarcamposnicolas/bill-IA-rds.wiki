# Fase 1: Preparación y Verificación del Entorno GPU

El éxito de cualquier proyecto de Deep Learning depende fundamentalmente de la correcta configuración del hardware. Esta fase inicial se centró en validar que los *frameworks* de IA (TensorFlow y PyTorch) pudieran comunicarse correctamente con la GPU del sistema, utilizando la plataforma ROCm (Radeon Open Compute) de AMD.

---

## `verify_rocm_tensorflow.py`

### Propósito
Este módulo fue desarrollado como la prueba de diagnóstico inicial para confirmar que el entorno de Python y el *backend* de aceleración de hardware (GPU) están correctamente configurados para trabajar con el *framework* **TensorFlow**.

En sistemas basados en tarjetas gráficas AMD, este paso es vital para asegurar que la capa de abstracción de hardware **ROCm** está instalada y visible para la librería `tensorflow`.

### Funcionamiento
El script utiliza el método estándar de TensorFlow, `tf.config.list_physical_devices('GPU')`, para consultar la lista de dispositivos de aceleración disponibles. El resultado determina si el entrenamiento se realizará eficientemente en la GPU o si recurrirá al *fallback* de la CPU.

### Código Clave
```python
gpus = tf.config.list_physical_devices('GPU')