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
```

## verify_rocm_pytorch.py

### Propósito
Este script de diagnóstico verifica si la librería PyTorch puede acceder a la aceleración por GPU a través de la plataforma ROCm (HIP) de AMD. Esta verificación es indispensable, ya que el motor de inferencia YOLOv8/v11 (utilizado en las Fases 2 y 6) se ejecuta sobre PyTorch.

### Funcionamiento
PyTorch unifica la detección de backends de GPU (CUDA para NVIDIA, HIP para AMD) bajo la interfaz torch.cuda. El script realiza dos verificaciones clave:

torch.cuda.is_available(): Confirma si hay un dispositivo compatible (CUDA o HIP) visible para PyTorch.

torch.version.hip: Comprueba si el binario de PyTorch fue compilado específicamente con soporte para HIP/ROCm, validando la configuración en sistemas AMD.

### Código Clave
```python
rocm_available = torch.cuda.is_available() and (torch.version.hip is not None)
```