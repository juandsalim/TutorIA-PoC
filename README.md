# Tutor Cognitivo de Matemáticas: Integración ONNX & .NET

![.NET](https://img.shields.io/badge/.NET-8.0-512BD4?logo=dotnet)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-1.20-005CED?logo=onnx)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Resumen

Este proyecto implementa un **sistema híbrido de inferencia matemática** que desacopla el entrenamiento del modelo (Python/scikit-learn) de su ejecución en producción (C#/.NET). El objetivo es demostrar **interoperabilidad real** mediante el estándar ONNX (Open Neural Network Exchange), permitiendo que un modelo de Machine Learning entrenado en Python sea consumido directamente por una aplicación .NET sin necesidad de re-implementación o conversión manual.

El caso de uso es un **tutor cognitivo** que evalúa el nivel de conocimiento de un estudiante en operaciones matemáticas básicas, basándose en la relación entre la **dificultad del problema** y el **tiempo de respuesta** (latencia cognitiva).

## Arquitectura del Sistema

```
┌─────────────────────────────────────────────────────────────┐
│  FASE 1: ENTRENAMIENTO (Python 3.12)                        │
│  ┌─────────────────────────────────────────────────────┐    │
│  │  entrenar_tutor.py                                  │    │
│  │  • Genera dataset sintético (100 ejemplos)          │    │
│  │  • Features: [NumA, NumB, Tiempo_Respuesta]         │    │
│  │  • Target: Conocimiento (0: No sabe, 1: Sabe)       │    │
│  │  • Algoritmo: Regresión Logística (solver='lbfgs')  │    │
│  └─────────────────────────────────────────────────────┘    │
│                          │                                   │
│                          ▼                                   │
│  ┌─────────────────────────────────────────────────────┐    │
│  │  skl2onnx (sklearn-onnx)                            │    │
│  │  • Convierte LogisticRegression → ONNX Graph        │    │
│  │  • Opset 21 (última versión estable)                │    │
│  │  • Salida: tutor_model.onnx (portable)              │    │
│  └─────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│  FASE 2: INFERENCIA (C# .NET 8.0)                           │
│  ┌─────────────────────────────────────────────────────┐    │
│  │  Program.cs                                         │    │
│  │  • Carga tutor_model.onnx via InferenceSession     │    │
│  │  • Crea Tensors de entrada (float[1,3])            │    │
│  │  • Ejecuta predicción en tiempo real                │    │
│  │  • Extrae probabilidades (Softmax) y clase final    │    │
│  └─────────────────────────────────────────────────────┘    │
│                                                              │
│  Dependencias:                                               │
│  • Microsoft.ML.OnnxRuntime 1.23.2                           │
│  • System.Numerics.Tensors 9.0.0                             │
└─────────────────────────────────────────────────────────────┘
```

### Ventajas de esta Arquitectura

1. **Desacoplamiento Total:** El científico de datos trabaja en Python sin conocer C#. El ingeniero de software consume el modelo sin conocer scikit-learn.
2. **Portabilidad:** El modelo ONNX puede ejecutarse en Java, JavaScript, C++, Rust, etc.
3. **Optimización:** ONNX Runtime está altamente optimizado (AVX2, CUDA, DirectML).
4. **Versionado:** El modelo es un artefacto binario inmutable, ideal para CI/CD.

## Modelo Matemático

### Regresión Logística

El modelo utiliza **Regresión Logística**, un clasificador binario que modela la probabilidad de pertenencia a una clase mediante la función **Sigmoide**:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

Donde:

$$
z = \beta_0 + \beta_1 \cdot \text{NumA} + \beta_2 \cdot \text{NumB} + \beta_3 \cdot \text{Tiempo}
$$

- **$\beta_0$**: Término de sesgo (bias).
- **$\beta_1, \beta_2, \beta_3$**: Pesos aprendidos durante el entrenamiento.
- **Tiempo**: Latencia de respuesta en segundos.

### Criterio de Clasificación

El modelo aprende que:

$$
P(\text{Sabe} = 1 \mid X) = \sigma(z)
$$

**Heurística de Etiquetado (Dataset Sintético):**

```python
if dificultad > 25 and tiempo > 3.0:
    etiqueta = 0  # No sabe (alta dificultad + respuesta lenta)
else:
    etiqueta = 1  # Sabe (problema simple O respuesta rápida)
```

Donde $\text{dificultad} = \text{NumA} x \text{NumB}$.

### Interpretación del Output

El modelo en ONNX devuelve dos salidas:

1. **`label`**: Clase predicha (0 o 1).
2. **`probabilities`**: Vector $[P(\text{No sabe}), P(\text{Sabe})]$.

En [Program.cs](TutorApp/Program.cs), extraemos estas probabilidades mediante:

```csharp
var probsNode = session.OutputMetadata.Keys
    .FirstOrDefault(k => k.Contains("prob", StringComparison.OrdinalIgnoreCase));
```

## Instalación

### Prerrequisitos

- **Python 3.12+** (con `venv`)
- **.NET SDK 8.0+**
- Sistema operativo: Linux, macOS o Windows

### Paso 1: Configuración del Entorno Python

```bash
# Crear entorno virtual
python3 -m venv ml_env

# Activar entorno
source ml_env/bin/activate  # Linux/macOS
# ml_env\Scripts\activate   # Windows

# Instalar dependencias
pip install numpy scikit-learn skl2onnx onnx
```

### Paso 2: Generar el Modelo ONNX

```bash
python entrenar_tutor.py
```

**Salida esperada:**

```
Entrenamiento completado. Score: 1.00
✅ Modelo 'tutor_model.onnx' exportado.
```

Esto genera el archivo [`tutor_model.onnx`](tutor_model.onnx) en el directorio raíz.

### Paso 3: Copiar el Modelo a la Carpeta .NET

```bash
cp tutor_model.onnx TutorApp/
```

### Paso 4: Ejecutar la Aplicación C#

```bash
cd TutorApp
dotnet restore
dotnet run
```

**Salida esperada:**

```
--- INSPECCIONANDO MODELO ---
Entradas esperadas:
 - Nombre: float_input | Tipo: Float

Salidas disponibles:
 - Nombre: label | Tipo: Int64
 - Nombre: probabilities | Tipo: Sequence

--- PREDICCIÓN EN TIEMPO REAL ---
Caso 1: Suma fácil y rápida (2 x 3, 1.0s)
→ Predicción: SABE (Probabilidad: 100.00%)

Caso 2: Multiplicación difícil y lenta (7 × 8, 5.2s)
→ Predicción: NO SABE (Probabilidad: 100.00%)
```

## Estructura del Proyecto

```
TutorApp/
├── entrenar_tutor.py          # Script de entrenamiento (Python)
├── tutor_model.onnx            # Modelo exportado (ONNX)
├── TutorApp/
│   ├── Program.cs              # Aplicación de inferencia (C#)
│   ├── TutorApp.csproj         # Proyecto .NET
│   └── tutor_model.onnx        # Modelo (copiado aquí)
├── ml_env/                     # Entorno virtual Python
└── README.md                   # Este archivo
```

## Detalles Técnicos

### Conversión ONNX (skl2onnx)

En [entrenar_tutor.py](entrenar_tutor.py), la conversión se realiza mediante:

```python
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

initial_type = [('float_input', FloatTensorType([None, 3]))]
onnx_model = convert_sklearn(clf, initial_types=initial_type, options={'zipmap': False})
```

**Parámetros clave:**

- `FloatTensorType([None, 3])`: Tensor de entrada con forma dinámica (batch) y 3 features.
- `options={'zipmap': False}`: Desactiva el formato ZipMap (incompatible con algunos runtimes).

### Inferencia en .NET (ONNX Runtime)

En [Program.cs](TutorApp/Program.cs), la predicción se ejecuta así:

```csharp
using var session = new InferenceSession(modelPath);

// Crear tensor de entrada
var input = new DenseTensor<float>(new[] { 1, 3 });
input[0, 0] = numA;
input[0, 1] = numB;
input[0, 2] = tiempo;

var inputs = new List<NamedOnnxValue> {
    NamedOnnxValue.CreateFromTensor("float_input", input)
};

// Ejecutar inferencia
using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = session.Run(inputs);
```

**Nota:** El nombre del input (`"float_input"`) debe coincidir **exactamente** con el definido en Python.

## Roadmap

### ✅ Fase 1: Regresión Logística (Completado)

- [x] Entrenamiento en scikit-learn
- [x] Exportación a ONNX
- [x] Inferencia en .NET 8.0
- [x] Validación de probabilidades

### 🚧 Fase 2: Redes Neuronales (En Progreso)

- [ ] Migrar a `MLPClassifier` (Multi-Layer Perceptron)
- [ ] Agregar regularización (Dropout, L2)
- [ ] Comparación de métricas (Accuracy, F1-Score)

### 🔮 Fase 3: Migración a Julia

- [ ] Re-implementar entrenamiento en [Flux.jl](https://fluxml.ai/)
- [ ] Exportar a ONNX via [ONNXRunTime.jl](https://github.com/FluxML/ONNXRunTime.jl)
- [ ] Benchmark de rendimiento: Python vs Julia vs C#

## Casos de Uso Reales

Este patrón arquitectónico es aplicable a:

1. **Sistemas de Recomendación:** Entrenar en Spark/Python, inferir en microservicios Java/C#.
2. **Visión por Computadora:** Entrenar en PyTorch, desplegar en Edge devices con ONNX Runtime.
3. **NLP:** Fine-tuning de transformers en Python, inferencia en servidores .NET.
4. **Trading Algorítmico:** Modelos de predicción en Python, ejecución de órdenes en C++ de baja latencia.

## Referencias

- [ONNX Official Documentation](https://onnx.ai/onnx/)
- [Microsoft.ML.OnnxRuntime NuGet](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime/)
- [sklearn-onnx Supported Models](https://onnx.ai/sklearn-onnx/supported.html)

## Licencia

MIT License. Ver [LICENSE](LICENSE) para detalles.

## Autor

**Analista Programador & Estudiante de Licenciatura en Matemática**

Especializado en la intersección entre Ingeniería de Software y Matemática Formal, con enfoque en:

- Sistemas de tipos avanzados (Haskell, Rust)
- Optimización numérica y cálculo diferencial
- Arquitecturas de software escalables
- Interoperabilidad entre lenguajes (FFI, ONNX, gRPC)

*"La Matemática es el lenguaje universal; ONNX es su compilador."*

---

**Nota:** Este proyecto es una Prueba de Concepto (PoC) con fines educativos. Para aplicaciones en producción, considerar:

- Validación cruzada (K-Fold)
- Monitoreo de drift del modelo
- Versionado de modelos (MLflow, DVC)
- Pruebas de estrés y latencia
