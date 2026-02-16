# Tutor Cognitivo de Matemáticas: Integración ONNX & .NET

![.NET](https://img.shields.io/badge/.NET-8.0-512BD4?logo=dotnet)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-1.20-005CED?logo=onnx)
![Model](https://img.shields.io/badge/Model-MLP%20Neural%20Network-orange)
![Accuracy](https://img.shields.io/badge/Accuracy-96%25-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**Estado del Proyecto: v2.0 (Producción) - Implementación con Redes Neuronales**

## Resumen

Este proyecto implementa un **sistema híbrido de inferencia matemática** que desacopla el entrenamiento del modelo (Python/scikit-learn) de su ejecución en producción (C#/.NET). El objetivo es demostrar **interoperabilidad real** mediante el estándar ONNX (Open Neural Network Exchange), permitiendo que un modelo de Deep Learning entrenado en Python sea consumido directamente por una aplicación .NET sin necesidad de re-implementación o conversión manual.

El caso de uso es un **tutor cognitivo** que evalúa el nivel de conocimiento de un estudiante en operaciones matemáticas básicas, basándose en la relación entre la **dificultad del problema** y el **tiempo de respuesta** (latencia cognitiva). En esta Fase 2, el modelo utiliza un **Perceptrón Multicapa (MLP)** capaz de aprender **relaciones no lineales** entre variables, permitiendo umbrales de tiempo adaptativos según la complejidad del ejercicio.

> [!NOTE]
> **Versión Original Preservada**: La implementación inicial con Regresión Logística (v1.0) ha sido preservada y está disponible como release histórico. Puedes acceder a ella en: https://github.com/juandsalim/TutorIA-PoC/releases/tag/v1.0

## Arquitectura del Sistema

```
┌─────────────────────────────────────────────────────────────┐
│  FASE 1: ENTRENAMIENTO (Python 3.12)                        │
│  ┌─────────────────────────────────────────────────────┐    │
│  │  entrenar_tutor.py                                  │    │
│  │  • Genera dataset sintético (1000 ejemplos)         │    │
│  │  • Features: [NumA, NumB, Tiempo_Respuesta]         │    │
│  │  • Target: Conocimiento (0: No sabe, 1: Sabe)       │    │
│  │  • Algoritmo: MLP (Perceptrón Multicapa)            │    │
│  │  • Arquitectura: [3] → [10] → [8] → [2]             │    │
│  │  • Activación: ReLU, Optimizador: Adam              │    │
│  └─────────────────────────────────────────────────────┘    │
│                          │                                   │
│                          ▼                                   │
│  ┌─────────────────────────────────────────────────────┐    │
│  │  skl2onnx (sklearn-onnx)                            │    │
│  │  • Convierte MLPClassifier → ONNX Graph             │    │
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
5. **Capacidad No Lineal:** El MLP puede aprender fronteras de decisión complejas imposibles para modelos lineales.

## Modelo Matemático

### Perceptrón Multicapa (MLP)

El modelo utiliza un **Perceptrón Multicapa** (`MLPClassifier` de scikit-learn), una red neuronal feedforward que aprende **mapeos no lineales** mediante capas de transformación sucesivas.

#### Arquitectura

La red implementa la siguiente topología:

$$
\text{Input}(3) \rightarrow \text{Hidden}_1(10) \rightarrow \text{Hidden}_2(8) \rightarrow \text{Output}(2)
$$

Donde:
- **Capa de Entrada:** 3 neuronas correspondientes a $[\text{NumA}, \text{NumB}, \text{Tiempo}]$.
- **Capa Oculta 1:** 10 neuronas que detectan patrones básicos (combinaciones lineales de las entradas).
- **Capa Oculta 2:** 8 neuronas que combinan patrones de nivel superior.
- **Capa de Salida:** 2 neuronas (logits para las clases "No Sabe" y "Sabe").

#### Función de Activación

Cada neurona oculta aplica la **función ReLU** (Rectified Linear Unit):

$$
\text{ReLU}(x) = \max(0, x)
$$

Esta función introduce **no linealidad**, permitiendo que la red aprenda relaciones complejas como:

$$
\text{"Si el problema es difícil, permito más tiempo"}
$$

Sin ReLU, el MLP colapsaría a una regresión lineal.

#### Propagación Forward

Para una muestra $\mathbf{x} = [x_1, x_2, x_3]^T$:

$$
\mathbf{h}_1 = \text{ReLU}(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1)
$$

$$
\mathbf{h}_2 = \text{ReLU}(\mathbf{W}_2 \mathbf{h}_1 + \mathbf{b}_2)
$$

$$
\mathbf{z} = \mathbf{W}_3 \mathbf{h}_2 + \mathbf{b}_3
$$

Donde $\mathbf{W}_i$ son matrices de pesos y $\mathbf{b}_i$ son vectores de sesgo aprendidos durante el entrenamiento mediante **backpropagation** con el optimizador **Adam**.

#### Salida Final

La capa de salida aplica **Softmax** para convertir los logits en probabilidades:

$$
P(\text{Sabe} = 1 \mid \mathbf{x}) = \frac{e^{z_1}}{e^{z_0} + e^{z_1}}
$$

### Criterio de Clasificación

El modelo aprende una **regla adaptativa no lineal** a partir del dataset sintético:

**Heurística de Etiquetado:**

```python
dificultad = NumA × NumB

if dificultad > 40:
    tiempo_limite = 6.0  # Problemas difíciles permiten más tiempo
else:
    tiempo_limite = 2.5  # Problemas fáciles exigen rapidez

if tiempo > tiempo_limite:
    etiqueta = 0  # No sabe (excede el umbral dinámico)
else:
    etiqueta = 1  # Sabe (dentro del umbral esperado)
```

**Ventaja sobre Regresión Logística:**

En la Fase 1, el modelo lineal aprendía una frontera de decisión plana. Esto causaba **falsos negativos** en estudiantes que dominaban problemas complejos pero tardaban más de 3 segundos.

El MLP aprende una **variedad (manifold) curva** en el espacio de características, permitiendo que:

$$
\text{Tiempo permitido} = f(\text{dificultad})
$$

Donde $f$ es una función no lineal aprendida automáticamente.

**Precisión alcanzada:** **96%** sobre el dataset de entrenamiento (1000 muestras).

### Interpretación del Output

Tras ejecutar la inferencia, el modelo devuelve:

1. **Predicción Dura:** Clase binaria (0 o 1).
2. **Probabilidades:** Vector $[P(\text{No Sabe}), P(\text{Sabe})]$.

**Ejemplo:**

```
Entrada: [7, 8, 4.5]  → Dificultad=56, Tiempo=4.5s
Salida:  Predicción=1, Probabilidades=[0.12, 0.88]
Interpretación: "El estudiante SABE (88% de confianza). 
                 Aunque tardó 4.5s, el problema era difícil (7×8=56)."
```

El modelo en ONNX devuelve dos salidas:

1. **`label`**: Clase predicha (0 o 1).
2. **`probabilities`**: Vector $[P(\text{No sabe}), P(\text{Sabe})]$.

En [Program.cs](TutorApp/Program.cs), extraemos estas probabilidades mediante:

```csharp
var probsNode = session.OutputMetadata.Keys
    .FirstOrDefault(k => k.Contains("prob", StringComparison.OrdinalIgnoreCase));
```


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
🧠 Entrenando Red Neuronal (MLP)...
📊 Precisión del modelo: 0.96
✅ Modelo Fase 2 exportado a 'tutor_model.onnx'
```

Esto genera el archivo [`tutor_model.onnx`](tutor_model.onnx) en el directorio raíz.

### Paso 3: Compilar la Aplicación .NET

```bash
cd TutorApp
dotnet restore
dotnet build
```

### Paso 4: Copiar el Modelo al Proyecto .NET

```bash
cp ../tutor_model.onnx .
```

### Paso 5: Ejecutar la Aplicación

```bash
dotnet run
```

**Interacción de ejemplo:**

```
=================================
   TUTOR IA DE MATEMÁTICAS v2.0  
   (Escribe 'salir' para terminar)
=================================

---------------------------------
¿Cuánto es 7 x 8?
Respuesta > 56
⏱️  Tiempo: 3.2 segundos

✅ ¡CORRECTO! 7 × 8 = 56

🤖 Veredicto de la IA:
   Predicción: SABE
   Confianza: 91.7%
   [No Sabe: 8.3% | Sabe: 91.7%]

💡 Interpretación:
   Aunque tardaste 3.2s, la IA detecta que el problema era difícil (56).
   Tu rendimiento es consistente con dominio del tema.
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

En [`entrenar_tutor.py`](entrenar_tutor.py), la conversión se realiza mediante:

```python
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

initial_type = [('float_input', FloatTensorType([None, 3]))]
onnx_model = convert_sklearn(clf, initial_types=initial_type, options={'zipmap': False})
```

**Parámetros clave:**

- `FloatTensorType([None, 3])`: Tensor de entrada con forma dinámica (batch) y 3 features.
- `options={'zipmap': False}`: Desactiva el formato ZipMap (incompatible con algunos runtimes).

**Nota sobre MLP:** `skl2onnx` descompone el `MLPClassifier` en operaciones primitivas ONNX (MatMul, Add, Relu, Softmax), garantizando compatibilidad con cualquier runtime ONNX.

### Inferencia en .NET (ONNX Runtime)

En [`Program.cs`](TutorApp/Program.cs):

```csharp
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

var session = new InferenceSession("tutor_model.onnx");

var inputData = new float[] { numA, numB, segundos };
var inputTensor = new DenseTensor<float>(inputData, new[] { 1, 3 });

var inputs = new List<NamedOnnxValue> {
    NamedOnnxValue.CreateFromTensor("float_input", inputTensor)
};

using var results = session.Run(inputs);

// Extracción de resultados
var prediccion = results.First(r => r.Name == "label").AsTensor<long>().First();
var probabilidades = results.First(r => r.Name == "probabilities").AsTensor<float>();
```

**Ventajas de ONNX Runtime:**

- **Zero-copy inference:** Los tensores se mapean directamente en memoria.
- **Hardware acceleration:** Soporte nativo para GPU (CUDA), NPU (DirectML) y aceleradores especializados.
- **Cross-platform:** Mismo código ejecutable en Linux, Windows, macOS, iOS, Android.

## Roadmap

### ✅ Fase 1: Regresión Logística (Completado)

- [x] Entrenamiento en scikit-learn
- [x] Exportación a ONNX
- [x] Inferencia en .NET 8.0
- [x] Validación de probabilidades

### 🚀 Fase 2: Redes Neuronales (Actual - Producción)

- [x] Migrar a `MLPClassifier` (Multi-Layer Perceptron)
- [x] Implementar lógica no lineal (umbrales adaptativos)
- [x] Validar precisión (96% accuracy)
- [x] Documentar arquitectura matemática
- [x] Mergeado a rama `main` como versión oficial v2.0

### 🔮 Fase 3: Migración a Julia

- [ ] Re-implementar entrenamiento en [Flux.jl](https://fluxml.ai/)
- [ ] Exportar a ONNX via [ONNXRunTime.jl](https://github.com/FluxML/ONNXRunTime.jl)
- [ ] Benchmark de rendimiento: Python vs Julia vs C#

### 🔮 Fase 4: Deployment

- [ ] Dockerizar aplicación (.NET + ONNX Runtime)
- [ ] API REST con ASP.NET Core
- [ ] Monitoreo de latencia y drift del modelo

## Casos de Uso Reales

Este patrón arquitectónico es ampliamente utilizado en producción:

1. **Sistemas de Recomendación:** Modelos entrenados en TensorFlow/PyTorch → ONNX → Inferencia en servidores C++.
2. **Edge AI:** Modelos ONNX ejecutándose en dispositivos IoT con ARM64.
3. **Gaming:** Motores de juego (Unity, Unreal) consumiendo modelos de visión por computadora vía ONNX.
4. **Medicina:** Diagnóstico asistido (CNNs entrenadas en Python → desplegadas en aplicaciones clínicas C#).

## Referencias

- [ONNX Official Documentation](https://onnx.ai/onnx/)
- [ONNX Runtime Performance Tuning](https://onnxruntime.ai/docs/performance/tune-performance.html)
- [scikit-learn MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)
- [skl2onnx Conversion Guide](https://onnx.ai/sklearn-onnx/)
- [Microsoft.ML.OnnxRuntime NuGet Package](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime)

## Licencia

MIT License. Ver [LICENSE](LICENSE) para detalles.

## Autor

Soy **Analista Programador Universitario** y actualmente estoy cursando la **Licenciatura en Matemática en la Universidad Abierta Interamericana (UAI)**. Este proyecto nace de la intersección entre dos mundos que me apasionan: el desarrollo de software y la matemática formal.

Creo firmemente que la programación es matemática aplicada, y que los mejores sistemas se construyen cuando entendemos profundamente las estructuras algebraicas, topológicas y analíticas que subyacen bajo nuestras abstracciones. TutorIA-PoC es mi laboratorio personal para explorar cómo conceptos como espacios de características, variedades diferenciables y optimización convexa se materializan en código ejecutable y útil.

*"La Matemática es el lenguaje universal; ONNX es su compilador."*

---

**Nota:** Este proyecto es una Prueba de Concepto (PoC) con fines educativos. Para aplicaciones en producción, considerar:

- Validación cruzada (K-Fold)
- Regularización (Dropout, L2) para prevenir overfitting
- Monitoreo de drift del modelo
- Versionado de modelos (MLflow, DVC)
- Pruebas de estrés y latencia
