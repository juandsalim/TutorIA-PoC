import numpy as np
from sklearn.neural_network import MLPClassifier
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import onnx

# 1. GENERACIÓN DE DATOS (Simulación Cognitiva)
n_samples = 1000
np.random.seed(42) # Semilla fija para reproducibilidad

num_a = np.random.randint(1, 10, n_samples)
num_b = np.random.randint(1, 10, n_samples)
tiempos = np.random.uniform(0.5, 10.0, n_samples)

# --- NUEVA LÓGICA DE "VERDAD" (No Lineal) ---
# En la Fase 1, la regla era rígida. 
# Ahora simulamos algo más humano: "El tiempo permitido depende de la dificultad".
# Una red neuronal es ideal para aprender este "depende".

dificultad = num_a * num_b
etiquetas = []

for i in range(n_samples):
    # Regla compleja:
    # - Si es difícil (>40): Te doy hasta 6 segundos.
    # - Si es fácil (<40): Solo te doy hasta 2.5 segundos.
    
    es_dificil = dificultad[i] > 40
    tiempo_limite = 6.0 if es_dificil else 2.5
    
    if tiempos[i] > tiempo_limite:
        etiquetas.append(0) # No sabe (Lento para su nivel de dificultad)
    else:
        etiquetas.append(1) # Sabe

X = np.column_stack((num_a, num_b, tiempos))
y = np.array(etiquetas)

# 2. ENTRENAMIENTO (RED NEURONAL)
print("🧠 Entrenando Red Neuronal (MLP)...")

# MLPClassifier: Multi-Layer Perceptron
# hidden_layer_sizes=(10, 8): 
#    - Capa Oculta 1: 10 neuronas (Detectan patrones básicos)
#    - Capa Oculta 2: 8 neuronas (Combinan patrones)
# activation='relu': Función no lineal estándar en Deep Learning
# max_iter=2000: Las redes necesitan más vueltas para aprender
clf = MLPClassifier(hidden_layer_sizes=(10, 8), activation='relu', solver='adam', max_iter=2000, random_state=42)

clf.fit(X, y)

accuracy = clf.score(X, y)
print(f"📊 Precisión del modelo: {accuracy:.2f}")

# 3. EXPORTAR A ONNX (Esto NO cambia, C# ni se entera)
initial_type = [('float_input', FloatTensorType([None, 3]))]

# zipmap=False es vital
onnx_model = convert_sklearn(clf, initial_types=initial_type, options={'zipmap': False})

output_path = "tutor_model.onnx"
with open(output_path, "wb") as f:
    f.write(onnx_model.SerializeToString())

print(f"✅ Modelo Fase 2 exportado a '{output_path}'")