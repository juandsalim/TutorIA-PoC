import numpy as np
from sklearn.linear_model import LogisticRegression
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import onnx

# 1. SIMULAMOS UN ALUMNO (Generación de Datos)
# Generamos 1000 intentos de multiplicaciones al azar entre 1 y 9
n_samples = 1000
num_a = np.random.randint(1, 10, n_samples)
num_b = np.random.randint(1, 10, n_samples)
tiempos = np.random.uniform(0.5, 10.0, n_samples) # Tarda entre 0.5 y 10 segs

# Logica del "Profesor": 
# Definimos arbitrariamente cuándo el alumno "Sabe" (1) o "Falla" (0)
# Supongamos que este alumno falla si la multiplicacion es grande Y tarda mucho
dificultad = num_a * num_b
etiquetas = []

for i in range(n_samples):
    # Si la cuenta es difícil (>25) Y tarda más de 3 segundos, asumimos que falló (0)
    # Si la cuenta es fácil O responde rápido, asumimos que sabe (1)
    if dificultad[i] > 25 and tiempos[i] > 3.0:
        etiquetas.append(0) # No sabe
    else:
        etiquetas.append(1) # Sabe

# Preparamos la matriz de entrada (Features): [NumA, NumB, Tiempo]
X = np.column_stack((num_a, num_b, tiempos))
y = np.array(etiquetas)

# 2. ENTRENAMIENTO (Regresión Logística)
# Aquí la matemática busca los pesos óptimos para la función Sigmoide
clf = LogisticRegression(solver='lbfgs')
clf.fit(X, y)

print(f"Entrenamiento completado. Score: {clf.score(X, y):.2f}")

# 3. EXPORTAR A ONNX (Para usar en tu Backend)
initial_type = [('float_input', FloatTensorType([None, 3]))]
onnx_model = convert_sklearn(clf, initial_types=initial_type, options={'zipmap': False})
with open("tutor_model.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

print("✅ Modelo 'tutor_model.onnx' exportado.")