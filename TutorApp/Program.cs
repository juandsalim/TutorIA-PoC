using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace TutorApp
{
    class Program
    {
        static void Main(string[] args)
        {
            string modelPath = "tutor_model.onnx";
            
            // 1. CHEQUEO DE SEGURIDAD
            if (!System.IO.File.Exists(modelPath)) 
            {
                Console.ForegroundColor = ConsoleColor.Red;
                Console.WriteLine("ERROR FATAL: No encuentro 'tutor_model.onnx'.");
                Console.WriteLine("Asegurate de generar el modelo en Python y copiarlo a esta carpeta.");
                Console.ResetColor();
                return;
            }

            // 2. CARGA DEL CEREBRO (IA)
            // Usamos 'using' para liberar memoria automáticamente al cerrar
            using var session = new InferenceSession(modelPath);

            Console.WriteLine("\n--- INSPECCIONANDO MODELO ---");
            Console.WriteLine("Entradas esperadas:");
            foreach (var input in session.InputMetadata)
            {
                Console.WriteLine($" - Nombre: {input.Key} | Tipo: {input.Value.ElementType}");
            }

            Console.WriteLine("Salidas disponibles:");
            foreach (var output in session.OutputMetadata)
            {
                Console.WriteLine($" - Nombre: {output.Key}");
            }
            Console.WriteLine("-----------------------------\n");

            Random random = new Random();

            Console.Clear();
            Console.WriteLine("=================================");
            Console.WriteLine("   TUTOR IA DE MATEMÁTICAS v2.0  ");
            Console.WriteLine("   (Escribe 'salir' para terminar)");
            Console.WriteLine("=================================");

            while (true)
            {
                // --- A. GENERAR DESAFÍO ---
                int numA = random.Next(1, 10);
                int numB = random.Next(1, 10);
                
                Console.WriteLine($"\n---------------------------------");
                Console.WriteLine($"¿Cuánto es {numA} x {numB}?");
                
                // --- B. MEDIR TIEMPO (Cronómetro) ---
                Stopwatch cronometro = Stopwatch.StartNew();
                
                Console.Write("Respuesta > ");
                string input = Console.ReadLine();
                
                cronometro.Stop();
                float segundos = (float)cronometro.Elapsed.TotalSeconds;

                // Salida del programa
                if (input?.ToLower() == "salir") break;

                // Validación de entrada numérica
                if (!int.TryParse(input, out int respuestaUsuario))
                {
                    Console.WriteLine("⚠️  ¡Eso no es un número válido!");
                    continue;
                }

                // --- C. VALIDACIÓN DETERMINÍSTICA (Lógica clásica) ---
                bool cuentaCorrecta = (respuestaUsuario == numA * numB);
                
                // --- D. CONSULTA A LA IA (Lógica Probabilística) ---
                
                // Preparamos los datos: [NumA, NumB, Tiempo]
                // Creamos un Tensor denso de dimensiones [1, 3] (1 fila, 3 columnas)
                var inputData = new float[] { (float)numA, (float)numB, segundos };
                var inputTensor = new DenseTensor<float>(inputData, new[] { 1, 3 });
                
                var inputs = new List<NamedOnnxValue>
                {
                    NamedOnnxValue.CreateFromTensor("float_input", inputTensor)
                };

                // ¡Pensar!
                using var results = session.Run(inputs);
                
                // --- E. LEER RESULTADOS (La parte corregida) ---
                
                // 1. La Predicción Dura (0 o 1)
                var prediccionIA = results.First(r => r.Name == "label")
                    .AsTensor<long>().First();

                // 2. La Probabilidad (Matriz de Flotantes)
                // Al desactivar zipmap en Python, esto llega como un array [Prob_Clase0, Prob_Clase1]
                var probsTensor = results.First(r => r.Name == "probabilities")
                    .AsTensor<float>();
                
                // Extraemos la probabilidad de la clase 1 ("Sabe")
                // Índice [0, 1] significa: Fila 0, Columna 1
                float probabilidadSabe = probsTensor[0, 1]; 

                // --- F. MOSTRAR VEREDICTO ---
                Console.Write($"⏱️  Tardaste: {segundos:F2}s | ");

                if (!cuentaCorrecta)
                {
                    Console.ForegroundColor = ConsoleColor.Red;
                    Console.WriteLine("❌ INCORRECTO.");
                    Console.ResetColor();
                    Console.WriteLine("   Consejo: Repasá las tablas.");
                }
                else
                {
                    Console.ForegroundColor = ConsoleColor.Green;
                    Console.Write("✅ CORRECTO. ");
                    
                    if (prediccionIA == 1)
                    {
                        // Si acertó Y la IA dice que sabe
                        Console.WriteLine("¡MAESTRO! 🎓");
                        Console.ResetColor();
                        Console.WriteLine($"   (La IA confía en vos al {probabilidadSabe:P1})");
                    }
                    else
                    {
                        // Si acertó PERO tardó mucho (IA dice 0)
                        Console.ForegroundColor = ConsoleColor.Yellow;
                        Console.WriteLine("PERO DUDOSO... 🤔");
                        Console.ResetColor();
                        Console.WriteLine($"   (Acertaste, pero te faltó fluidez. Confianza: {probabilidadSabe:P1})");
                    }
                }
            }
        }
    }
}