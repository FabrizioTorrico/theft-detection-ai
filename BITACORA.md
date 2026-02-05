# BITÁCORA DE DESARROLLO: AI Anti-Robo Recurrente

**Fecha de Inicio:** Enero 2026
**Objetivo:** Crear un sistema de detección de robos en tiempo real utilizando una arquitectura híbrida: YOLO (Extracción de características espaciales) + RNN (Análisis temporal de secuencias).

---

## 📅 FASE 1: El Enfoque de "Visión Total" (Initial Approach)

### 🎯 La Hipótesis

La idea original consistía en utilizar un modelo **YOLOv11/v26 Small con Pose** ajustado (fine-tuned) para detectar simultáneamente:

1.  **Personas** (con su esqueleto/pose para analizar el lenguaje corporal).
2.  **Productos** (cada item individual en los estantes).
3.  **Estantes** (como contenedores).

El plan era extraer los mapas de características (feature maps) de las capas internas de YOLO + las coordenadas de las cajas y alimentar una red recurrente (LSTM/GRU) para clasificar la acción.

### 🛠️ Implementación Técnica

- **Arquitectura:** YOLOv11s-pose (Small).
- **Datasets:** Fusión de datasets de Retail (SKU-110K, retail-v1) con datasets de Personas/CCTV.
- **Entorno:** Entrenamiento distribuido entre Local (Arch Linux/Pixi) y Cloud (Google Colab T4).
- **Aumentos:** Se configuraron aumentos agresivos de perspectiva (`perspective=0.005`, `shear=2.5`) para simular la vista picada de cámaras de seguridad (CCTV).

### 🚧 Challenges & Bloqueos

#### 1. El Infierno de las Dependencias (Local)

- **Problema:** Conflicto de recursión en OpenCV al usar Pixi en Arch Linux.
- **Causa:** Conflicto entre `opencv-python` (pip) y librerías del sistema linkeadas por Conda.
- **Solución:** Uso de `opencv-python-headless` y limpieza de variables de entorno gráficas durante el entrenamiento.

#### 2. Saturación de Memoria VRAM (El problema de la Densidad)

- **Problema:** `CUDA Out Of Memory` incluso con una Tesla T4 (16GB) y un modelo Small.
- **Diagnóstico:** No era el tamaño de las imágenes, sino la **cantidad de instancias**. Al entrenar con fotos de estanterías, YOLO intentaba procesar 3,000+ cajas (productos) por batch. La matriz de asignación de etiquetas (`TaskAlignedAssigner`) desbordaba la memoria.
- **Solución:** Reducción drástica del Batch Size (32 -> 12) y reducción de workers.

#### 3. Desbalance de Clases Crítico

- **Problema:** El dataset combinado tenía ~20,000 instancias de "Items" (productos) pero solo ~200 instancias de "Personas".
- **Consecuencia:** El modelo aprendió excelentemente a detectar latas y paquetes, pero fallaba en entender la anatomía humana.
- **Solución:** Se continuó con el entrenamiento pero se implementó un balanceo de clases en el dataset.

---

## 📊 Veredicto Parcial: Análisis de Resultados Fase 1

Tras realizar un entrenamiento inicial y un intento de refinamiento balanceado, obtuvimos los siguientes métricas:

| Métrica                   | Resultado | Interpretación                                                           |
| :------------------------ | :-------- | :----------------------------------------------------------------------- |
| **Box mAP50 (Productos)** | **~0.81** | **Excelente.** El modelo distingue productos perfectamente.              |
| **Pose mAP50 (Personas)** | **0.70**  | **Correcto.** El modelo distingue personas con cierta precisión.         |
| **Rendimiento (FPS)**     | **Bajo**  | El post-procesamiento (NMS) de 500+ cajas por frame mata el tiempo real. |

### 🛑 Conclusión del Primer Enfoque

El enfoque de **"Detectar todo el inventario"** es inviable para una IA de seguridad en tiempo real.

1.  **Ineficiente:** Gastamos el 90% del cómputo detectando productos que están quietos en el estante, lo cual es irrelevante para detectar un robo.
2.  **Ruido Visual:** La densidad de cajas dificulta que la RNN entienda qué está pasando.
3.  **Perspectiva:** Faltan datos específicos de personas vistas desde arriba (CCTV) para que el esqueleto sea fiable.

---

## 🔄 FASE 2: Pivote a "Detección Centrada en Interacción"

A partir de Febrero 2026, cambiamos la estrategia para optimizar velocidad y precisión en la acción del robo.

### 💡 Nueva Estrategia

Dejamos de intentar ser un "Gestor de Inventario" para ser un "Detector de Interacciones".

1.  **Redefinición de Clases:**
    - Eliminamos la detección de productos estáticos.
    - Nuevas Clases Objetivo: `Persona`, `Zona_Estante` (Bloque), `Item_en_Mano` (Solo objetos siendo manipulados).
2.  **Dataset:**
    - Incorporación del dataset **100DOH (100 Days of Hands)** para enseñar al modelo a distinguir "Mano vacía" vs "Mano con objeto".
3.  **Feature Engineering para RNN:**
    - En lugar de pasar toda la imagen, pasaremos **Recortes Visuales (Crops)** de 50x50px alrededor de las muñecas detectadas.
    - La RNN analizará el cambio de estado: _Mano entra vacía a Zona_Estante -> Mano sale con Item -> Mano va a Bolsillo/Mochila_.

**Próximos Pasos:** Limpieza de etiquetas de productos masivos y re-entrenamiento enfocado en manos y zonas.
