# Documentacion Tecnica y Arquitectura del Sistema: Inteligencia Artificial

Este documento describe la arquitectura, las decisiones de diseno, la estructura de la base de datos, el catalogo de los 20 conceptos tecnicos, las secciones historicas y taxonomicas, y los procedimientos de despliegue para la aplicacion web de Inteligencia Artificial.

---

## 1. Resumen General del Sistema

El proyecto es una aplicacion web full-stack desarrollada en **Python** utilizando el microframework **Flask**, una base de datos relacional **SQLite** y visualizacion tridimensional con **Three.js (WebGL)**. Integra siete modulos centrales articulados mediante una barra de navegacion fija:

1. **Antecedentes Historicos**: Cronologia analitica de 10 hitos seminales (desde la *Ars Magna* de Ramon Llull en 1305 hasta la Conferencia de Dartmouth en 1956) acompasada por su infografia de alta resolucion ampliable mediante visor Lightbox.
2. **Clasificacion Clasica de la IA**: Explicacion teorica de la taxonomia tripartita (**ANI**, **AGI**, **ASI**) complementada con estudios de caso reales y prospectivos acompanados de sus respectivas infografias tecnicas:
   - **ANI (Inteligencia Artificial Estrecha)**: Caso de estudio real *AlphaFold y el plegamiento de proteinas* (Premio Nobel de Quimica 2024).
   - **AGI (Inteligencia Artificial General)**: Caso de estudio proyectado *Coordinacion global ante una pandemia emergente*.
   - **ASI (Superinteligencia Artificial)**: Caso de estudio proyectado *Aceleracion de la solucion al cambio climatico* y dilemas de alineacion.
3. **Algoritmos de Busqueda y Optimizacion**:
   - Marco conceptual y formal: tupla formal del problema de busqueda P = &lang; S, s0, A(s), Result(s, a), GoalTest(s), c(s, a, s') &rang;.
   - Ejemplo formal aplicado: resolucion de ruta optima Puebla &rarr; Ciudad de Mexico con el algoritmo A* guiado por funcion f(n) = g(n) + h(n).
   - Simulador 2D de robot de surtido en almacen (`search_visualizer.html`) y consola del Chatbot Clasificador ML for Kids (`chatbot_ml.html`).
   - Infografia oficial dedicada (`algoritmos_busqueda.png`) con visor Lightbox en alta definicion.
   - Clasificacion exhaustiva en 4 paradigmas: *Busqueda Ciega (No Informada)*, *Busqueda Heuristica (Informada)* con criterios de admisibilidad y consistencia, *Busqueda Local* con memoria O(1), y *Busqueda Evolutiva* con operadores geneticos.
   - Tabla comparativa de criterios operativos y referencias bibliograficas canonicas (Russell & Norvig, Nilsson, Hart et al., Goldberg).
4. **Estacion Autonoma de Confinamiento RAEE 3D (`brazo_robotico.html`, `robot_arm_search.py`, `arm_ai_engine.py`, `train_arm_ai.py`, `arm_storage.py`)**:
   - Enfoque de impacto social: **Triaje Selectivo y Confinamiento Seguro sin Contacto de Residuos Peligrosos y Electronicos (RAEE)** hacia tres camaras fisicas diferenciadas en 3D (*Boveda Litio* para baterias de 18 kg, *Contenedor Cortantes* para chatarra de 12 kg y *Camara Plomo* para placas RAEE de 5 kg), con selector comparativo en vivo **Con IA Integrada vs. Base Anterior Sin IA**.
   - **Red Neuronal Convolucional 2D (CNN en NumPy)**: Inspeccion cenital RGB 32x32 con mapas de activacion reales (`Conv1` 16x16, `Conv2` 8x8) y mapa termico de saliencia por gradiente, entrenada sobre 3,600 capturas con rotacion 360 grados, ruido optico y oclusion parcial.
   - **Machine Learning Clasico (`scikit-learn`)**: `RandomForestClassifier` vs `LogisticRegression` para auditoria pre-maniobra de riesgo operativo SLA y `RandomForestRegressor` vs `Ridge` para estimacion energetica con carga fisica.
   - **Aprendizaje Profundo (MLP de 4 capas en NumPy)**: Politica neuronal activa por defecto en C-Space (`20 -> 96 -> 96 -> 48 -> 8`) entrenada sobre 18,000 estados optimos, ejecutable en vivo como estrategia `dl_net` en la escena **Three.js** junto con escaner optico 3D sobre la banda.
   - Escena interactiva en **Three.js** conectada en una sola consola al Espacio de Configuraciones (C-Space) discreto de $72 \times 72 = 5{,}184$ estados ($\theta_1, \theta_2$ en pasos de $5^\circ$), **Bitacora SQL** (`arm_runs`), **Inventario de Carga** (`arm_cargo_ledger`), **Memoria de Rutas CBR** (`arm_route_cache`) y **Consultor Mini-RAG**.
5. **Machine Learning (Aprendizaje Automatico)**:
   - Marco teorico formal del aprendizaje inductivo a partir de datos frente a la programacion basada en reglas fijas.
   - Desglose de los tres grandes paradigmas: *Supervisado*, *No Supervisado* y *Por Refuerzo*.
   - Ciclo de vida / Pipeline integral de 5 fases (Recoleccion, Feature Engineering, Entrenamiento, Evaluacion, Inferencia).
   - **Caso de Estudio y Simulador de Inferencia en Tiempo Real**: Demostracion interactiva de clasificacion binaria para deteccion de fraude bancario mediante el calculo en vivo del vector de caracteristicas, el logit ponderado y la funcion logistica (sigmoide).
6. **Glosario de Conceptos Clave**: Repositorio relacional de 20 conceptos tecnicos fundamentales con busqueda directa en tiempo real, perspectiva dinamica (3D Tilt) y modal para fichas tecnicas profundas.
7. **Ensayo Academico ("Etica y aspectos sociales de la inteligencia artificial")**:
   - Ensayo academico integro de Barranco Cervantes Jesus Manuel (Universidad Tecnologica de Puebla, Grupo 7°C, Septiembre 2026).
   - Indice interactivo lateral con navegacion rapida por capitulos y resaltado activo.
   - Tesis de las tres condiciones inseparables (finalidad legitima, evidencia verificable y mecanismos de reparacion).
   - 14 capitulos tematicos analiticos, tabla comparativa de dilema de asignacion de becas (Grupos A y B) y bibliografia academica completa en formato APA.
8. **Buscador Global Inteligente**: Ubicado de manera permanente en la barra superior; al escribir un termino desde cualquier seccion, activa automaticamente el Glosario y filtra los conceptos en tiempo real.

---

## 2. Decisiones de Arquitectura

### 2.1 Backend: Python, Flask y SQLite
- **Flask**: Microframework liviano, de respuesta instantanea y facil despliegue en entornos PaaS y contenedores WSGI mediante Gunicorn.
- **SQLite embebido (`glossary.db`)**: 
  - Almacena de forma relacional y estructurada los 20 conceptos tecnicos con indices en `category` y `slug`.
  - Mecanismo de **auto-inicializacion y siembra automatica** (`ensure_database_ready()` en `app.py`), permitiendo despliegues limpios en servidores en la nube sin requerir comandos de terminal manuales posteriores.

### 2.2 Arquitectura Modular de Plantillas (Jinja2)
- Para facilitar el mantenimiento y reducir la densidad de codigo de un archivo monolitico, la interfaz se estructura modularmente en:
  - `templates/components/`: Componentes transversales reutilizables (`navbar.html`, `footer.html`, `modal_concept.html`, `modal_lightbox.html`).
  - `templates/sections/`: Secciones de contenido autocontenidas (`antecedentes.html`, `clasificacion.html`, `busqueda.html`, `machine_learning.html`, `glosario.html`, `ensayo.html`).
  - `templates/index.html`: Plantilla raiz ensambladora mediante directivas de inclusion `{% include %}`.
  - Copia de respaldo historica e inalterada conservada como `templates/index.backup.html`.

### 2.3 Gestion de Activos e Infografias
- **Ruta física**: `static/images/`
- **Ruta pública**: `/static/images/<nombre_archivo>`
- **Infografias incorporadas**:
  - `timeline_antecedentes.png`: Infografia completa de la linea de tiempo historica.
  - `clasificacion_ani.jpg`: Infografia tecnica del estudio de caso de ANI con AlphaFold.
  - `clasificacion_agi.jpg`: Infografia del caso prospectivo de AGI ante pandemias.
  - `clasificacion_asi.jpg`: Infografia del caso prospectivo de ASI frente al cambio climatico.
- **Visor Lightbox de Alta Definicion**:
  - Componente modal en JavaScript vanilla que permite abrir e inspeccionar cualquier infografia a pantalla completa con scroll fluido para leer texto de tamano pequeno.
- **Mecanismo de Respaldo (Fallback)** para conceptos del glosario:
  - Si un concepto aun no tiene imagen fisica, se genera un diseno geometrico vectorial en SVG adaptado a la categoria correspondiente.

### 2.3 Depuracion y Limpieza Visual
- **Remocion del rotulo "Compendio de IA"**: La barra superior ahora se enfoca estrictamente en las tres opciones de navegacion (`Antecedentes`, `Clasificacion Clasica de la IA`, `Glosario`) y sus herramientas globales.
- **Remocion de la barra horizontal de categorias**: Se elimino la hilera de botones de categorias y la barra de desplazamiento horizontal para evitar ruido visual y brindar acceso directo a la cuadricula de conceptos.

### 2.4 Frontend: Diseno Editorial e Interacciones 3D
- **Tipografias**: *Fraunces* (fuente con serifas de contraste editorial para titulares) e *IBM Plex Sans* (fuente humanista optimizada para legibilidad en pantalla). Para codigo y formulas matematicas se emplea *IBM Plex Mono*.
- **Paleta Cromatica Institucional**: Tonos crema (`#EDEFEA`), tinta profunda (`#1E2A33`), acentos en oro viejo (`#A9752E`) y verde azulado (`#2F6F63`).
- **Modo Claro / Oscuro**: Totalmente funcional y persistente mediante `localStorage` y media query `prefers-color-scheme`.
- **Inclinacion 3D (Tilt)**: Calculo matricial en tiempo real que aplica `rotateX` y `rotateY` proporcionales a las coordenadas del raton dentro de la tarjeta, junto con un resplandor dinamico de iluminacion especular (`--glare-x`, `--glare-y`).
- **Ausencia de emojis**: Estricto cumplimiento del requerimiento de no emplear emojis en interfaces, codigo o documentacion.

---

## 3. Catalogo de los 20 Conceptos de IA en el Glosario

1. Redes Neuronales Artificiales (ANN)
2. Aprendizaje Profundo (Deep Learning)
3. Modelos de Lenguaje Grande (LLMs)
4. Arquitectura Transformer
5. Mecanismo de Autoatencion (Self-Attention)
6. Aprendizaje Supervisado
7. Aprendizaje No Supervisado
8. Aprendizaje por Refuerzo (RL)
9. RLHF (Refuerzo con Feedback Humano)
10. Vision por Computadora (CV)
11. Procesamiento del Lenguaje Natural (NLP)
12. Modelos de Difusion
13. Redes Generativas Antagonicas (GANs)
14. RAG (Generacion Aumentada por Recuperacion)
15. Incrustaciones Vectoriales (Embeddings)
16. Agentes Autonomos y Sistemas Multi-Agente
17. Alucinacion en Modelos de Lenguaje
18. Ajuste Fino y LoRA (Fine-Tuning)
19. Descenso de Gradiente y Retropropagacion (Backpropagation)
20. Sobreajuste y Regularizacion (Overfitting & Dropout)

---

## 4. Endpoints de la API REST

- `GET /`: Renderizado de la pagina web unificada.
- `GET /health`: Estado de salud del servidor (`{"status": "ok"}`).
- `GET /api/concepts`: Listado filtrable de conceptos (`search`, `favorites`).
- `GET /api/concepts/<int:id>`: Detalle de ficha tecnica profunda.
- `POST /api/concepts/<int:id>/favorite`: Alternador del estado de favorito.
- `GET /api/quiz`: Generador de cuestionario dinamico de opcion multiple.
- `POST /api/chatbot/classify`, `POST /api/chatbot/verify-key`, `GET /api/chatbot/training-data`, `POST /api/chatbot/train`: Endpoints del clasificador ML for Kids.
- `GET /api/arm/presets`, `POST /api/arm/solve`, `POST /api/arm/compare`, `POST /api/arm/solve-sequence`, `POST /api/arm/compare-sequence`: Planificador en C-Space y controlador Deep Learning (`dl_net`) del Brazo Robotico 3D.
- `GET /api/arm/ai/metrics`, `POST /api/arm/ai/vision`, `POST /api/arm/ai/audit`, `POST /api/arm/ai/pipeline`: Inferencia ligera en tiempo real de CNN 2D, Machine Learning y Deep Learning sobre pesos entrenados (`models/arm_ai_weights.npz`).
- `GET /api/arm/history`, `DELETE /api/arm/history`, `POST /api/arm/rag`: Bitacora SQL, Memoria de Rutas (CBR) y Consultor Mini-RAG sobre `glossary.db`.

---

## 5. Instrucciones de Despliegue en Produccion

### Despliegue en Render / Railway / Heroku
1. Empujar el codigo a un repositorio Git.
2. Configurar el servicio web:
   - **Comando de construccion**: `pip install -r requirements.txt`
   - **Comando de inicio**: `gunicorn app:app`
3. El archivo `Procfile` y las variables de puerto (`PORT`) son detectadas de manera automatica. La base de datos se inicializa y siembra en el primer arranque.

### Ejecucion Local en Windows
Hacer doble clic en `run.bat` o ejecutar:
```powershell
pip install -r requirements.txt
python app.py
```
Abrir `http://localhost:5000` en el navegador web.


---

## 6. Informe de Justificacion de IA en el Brazo Robotico 3D

*(Documento completo con graficas de alta resolucion disponible tambien en `Informe_Justificacion_IA_Brazo_Robotico.pdf`, generado de forma reproducible mediante `python generate_ai_justification_report.py`).*

### 6.1 Descripcion del problema
En Mexico se generan mas de **1.2 millones de toneladas anuales de Residuos de Aparatos Electricos y Electronicos (RAEE)** y baterias de litio agotadas. En centros de acopio y plantas de reciclaje, la clasificacion primaria sigue ejecutandose manualmente, exponiendo a los trabajadores a fugas termicas superiores a 600 °C y gases corrosivos en celdas de litio danadas (18 kg), heridas punzocortantes en chatarra estructural contaminada (12 kg) e intoxicacion cronica por plomo, cadmio y mercurio en placas electronicas (5 kg).

En su version inicial, el brazo robotico solo ejecutaba algoritmos clasicos de busqueda en grafos (`A*`, `UCS`, `Voraz`, `BFS`, `DFS`) hacia un destino fijo, requiriendo que un humano identificara manualmente cada pieza y careciendo de percepcion visual, estimacion preventiva de riesgo y aprendizaje profundo. Para resolver esta necesidad social de forma autonoma y sin contacto humano, se evoluciono la estacion robotica integrando tres programas ejecutables en Python:
1. **Red Neuronal Convolucional 2D (`HazardWasteCNN`)**: Clasifica imagenes cenitales RGB de `32x32` pixeles del residuo en banda y selecciona automaticamente su camara de contencion en 3D (*Boveda Litio*, *Contenedor Cortantes* o *Camara Plomo*).
2. **Aprendizaje Automatico Supervisado (`RandomForestClassifier` y `RandomForestRegressor` en `scikit-learn`)**: Audita antes del movimiento la probabilidad de cumplir el margen operativo (`SLA <= 900` estados) y estima el consumo energetico considerando la masa fisica detectada.
3. **Aprendizaje Profundo (`DeepCSpacePolicyMLP` de 4 capas: `20 -> 96 -> 96 -> 48 -> 8`)**: Controlador neuronal entrenado sobre `18,000` transiciones optimas en C-Space para guiar las articulaciones sin colisiones con minima exploracion.

### 6.2 Resultados de ejecucion
Los tres modelos fueron entrenados desde cero en `train_arm_ai.py` y evaluados sobre particiones independientes de prueba (25% retenido), exportando sus parametros reales a `models/arm_ai_weights.npz` (`315.4 KB`) y `models/arm_ai_metrics.json`:

| Programa ejecutado | Arquitectura / Modelo | Conjunto de evaluacion | Resultado experimental | Linea base comparada |
| :--- | :--- | :--- | :--- | :--- |
| **CNN 2D (Vision)** | `Conv(3->8)->Pool->Conv(8->16)->Pool->FC(1024->48->3)` | `N = 900` imagenes RGB `32x32` con rotacion 360°, ruido y 42% oclusion | **99.67% Accuracy** · F1 macro **0.9967** (~0.8 ms) | Reglas fijas por color RGB: **75.11%** (+24.56 pts) |
| **ML Clasificador SLA** | `RandomForestClassifier` (40 arboles, prof. 8) | `N = 225` misiones fisicas multi-etapa (de 900 totales) | **79.11% Accuracy** · **ROC-AUC 0.875** · F1 **0.840** | `LogisticRegression`: **76.89%** (AUC 0.858) |
| **ML Regresor Energia** | `RandomForestRegressor` (40 arboles) | Misiones con cargas de 5, 12 y 18 kg e imprevistos | **R² = 0.865** · Error MAE **8.76 u.** | Regresion lineal `Ridge`: **R² = 0.691** |
| **Deep Learning (Control)** | `MLP 20 -> 96 -> 96 -> 48 -> 8` (ReLU + Softmax) | `N = 3,600` transiciones C-Space + 3 misiones completas | **90.92% Top-1** · **97.19% Top-2** · **100% misiones resueltas** | Reduce estados explorados entre **63.3% y 95.7%** frente a `A*` |

### 6.3 Interpretacion de los resultados
- **Superioridad de la CNN 2D frente a reglas tradicionales:** Cuando una pieza llega con polvo industrial, sombras u oclusion parcial, el color promedio global se distorsiona y provoca que las reglas condicionales envien baterias de litio al contenedor equivocado (riesgo de incendio demostrado interactivamente en el *Modo Base Anterior Sin IA*). En cambio, `Conv1` (`16x16`) y `Conv2` (`8x8`) extraen rasgos geometricos invariantes (las cuatro celdas cilindricas de litio, el marco hueco metalico y los pines del circuito).
- **Capacidad no lineal de Random Forest en auditoria fisica:** El gasto energetico y el riesgo de bloqueo dependen del producto no lineal entre el porcentaje obstruido del C-Space, el rodeo angular y el peso del residuo (`5` a `18 kg`), razon por la cual los ensambles de arboles superan consistentemente a los modelos lineales (`LogisticRegression` y `Ridge`).
- **Complementariedad entre Busqueda Heuristica y Deep Learning:** Mientras `A*` garantiza rutas matematicamente optimas pero requiere expandir entre `139` y `1,834` estados por mision, la red profunda destila ese conocimiento en pesos sinapticos y resuelve las mismas maniobras inspeccionando solo `51` a `99` posturas (`< 1.5 ms`), cumpliendo holgadamente el SLA operativo incluso en pasillos estrechos.

### 6.4 Conclusiones
1. **Resolucion practica de un problema social real:** La estacion autonoma elimina la exposicion directa de trabajadores humanos a residuos toxicos, inflamables y punzocortantes mediante clasificacion optica sin contacto y confinamiento selectivo en tres camaras dedicadas.
2. **Integracion coherente y demostrable en vivo:** La unificacion de **CNN 2D + Machine Learning + Deep Learning** sobre la base cinematica del brazo robotico transforma un simulador de busqueda con destinos fijos en un sistema cibernetico completo de percepcion, prediccion y accion.
3. **Ingenieria ligera lista para produccion:** La inferencia vectorizada en NumPy (`< 2 ms`, `< 30 MB` de RAM) con trazabilidad en SQLite permite desplegar los tres modelos reales en la nube de forma sostenible, auditable y sin requerir GPUs dedicadas.
