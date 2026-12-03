# Evolucion del Brazo Robotico: del brazo base a la Estacion Autonoma de Confinamiento RAEE

Este documento resume que cambio frente al primer brazo robotico y como se justifica el cambio con aprendizaje automatico, aprendizaje profundo y redes neuronales convolucionales (CNN).

## 1. Punto de partida: el primer brazo robotico

- Brazo de 2 articulaciones en una celda 2D/3D (Three.js) con planificacion de movimientos en el espacio de configuraciones (72 x 72 posturas).
- Cinco algoritmos de busqueda clasicos: A*, Costo Uniforme, Voraz, BFS y DFS.
- Tareas fijas (pick and place, soldadura) con piezas y obstaculos predefinidos de ambiente automotriz.
- Una sola pieza y un solo destino. El brazo no "entendia" lo que movia: la carga estaba decidida de antemano.
- Limites: no percibe, no estima riesgo antes de actuar y su costo de busqueda crece con la complejidad de la celda.

## 2. Problema social que se resuelve

La clasificacion manual de residuos peligrosos (baterias de litio danadas, chatarra cortante, placas electronicas con Pb/Cd) expone a trabajadores y recicladores informales a quemaduras quimicas, cortes, metales pesados y lesiones por carga. La estacion identifica el residuo y lo confina en su contenedor seguro sin contacto humano.

## 3. Que cambio (resumen)

| Aspecto | Brazo base | Estacion con IA |
|---|---|---|
| Percepcion | Ninguna: la carga viene dada | **CNN 2D** clasifica el residuo desde una camara cenital 32x32 RGB |
| Decision de destino | Fija | Selectiva: 3 contenedores (Boveda Litio, Cont. Cortantes, Camara Plomo) segun la clase detectada |
| Evaluacion de riesgo | No existe | **ML (Random Forest + Regresion Logistica)** predice probabilidad SLA y energia antes de moverse |
| Control de movimiento | Busqueda clasica | **Deep Learning (MLP 4 capas, 20-96-96-48-8)** entrenado por imitacion sobre A* |
| Escena | Preestablecida | **Sandbox abierto**: arrastrar contenedores y equipos, `+ Tambor` / `- Tambor`, `Escena Azar`, `Lote Aleatorio` |
| Modelo visual | Piezas y equipos automotrices | Residuos, camaras de contencion, tambores y portico de camara propios de una planta RAEE |
| Retroalimentacion | Resultado al final | **Tiempo real**: el stepper CNN/ML/DL se actualiza al arrastrar y paso a paso durante el movimiento |
| Comparacion | No hay | Interruptor **Con IA Integrada** vs **Base Anterior Sin IA** sobre la misma escena |

## 4. Como funciona cada componente y como se justifica

### 4.1 CNN 2D (vision)
- **Que hace:** recibe la imagen cenital del residuo y devuelve la clase y su confianza. Muestra saliencia y mapas de activacion Conv1/Conv2.
- **Justificacion:** una regla fija por color falla cuando la pieza esta sucia, rotada o parcialmente tapada. La CNN aprende morfologia (celdas cilindricas, marco, pines) y resiste esas variaciones.
- **Evidencia en la app:** el modo `Base Anterior Sin IA` manda la pieza al contenedor equivocado con `Ensuciar + Ocluir` y muestra alerta roja; con `Con IA Integrada` el destino es correcto. Las metricas de exactitud CNN vs reglas se ven en el modal de resultados.

### 4.2 Machine Learning clasico (riesgo y energia)
- **Que hace:** antes de mover el brazo, estima la probabilidad de cumplir la maniobra dentro del SLA (900 posturas) y la energia total, a partir de 10 atributos de la escena (bloqueo del espacio, obstaculos, distancia, holgura, masa, torque, etapas, imprevisto).
- **Justificacion:** permite anticipar celdas riesgosas en lugar de descubrirlo al fallar. Random Forest supera a Regresion Logistica y Ridge porque captura interacciones no lineales.
- **Evidencia en la app:** el velocimetro cambia al arrastrar un obstaculo; la barra "energia real" se compara contra la prediccion.

### 4.3 Deep Learning (control)
- **Que hace:** una red MLP de 4 capas decide el siguiente movimiento angular (8 acciones) con una mascara de seguridad contra colisiones. Si queda atrapada en una trampa concava, un escudo hibrido busca la salida guiado por las probabilidades de la red.
- **Justificacion:** explora muchas menos posturas que la busqueda clasica con energia cercana a la optima. Ejemplo tipico de la app: decenas de posturas en ~0.1 s frente a cientos de A*.
- **Aclaracion honesta:** en el modo hibrido parte de los pasos los resuelve el escudo, no la red directamente; la app lo reporta como `neuronal + escudo`.

## 5. Experimentacion libre (sandbox)

La docente puede modificar la celda sin romperla:
- Arrastrar en 3D cualquiera de los 3 contenedores, la banda de entrada, los obstaculos y los tambores.
- Agregar o quitar hasta 6 tambores quimicos.
- `Escena Azar`: reubica obstaculos, contenedores y postura inicial validando alcance y colisiones.
- `Lote Aleatorio`: genera un residuo con clase, rotacion, ruido y oclusion aleatorios.
- La IA recalcula con cada cambio; no hay resultados guionizados.

## 6. Tiempo real

- **Al arrastrar:** ML y DL se reevaluan aproximadamente cada 0.3 s.
- **Durante la busqueda:** la tarjeta de control muestra posturas evaluadas.
- **Durante el movimiento:** muestra la accion actual (por ejemplo `Hombro +5°`), el paso y los angulos; la tarjeta ML compara energia acumulada contra la predicha.
- Las tarjetas activas muestran la etiqueta `EN VIVO`.

## 7. Guia breve para la exposicion

1. Activar `Base Anterior Sin IA`, pulsar `Ensuciar + Ocluir` y `Escanear Banda 3D`: la pieza va al contenedor equivocado.
2. Activar `Con IA Integrada` y repetir: la CNN acierta y el brazo confina la pieza.
3. Arrastrar un tambor delante de la ruta y observar el cambio de riesgo (ML) y de posturas (DL) en vivo.
4. Pulsar `Escena Azar` y `Lote Aleatorio` para mostrar que el sistema generaliza a situaciones nuevas.
5. Cerrar con el beneficio social: ningun trabajador toca el residuo.

## 8. Limitaciones

- Simulacion: no hay robot ni camara fisicos; las imagenes de la CNN son sinteticas.
- El 2D plano del brazo es una simplificacion de un manipulador real.
- Con muchos obstaculos o escenas inalcanzables el sistema reporta fallo de ruta en lugar de forzar una solucion.

## 9. Archivos principales

- `templates/sections/brazo_robotico.html`: estacion unificada.
- `static/js/brazo_robotico.js`: escena 3D, sandbox y telemetria en vivo.
- `static/js/arm_ai_lab.js`: CNN, ML, DL y stepper.
- `arm_ai_engine.py`, `robot_arm_search.py`: inferencia y planificacion.
- `DOCUMENTATION.md`: informe formal (problema, resultados, interpretacion, conclusiones).
