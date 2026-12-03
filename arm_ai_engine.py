"""
arm_ai_engine.py
Motor unificado de Inteligencia Artificial para el Brazo Robotico Autonomo 3D
enfocado en un problema social real: Clasificacion y Confinamiento Seguro sin
Contacto de Residuos Peligrosos y Electronicos (RAEE).

Ejecuta inferencia matematica real (compatible con despliegue ligero en nube
usando pesos entrenados con PyTorch y scikit-learn exportados a formato .npz):
  1. Red Neuronal Convolucional 2D (CNN): Inspeccion visual cenital RGB (32x32)
     de residuos en banda con mapas de activacion Conv1/Conv2 y mapa de saliencia.
  2. Aprendizaje Automatico Clasico (ML): Random Forest + Regresion Logistica
     para auditoria pre-maniobra de riesgo operativo (SLA) y regresion de energia.
  3. Aprendizaje Profundo (Deep Learning - MLP 4 capas): Politica neuronal en
     C-Space (20 -> 96 -> 96 -> 48 -> 8) entrenada por imitacion sobre A*.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import robot_arm_search as ras

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
WEIGHTS_PATH = os.path.join(MODELS_DIR, "arm_ai_weights.npz")
METRICS_PATH = os.path.join(MODELS_DIR, "arm_ai_metrics.json")

IMG_SIZE = 32

# Orden canonico de las 8 acciones angulares en C-Space (coincide con _MOVES_8)
DL_ACTIONS: Tuple[Tuple[int, int, float, str], ...] = (
    (1, 0, ras.COST_SHOULDER, "Hombro +5°"),
    (-1, 0, ras.COST_SHOULDER, "Hombro -5°"),
    (0, 1, ras.COST_ELBOW, "Codo +5°"),
    (0, -1, ras.COST_ELBOW, "Codo -5°"),
    (1, 1, ras.COST_DIAG, "Diag (+5°, +5°)"),
    (1, -1, ras.COST_DIAG, "Diag (+5°, -5°)"),
    (-1, 1, ras.COST_DIAG, "Diag (-5°, +5°)"),
    (-1, -1, ras.COST_DIAG, "Diag (-5°, -5°)"),
)

# Catalogo de impacto social (Opcion A: Residuos Peligrosos / RAEE) mapeado 1-a-1 con CARGO_CATALOG
RAEE_CLASSES: Tuple[Dict[str, Any], ...] = (
    {
        "class_index": 0,
        "cargo_id": "battery_module",
        "name": "Celda Litio EV Danada",
        "short_name": "Celda Litio (18 kg)",
        "hazard_type": "Riesgo Termico y Fuga Quimica (HF / Litio)",
        "hazard_level": "Critico",
        "containment_protocol": "Confinamiento ignifugo en contenedor criogenico",
        "social_benefit": "Evita quemaduras quimicas, inhalacion de fluoruro de hidrogeno y lumbalgia por carga de 18 kg.",
        "weight_kg": 18.0,
        "color_hex": "#38bdf8",
    },
    {
        "class_index": 1,
        "cargo_id": "door_panel",
        "name": "Chasis Metalico Contaminado",
        "short_name": "Chatarra Cortante (12 kg)",
        "hazard_type": "Riesgo Punzocortante y Solvente Industrial",
        "hazard_level": "Alto",
        "containment_protocol": "Traslado a prensa de compactacion sellada",
        "social_benefit": "Previene laceraciones profundas, amputaciones en mano y contacto dermico con aceites toxicos.",
        "weight_kg": 12.0,
        "color_hex": "#f59e0b",
    },
    {
        "class_index": 2,
        "cargo_id": "ecu_sensor",
        "name": "Modulo Electronico RAEE (Pb/Cd)",
        "short_name": "Placa RAEE (5 kg)",
        "hazard_type": "Toxicidad por Metales Pesados (Plomo, Cadmio, Mercurio)",
        "hazard_level": "Medio-Alto",
        "containment_protocol": "Separacion fina hacia capsula de recuperacion",
        "social_benefit": "Impide contaminacion de mantos freaticos y exposicion neurologica en recicladores informales.",
        "weight_kg": 5.0,
        "color_hex": "#10b981",
    },
)

CLASS_BY_CARGO_ID: Dict[str, Dict[str, Any]] = {c["cargo_id"]: c for c in RAEE_CLASSES}

ML_FEATURE_NAMES: Tuple[str, ...] = (
    "blocked_ratio",
    "num_obstacles",
    "angular_span_norm",
    "cartesian_dist_norm",
    "min_goal_postures_norm",
    "min_clearance_norm",
    "weight_kg_norm",
    "torque_factor",
    "stage_count_norm",
    "had_unexpected",
)

ML_FEATURE_LABELS_ES: Tuple[str, ...] = (
    "Fraccion C-Space bloqueada",
    "Densidad de obstaculos",
    "Distancia angular toroidal",
    "Recorrido cartesiano (px)",
    "Posturas meta libres (IK)",
    "Holgura minima a maquinas",
    "Masa del residuo (kg)",
    "Penalizacion por torque",
    "Etapas encadenadas",
    "Obstaculo imprevisto activo",
)

_CACHED_WEIGHTS: Optional[Dict[str, np.ndarray]] = None
_CACHED_METRICS: Optional[Dict[str, Any]] = None


def reload_ai_artifacts() -> None:
    """Fuerza la recarga en memoria de los pesos .npz y metricas .json."""
    global _CACHED_WEIGHTS, _CACHED_METRICS
    _CACHED_WEIGHTS = None
    _CACHED_METRICS = None


def _load_weights() -> Dict[str, np.ndarray]:
    global _CACHED_WEIGHTS
    if _CACHED_WEIGHTS is None:
        if not os.path.isfile(WEIGHTS_PATH):
            raise FileNotFoundError(
                f"No se encontraron pesos entrenados en {WEIGHTS_PATH}. Ejecute train_arm_ai.py primero."
            )
        with np.load(WEIGHTS_PATH, allow_pickle=False) as data:
            _CACHED_WEIGHTS = {k: data[k] for k in data.files}
    return _CACHED_WEIGHTS


def get_training_metrics() -> Dict[str, Any]:
    """Devuelve el resumen experimental real generado durante el entrenamiento."""
    global _CACHED_METRICS
    if _CACHED_METRICS is None:
        if not os.path.isfile(METRICS_PATH):
            return {"trained": False, "classes": list(RAEE_CLASSES)}
        with open(METRICS_PATH, "r", encoding="utf-8") as fh:
            _CACHED_METRICS = json.load(fh)
    return _CACHED_METRICS


# =========================================================================
# 1. GENERADOR SINTETICO DE CAMARA CENITAL (32x32 RGB) PARA VISION CNN
# =========================================================================

def render_raee_camera_sample(
    class_index: int = 0,
    angle_deg: float = 25.0,
    noise_level: float = 0.08,
    occlusion: bool = False,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    scale: float = 1.0,
    seed: Optional[int] = None,
    color_jitter: float = 0.0,
) -> np.ndarray:
    """
    Genera una imagen RGB realista (3, 32, 32) en rango [0.0, 1.0] capturada
    por la camara cenital sobre la banda transportadora de residuos peligrosos.
    """
    rng = np.random.default_rng(seed)
    h = w = IMG_SIZE
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Fondo industrial: banda transportadora estriada con iluminacion lateral
    belt = np.zeros((3, h, w), dtype=np.float32)
    stripes = 0.028 * np.sin((yy + xx * 0.25) * 1.45)
    illum_grad = 0.06 * ((xx - 16.0) / 16.0) - 0.04 * ((yy - 16.0) / 16.0)
    base_lum = 0.17 + stripes + illum_grad
    belt[0] = base_lum * 0.94
    belt[1] = base_lum * 1.00
    belt[2] = base_lum * 1.08

    # Rieles guia laterales de la banda
    rail_mask = (yy < 2.5) | (yy > 29.5)
    belt[0, rail_mask] = 0.30
    belt[1, rail_mask] = 0.33
    belt[2, rail_mask] = 0.36

    # Coordenadas locales rotadas y escaladas respecto al centro de la pieza
    cx = 15.5 + float(shift_x)
    cy = 15.5 + float(shift_y)
    rad = math.radians(float(angle_deg))
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    sc = max(0.72, min(1.25, float(scale)))
    dx = (xx - cx) / sc
    dy = (yy - cy) / sc
    u = dx * cos_a + dy * sin_a
    v = -dx * sin_a + dy * cos_a

    # Variacion cromatica industrial (polvo, oxidacion, balance de blancos)
    if color_jitter > 0.0:
        tint = rng.normal(0.0, color_jitter, size=(3, 1, 1)).astype(np.float32)
    else:
        tint = np.zeros((3, 1, 1), dtype=np.float32)

    img = belt.copy()

    # Sombra proyectada sobre la banda
    shadow_u = u - 1.2
    shadow_v = v - 1.4
    if class_index == 2:
        shadow_mask = (shadow_u ** 2 + shadow_v ** 2) <= 9.2 ** 2
    else:
        shadow_mask = (np.abs(shadow_u) <= 9.8) & (np.abs(shadow_v) <= 7.8)
    img[:, shadow_mask] *= 0.62

    if int(class_index) == 0:
        # Clase 0: Celda Litio EV Danada (carcasa rectangular + 4 celdas cilindricas + barra colectora)
        pack_mask = (np.abs(u) <= 9.0) & (np.abs(v) <= 7.4)
        bevel = 1.0 - 0.16 * (np.abs(u) / 9.5 + np.abs(v) / 8.0)
        img[0, pack_mask] = (0.14 + 0.12 * bevel[pack_mask])
        img[1, pack_mask] = (0.46 + 0.16 * bevel[pack_mask])
        img[2, pack_mask] = (0.76 + 0.18 * bevel[pack_mask])

        # 4 celdas cilindricas de litio en cuadricula 2x2
        for cu, cv in ((-4.3, -3.3), (4.3, -3.3), (-4.3, 3.3), (4.3, 3.3)):
            r2 = (u - cu) ** 2 + (v - cv) ** 2
            cell_ring = r2 <= 2.45 ** 2
            cell_core = r2 <= 1.25 ** 2
            img[0, cell_ring] = 0.78
            img[1, cell_ring] = 0.83
            img[2, cell_ring] = 0.88
            img[0, cell_core] = 0.52
            img[1, cell_core] = 0.58
            img[2, cell_core] = 0.65

        # Barra colectora central de alto voltaje
        bus_mask = (np.abs(u) <= 6.8) & (np.abs(v) <= 1.05)
        img[0, bus_mask] = 0.94
        img[1, bus_mask] = 0.48
        img[2, bus_mask] = 0.14

    elif int(class_index) == 1:
        # Clase 1: Chasis Metalico Contaminado (marco hueco rectangular con travesano diagonal/central)
        outer = (np.abs(u) <= 9.6) & (np.abs(v) <= 7.2)
        window1 = (u >= -6.6) & (u <= -1.1) & (np.abs(v) <= 4.1)
        window2 = (u >= 1.1) & (u <= 6.6) & (np.abs(v) <= 4.1)
        frame_mask = outer & (~window1) & (~window2)

        metallic = 0.82 + 0.18 * np.cos(u * 0.45)
        img[0, frame_mask] = 0.82 * metallic[frame_mask]
        img[1, frame_mask] = 0.56 * metallic[frame_mask]
        img[2, frame_mask] = 0.20 * metallic[frame_mask]

        # Refuerzo de acero transversal superior
        rib_mask = (np.abs(u) <= 7.8) & (np.abs(v) <= 1.25)
        img[0, rib_mask] = 0.76
        img[1, rib_mask] = 0.79
        img[2, rib_mask] = 0.84

    else:
        # Clase 2: Modulo Electronico RAEE (placa circular/octagonal + domo central + pines metalicos)
        rad_sq = u ** 2 + v ** 2
        pcb_mask = rad_sq <= 8.4 ** 2
        img[0, pcb_mask] = 0.13
        img[1, pcb_mask] = 0.62
        img[2, pcb_mask] = 0.46

        # Pistas/pines perimetrales de soldadura (plomo-estano)
        for k in range(8):
            ang_k = k * (math.pi / 4.0)
            pu = 6.5 * math.cos(ang_k)
            pv = 6.5 * math.sin(ang_k)
            pin_mask = ((u - pu) ** 2 + (v - pv) ** 2) <= 1.05 ** 2
            img[0, pin_mask] = 0.84
            img[1, pin_mask] = 0.82
            img[2, pin_mask] = 0.72

        # Domo optico / encapsulado IC central
        dome_ring = rad_sq <= 3.7 ** 2
        dome_glint = ((u + 0.9) ** 2 + (v + 0.9) ** 2) <= 1.4 ** 2
        img[0, dome_ring] = 0.22
        img[1, dome_ring] = 0.68
        img[2, dome_ring] = 0.86
        img[:, dome_glint] = 0.95

    # Aplicar desviacion cromatica (simula grasa, polvo o iluminacion calida/fria)
    img = img + tint

    # Oclusion parcial opcional (mancha de grasa industrial o barra de sombra sobre el objeto)
    if occlusion:
        occ_angle = rng.uniform(-0.8, 0.8) if seed is not None else 0.35
        occ_band = np.abs((xx - cx) * math.cos(occ_angle) + (yy - cy) * math.sin(occ_angle) - 1.5) <= 3.1
        img[:, occ_band] = img[:, occ_band] * 0.22 + 0.06

    # Ruido Gaussiano del sensor CMOS + destellos puntuales
    nl = max(0.0, min(0.45, float(noise_level)))
    if nl > 0.0:
        img = img + rng.normal(0.0, nl, size=img.shape).astype(np.float32)

    return np.clip(img, 0.0, 1.0)


def _rule_based_color_baseline(img: np.ndarray) -> Dict[str, Any]:
    """
    Clasificador rigido tradicional (if-else por promedio de color central)
    para contrastar contra la CNN cuando hay ruido, polvo u oclusion.
    """
    crop = img[:, 8:24, 8:24]
    r_mean = float(np.mean(crop[0]))
    g_mean = float(np.mean(crop[1]))
    b_mean = float(np.mean(crop[2]))

    # Reglas manuales ingenuas basadas solo en color dominante
    if b_mean > r_mean + 0.09 and b_mean > g_mean + 0.03:
        pred = 0
    elif r_mean > b_mean + 0.08 and r_mean > 0.34:
        pred = 1
    elif g_mean > r_mean + 0.06:
        pred = 2
    else:
        # Si hay polvo, variacion cromatica u oclusion cae en ambiguedad
        scores = [b_mean - 0.5 * r_mean, r_mean - 0.5 * b_mean, g_mean - 0.4 * r_mean]
        pred = int(np.argmax(scores))

    return {
        "predicted_index": pred,
        "predicted_cargo_id": RAEE_CLASSES[pred]["cargo_id"],
        "predicted_name": RAEE_CLASSES[pred]["short_name"],
        "rgb_means": [round(r_mean, 3), round(g_mean, 3), round(b_mean, 3)],
    }


# =========================================================================
# 2. INFERENCIA EXACTA CNN 2D + MAPAS DE CARACTERISTICAS + SALIENCIA
# =========================================================================

def _conv2d_3x3_same(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """
    Convolucion espacial 2D exacta con kernel 3x3 y padding=1.
    x: (C_in, H, W), weight: (C_out, C_in, 3, 3), bias: (C_out,)
    Retorna: (C_out, H, W)
    """
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
    windows = sliding_window_view(padded, (3, 3), axis=(1, 2))  # (C_in, H, W, 3, 3)
    out = np.einsum("ihwkl,oikl->ohw", windows, weight, optimize=True)
    return out + bias[:, None, None]


def _maxpool2d_2x2(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """MaxPool2d(2, 2) exacto devolviendo tambien la mascara para gradiente de saliencia."""
    c, h, w = x.shape
    reshaped = x.reshape(c, h // 2, 2, w // 2, 2)
    pooled = reshaped.max(axis=(2, 4))
    mask = (reshaped == pooled[:, :, None, :, None]).reshape(c, h, w).astype(np.float32)
    return pooled, mask


def _conv2d_3x3_backward_input(grad_out: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Gradiente exacto respecto a la entrada de una capa Conv2d 3x3 padding=1."""
    w_flip = weight[:, :, ::-1, ::-1].transpose(1, 0, 2, 3)  # (C_in, C_out, 3, 3)
    padded = np.pad(grad_out, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
    windows = sliding_window_view(padded, (3, 3), axis=(1, 2))
    return np.einsum("ohwkl,iokl->ihw", windows, w_flip, optimize=True)


def _normalize_map(arr: np.ndarray) -> List[List[float]]:
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    span = vmax - vmin if vmax - vmin > 1e-6 else 1.0
    norm = (arr - vmin) / span
    return [[round(float(v), 3) for v in row] for row in norm]


def infer_cnn_vision(
    class_index: int = 0,
    angle_deg: float = 25.0,
    noise_level: float = 0.08,
    occlusion: bool = False,
    color_jitter: float = 0.04,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Ejecuta la camara cenital + Red Neuronal Convolucional (CNN) en tiempo real.
    Retorna imagen RGB, mapas de caracteristicas Conv1/Conv2, mapa de calor de
    atencion por gradiente (Saliency) y probabilidades Softmax.
    """
    t0 = time.perf_counter()
    w = _load_weights()
    cls_idx = int(class_index) % len(RAEE_CLASSES)

    img = render_raee_camera_sample(
        class_index=cls_idx,
        angle_deg=angle_deg,
        noise_level=noise_level,
        occlusion=occlusion,
        color_jitter=color_jitter,
        seed=seed,
    )

    # Normalizacion identica a PyTorch: (x - 0.5) / 0.5
    x0 = (img - 0.5) / 0.5

    # Capa Convolucional 1: (3, 32, 32) -> (8, 32, 32) -> ReLU -> MaxPool -> (8, 16, 16)
    z1 = _conv2d_3x3_same(x0, w["cnn_conv1_w"], w["cnn_conv1_b"])
    a1 = np.maximum(0.0, z1)
    p1, mask1 = _maxpool2d_2x2(a1)

    # Capa Convolucional 2: (8, 16, 16) -> (16, 16, 16) -> ReLU -> MaxPool -> (16, 8, 8)
    z2 = _conv2d_3x3_same(p1, w["cnn_conv2_w"], w["cnn_conv2_b"])
    a2 = np.maximum(0.0, z2)
    p2, mask2 = _maxpool2d_2x2(a2)

    # Clasificador denso: Flatten(1024) -> Linear(48) -> ReLU -> Linear(3) -> Softmax
    flat = p2.reshape(-1)
    fc1_z = w["cnn_fc1_w"] @ flat + w["cnn_fc1_b"]
    fc1_a = np.maximum(0.0, fc1_z)
    logits = w["cnn_fc2_w"] @ fc1_a + w["cnn_fc2_b"]

    shifted = logits - np.max(logits)
    exp_l = np.exp(shifted)
    probs = exp_l / np.sum(exp_l)
    pred_idx = int(np.argmax(probs))

    # Retropropagacion analitica de la clase predicha hacia la imagen (Saliency Heatmap 32x32)
    d_fc1_a = w["cnn_fc2_w"][pred_idx]  # (48,)
    d_fc1_z = d_fc1_a * (fc1_z > 0.0).astype(np.float32)
    d_p2 = (w["cnn_fc1_w"].T @ d_fc1_z).reshape(p2.shape)
    d_a2 = np.repeat(np.repeat(d_p2, 2, axis=1), 2, axis=2) * mask2
    d_z2 = d_a2 * (z2 > 0.0).astype(np.float32)
    d_p1 = _conv2d_3x3_backward_input(d_z2, w["cnn_conv2_w"])
    d_a1 = np.repeat(np.repeat(d_p1, 2, axis=1), 2, axis=2) * mask1
    d_z1 = d_a1 * (z1 > 0.0).astype(np.float32)
    d_x0 = _conv2d_3x3_backward_input(d_z1, w["cnn_conv1_w"])
    saliency = np.max(np.abs(d_x0), axis=0)  # (32, 32)

    # Seleccionar los 4 mapas de activacion con mayor energia en Conv1 y Conv2
    c1_energy = np.mean(p1, axis=(1, 2))
    top_c1 = np.argsort(-c1_energy)[:4]
    conv1_maps = [
        {"filter_index": int(idx), "energy": round(float(c1_energy[idx]), 3), "grid": _normalize_map(p1[idx])}
        for idx in top_c1
    ]

    c2_energy = np.mean(p2, axis=(1, 2))
    top_c2 = np.argsort(-c2_energy)[:4]
    conv2_maps = [
        {"filter_index": int(idx), "energy": round(float(c2_energy[idx]), 3), "grid": _normalize_map(p2[idx])}
        for idx in top_c2
    ]

    baseline = _rule_based_color_baseline(img)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Imagen RGB cuantizada a enteros 0..255 (32x32x3) para renderizado nitido en Canvas
    rgb_u8 = np.clip(np.round(img.transpose(1, 2, 0) * 255.0), 0, 255).astype(int).tolist()

    pred_meta = RAEE_CLASSES[pred_idx]
    true_meta = RAEE_CLASSES[cls_idx]

    return {
        "true_class_index": cls_idx,
        "true_cargo_id": true_meta["cargo_id"],
        "true_name": true_meta["name"],
        "predicted_class_index": pred_idx,
        "predicted_cargo_id": pred_meta["cargo_id"],
        "predicted_name": pred_meta["name"],
        "confidence": round(float(probs[pred_idx]), 4),
        "is_correct": pred_idx == cls_idx,
        "hazard_profile": pred_meta,
        "probabilities": [
            {
                "class_index": c["class_index"],
                "cargo_id": c["cargo_id"],
                "name": c["short_name"],
                "full_name": c["name"],
                "probability": round(float(probs[c["class_index"]]), 4),
                "color_hex": c["color_hex"],
            }
            for c in RAEE_CLASSES
        ],
        "rule_baseline": {
            **baseline,
            "is_correct": baseline["predicted_index"] == cls_idx,
        },
        "camera_params": {
            "angle_deg": round(float(angle_deg), 1),
            "noise_level": round(float(noise_level), 3),
            "occlusion": bool(occlusion),
            "resolution": f"{IMG_SIZE}x{IMG_SIZE} RGB",
        },
        "rgb_grid": rgb_u8,
        "saliency_grid": _normalize_map(saliency),
        "conv1_maps": conv1_maps,
        "conv2_maps": conv2_maps,
        "inference_time_ms": elapsed_ms,
    }


# =========================================================================
# 3. EXTRACCION DE ATRIBUTOS E INFERENCIA DE MACHINE LEARNING CLASICO
# =========================================================================

def extract_ml_scene_features(
    start_deg: Tuple[int, int],
    waypoints: List[Dict[str, Any]],
    obstacles: List[ras.PlantObstacle],
    cargo_id: str = "battery_module",
    had_unexpected: bool = False,
    precomputed: Optional[Tuple[List[List[int]], List[List[Tuple[float, float]]]]] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Extrae el vector de 10 atributos fisicos y cinematicos de la celda."""
    if precomputed is not None:
        base_grid, tips = precomputed
    else:
        base_grid, tips = ras.compute_base_cspace(obstacles)

    total_cells = ras.GRID_N * ras.GRID_N
    blocked_cells = sum(sum(row) for row in base_grid)
    blocked_ratio = blocked_cells / float(total_cells)

    s1 = round((start_deg[0] % 360) / ras.STEP_DEG) % ras.GRID_N
    s2 = round((start_deg[1] % 360) / ras.STEP_DEG) % ras.GRID_N
    _, _, curr_x, curr_y = ras.forward_kinematics(s1, s2)

    total_cart_px = 0.0
    total_ang_est = 0.0
    min_goals = 999
    min_clearance = 180.0
    curr_node = (s1, s2)

    for wp in waypoints:
        wx, wy = float(wp["x"]), float(wp["y"])
        total_cart_px += math.hypot(wx - curr_x, wy - curr_y)
        curr_x, curr_y = wx, wy

        _, goals = ras.mark_goals_on_cspace(base_grid, tips, wx, wy)
        min_goals = min(min_goals, len(goals))
        if goals:
            goal_list = tuple(goals)
            total_ang_est += ras.angular_heuristic(curr_node, goal_list)
            # Aproximar siguiente inicio como la postura meta mas cercana
            curr_node = min(goal_list, key=lambda g: ras.angular_heuristic(curr_node, (g,)))
        else:
            total_ang_est += 120.0

        for ob in obstacles:
            cx_ob = min(max(wx, ob.x), ob.x + ob.w)
            cy_ob = min(max(wy, ob.y), ob.y + ob.h)
            min_clearance = min(min_clearance, math.hypot(wx - cx_ob, wy - cy_ob))

    if min_goals == 999:
        min_goals = 0

    cargo_spec = ras.resolve_cargo_spec(cargo_id)
    weight_kg = float(cargo_spec["weight_kg"])
    torque_factor = float(cargo_spec["torque_tax_factor"])

    vec = np.array(
        [
            blocked_ratio,
            min(len(obstacles), 8) / 8.0,
            min(total_ang_est, 260.0) / 260.0,
            min(total_cart_px, 500.0) / 500.0,
            min(min_goals, 25) / 25.0,
            min(min_clearance, 150.0) / 150.0,
            weight_kg / 20.0,
            torque_factor,
            len(waypoints) / 3.0,
            1.0 if had_unexpected else 0.0,
        ],
        dtype=np.float32,
    )

    raw_summary = {
        "blocked_pct": round(blocked_ratio * 100.0, 1),
        "num_obstacles": len(obstacles),
        "angular_heuristic_sum": round(total_ang_est, 1),
        "cartesian_span_px": round(total_cart_px, 1),
        "min_goal_postures": int(min_goals),
        "min_obstacle_clearance_px": round(min_clearance, 1),
        "weight_kg": weight_kg,
        "torque_factor": torque_factor,
        "stages": len(waypoints),
        "had_unexpected": bool(had_unexpected),
    }
    return vec, raw_summary


def _eval_rf_trees(
    x: np.ndarray,
    children_left: np.ndarray,
    children_right: np.ndarray,
    feature: np.ndarray,
    threshold: np.ndarray,
    values: np.ndarray,
) -> float:
    """Evalua un ensamble Random Forest exportado de scikit-learn sobre un vector x."""
    n_trees = children_left.shape[0]
    acc = 0.0
    for t in range(n_trees):
        node = 0
        cl = children_left[t]
        cr = children_right[t]
        ft = feature[t]
        th = threshold[t]
        while cl[node] != cr[node]:
            if x[ft[node]] <= th[node]:
                node = int(cl[node])
            else:
                node = int(cr[node])
        acc += float(values[t, node])
    return acc / float(n_trees)


def infer_ml_audit(
    start_deg: Tuple[int, int],
    waypoints: List[Dict[str, Any]],
    raw_obstacles: Optional[List[Dict[str, Any]]] = None,
    cargo_id: str = "battery_module",
    had_unexpected: bool = False,
    precomputed: Optional[Tuple[List[List[int]], List[List[Tuple[float, float]]]]] = None,
) -> Dict[str, Any]:
    """
    Ejecuta los modelos de Machine Learning Clasico (Random Forest + Regresion Logistica)
    sobre la celda activa para predecir viabilidad operativa SLA y consumo energetico.
    """
    t0 = time.perf_counter()
    w = _load_weights()
    obstacles = ras.parse_obstacles(raw_obstacles)
    base_grid, tips = precomputed if precomputed is not None else ras.compute_base_cspace(obstacles)
    feat_vec, raw_summary = extract_ml_scene_features(
        start_deg=start_deg,
        waypoints=waypoints,
        obstacles=obstacles,
        cargo_id=cargo_id,
        had_unexpected=had_unexpected,
        precomputed=(base_grid, tips),
    )

    # 1. Clasificador Random Forest (probabilidad de operacion segura dentro de SLA <= 900)
    rf_safe_prob = _eval_rf_trees(
        feat_vec,
        w["rf_clf_left"],
        w["rf_clf_right"],
        w["rf_clf_feat"],
        w["rf_clf_thresh"],
        w["rf_clf_prob1"],
    )

    # 2. Clasificador Regresion Logistica (estandarizado con z-score del set de entrenamiento)
    z_feat = (feat_vec - w["ml_scaler_mean"]) / np.maximum(w["ml_scaler_scale"], 1e-6)
    lr_logit = float(np.dot(w["lr_clf_coef"], z_feat) + w["lr_clf_intercept"][0])
    lr_safe_prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, lr_logit))))

    # 3. Regresor Random Forest de Energia Total con Carga
    rf_energy_pred = max(
        0.0,
        _eval_rf_trees(
            feat_vec,
            w["rf_reg_left"],
            w["rf_reg_right"],
            w["rf_reg_feat"],
            w["rf_reg_thresh"],
            w["rf_reg_val"],
        ),
    )

    importances = w["rf_clf_importances"]
    lr_contribs = w["lr_clf_coef"] * z_feat

    feature_breakdown = []
    for i, name in enumerate(ML_FEATURE_NAMES):
        feature_breakdown.append({
            "id": name,
            "label": ML_FEATURE_LABELS_ES[i],
            "normalized_value": round(float(feat_vec[i]), 3),
            "rf_importance": round(float(importances[i]), 4),
            "lr_contribution": round(float(lr_contribs[i]), 3),
        })
    feature_breakdown.sort(key=lambda item: item["rf_importance"], reverse=True)

    risk_prob = 1.0 - rf_safe_prob
    if risk_prob < 0.25:
        risk_badge = "Operacion Segura (Dentro de SLA)"
        risk_level = "low"
    elif risk_prob < 0.58:
        risk_badge = "Precaucion: Concavidad Moderada"
        risk_level = "medium"
    else:
        risk_badge = "Riesgo Alto: Cuello de Botella / Sobrecarga"
        risk_level = "high"

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "rf_safe_probability": round(rf_safe_prob, 4),
        "rf_risk_probability": round(risk_prob, 4),
        "lr_safe_probability": round(lr_safe_prob, 4),
        "lr_logit": round(lr_logit, 3),
        "predicted_total_energy": round(rf_energy_pred, 1),
        "risk_badge": risk_badge,
        "risk_level": risk_level,
        "scene_telemetry": raw_summary,
        "feature_breakdown": feature_breakdown,
        "inference_time_ms": elapsed_ms,
    }


# =========================================================================
# 4. APRENDIZAJE PROFUNDO (MLP 4 CAPAS) EN EL ESPACIO DE CONFIGURACIONES
# =========================================================================

def build_dl_state_vector(
    curr: Tuple[int, int],
    cspace: List[List[int]],
    goal_list: Tuple[Tuple[int, int], ...],
    target_x: float,
    target_y: float,
) -> np.ndarray:
    """
    Construye el vector continuo de 20 entradas para la Red Neuronal Profunda (MLP):
      [0..3]  : sin(theta1), cos(theta1), sin(theta2), cos(theta2)
      [4..8]  : delta toroidal firmada hacia la mejor postura meta (d1, d2) + h_octil
      [9..10] : error cartesiano normalizado (dx, dy) de la pinza al punto objetivo
      [11..18]: 8 sensores locales de libertad de movimiento en las 8 direcciones
      [19]    : densidad de colision en anillo local 5x5 del C-Space
    """
    i1, i2 = curr
    a1 = math.radians(i1 * ras.STEP_DEG)
    a2 = math.radians(i2 * ras.STEP_DEG)

    # Mejor meta segun heuristica octil toroidal
    best_g = min(goal_list, key=lambda g: ras.angular_heuristic(curr, (g,)))
    h_val = ras.angular_heuristic(curr, (best_g,))

    # Diferencia firmada circular en [-36, +36]
    raw_d1 = (best_g[0] - i1 + 36) % 72 - 36
    raw_d2 = (best_g[1] - i2 + 36) % 72 - 36

    _, _, tip_x, tip_y = ras.forward_kinematics(i1, i2)
    dx_norm = (target_x - tip_x) / 200.0
    dy_norm = (target_y - tip_y) / 200.0

    valid_map: Dict[Tuple[int, int], float] = {}
    for n1, n2, _ in ras._valid_neighbors(cspace, i1, i2):
        s1 = (n1 - i1 + 36) % 72 - 36
        s2 = (n2 - i2 + 36) % 72 - 36
        valid_map[(s1, s2)] = 1.0

    neighbor_sensors = [
        valid_map.get((d1, d2), 0.0) for d1, d2, _, _ in DL_ACTIONS
    ]

    # Densidad de obstaculos en vecindad 5x5
    blocked_local = 0
    for r1 in range(-2, 3):
        row = cspace[(i1 + r1) % 72]
        for r2 in range(-2, 3):
            if row[(i2 + r2) % 72] == 1:
                blocked_local += 1
    local_density = blocked_local / 25.0

    return np.array(
        [
            math.sin(a1),
            math.cos(a1),
            math.sin(a2),
            math.cos(a2),
            raw_d1 / 36.0,
            raw_d2 / 36.0,
            (1.0 if raw_d1 > 0 else (-1.0 if raw_d1 < 0 else 0.0)),
            (1.0 if raw_d2 > 0 else (-1.0 if raw_d2 < 0 else 0.0)),
            min(h_val, 110.0) / 110.0,
            max(-1.5, min(1.5, dx_norm)),
            max(-1.5, min(1.5, dy_norm)),
            *neighbor_sensors,
            local_density,
        ],
        dtype=np.float32,
    )


def infer_dl_policy_step(
    curr: Tuple[int, int],
    cspace: List[List[int]],
    goal_list: Tuple[Tuple[int, int], ...],
    target_x: float,
    target_y: float,
    weights: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Ejecuta un paso forward por las 4 capas densas de la Red Profunda (MLP)."""
    w = weights if weights is not None else _load_weights()
    x = build_dl_state_vector(curr, cspace, goal_list, target_x, target_y)

    h1_z = w["dl_fc1_w"] @ x + w["dl_fc1_b"]
    h1 = np.maximum(0.0, h1_z)

    h2_z = w["dl_fc2_w"] @ h1 + w["dl_fc2_b"]
    h2 = np.maximum(0.0, h2_z)

    h3_z = w["dl_fc3_w"] @ h2 + w["dl_fc3_b"]
    h3 = np.maximum(0.0, h3_z)

    logits = w["dl_fc4_w"] @ h3 + w["dl_fc4_b"]  # (8,)

    # Mascara cinematica de seguridad: anular acciones que colisionen
    sensor_mask = x[11:19]  # 1.0 libre, 0.0 bloqueado
    masked_logits = np.where(sensor_mask > 0.5, logits, -1e9)
    max_l = float(np.max(masked_logits))
    if max_l < -1e8:
        probs = np.zeros(8, dtype=np.float32)
        best_action = -1
    else:
        exp_l = np.exp(masked_logits - max_l) * sensor_mask
        denom = float(np.sum(exp_l))
        probs = exp_l / denom if denom > 0 else np.zeros(8, dtype=np.float32)
        best_action = int(np.argmax(probs))

    return {
        "input_vec": x,
        "h1": h1,
        "h2": h2,
        "h3": h3,
        "logits": logits,
        "probs": probs,
        "best_action": best_action,
    }


def solve_stage_with_dl(
    start: Tuple[int, int],
    cspace: List[List[int]],
    goals: Set[Tuple[int, int]],
    tx: float,
    ty: float,
    include_visuals: bool = True,
    allow_hybrid_shield: bool = True,
) -> Dict[str, Any]:
    """
    Ejecuta el controlador de Aprendizaje Profundo (MLP) en el C-Space.
    Avanza mediante inferencia neuronal directa; si detecta una trampa concava
    profunda (ciclo local), activa el escudo hibrido guiado por probabilidades DL.
    """
    s1, s2 = start
    if cspace[s1][s2] == 1:
        return {
            "status": "start_blocked",
            "found": False,
            "reason": "El brazo quedo bloqueado por un obstaculo en su postura actual.",
            "start": [s1, s2],
            "cspace": cspace if include_visuals else [],
            "explored": [],
            "path": [],
            "path_frames": [],
            "end_node": None,
            "nodes_expanded": 0,
            "energy": 0.0,
            "steps": 0,
            "is_optimal": False,
            "within_budget": False,
            "pure_neural": False,
            "neural_steps": 0,
            "shield_steps": 0,
        }

    if not goals:
        return {
            "status": "unreachable_goal",
            "found": False,
            "reason": "Objetivo fuera de alcance o totalmente bloqueado.",
            "start": [s1, s2],
            "cspace": cspace if include_visuals else [],
            "explored": [],
            "path": [],
            "path_frames": [],
            "end_node": None,
            "nodes_expanded": 0,
            "energy": 0.0,
            "steps": 0,
            "is_optimal": False,
            "within_budget": False,
            "pure_neural": False,
            "neural_steps": 0,
            "shield_steps": 0,
        }

    w = _load_weights()
    goal_list = tuple(goals)
    curr = start
    path: List[Tuple[int, int]] = [start]
    explored_order: List[Tuple[int, int]] = [start]
    visited: Set[Tuple[int, int]] = {start}
    max_rollout_steps = 115
    stalled = False
    neural_steps = 0
    shield_steps = 0

    for _ in range(max_rollout_steps):
        if curr in goals:
            break
        step_out = infer_dl_policy_step(curr, cspace, goal_list, tx, ty, weights=w)
        probs = step_out["probs"]
        # Ordenar acciones por probabilidad neuronal descendente evitando estados ya visitados
        ranked_actions = np.argsort(-probs)
        chosen_next: Optional[Tuple[int, int]] = None
        for act_idx in ranked_actions:
            if probs[act_idx] <= 1e-6:
                continue
            d1, d2, _, _ = DL_ACTIONS[int(act_idx)]
            cand = ((curr[0] + d1) % 72, (curr[1] + d2) % 72)
            if cand not in visited:
                chosen_next = cand
                break

        if chosen_next is None:
            stalled = True
            break

        curr = chosen_next
        visited.add(curr)
        path.append(curr)
        explored_order.append(curr)
        neural_steps += 1

    pure_neural = (curr in goals) and (not stalled)

    # Escudo hibrido guiado por politica neuronal si una barrera en L encerro el rollout voraz
    if curr not in goals and allow_hybrid_shield:
        import heapq

        counter = 0
        seed_node = start if len(path) > 24 else curr
        h0 = ras.angular_heuristic(seed_node, goal_list)
        heap: List[Tuple[float, int, Tuple[int, int], float]] = [(h0, counter, seed_node, 0.0)]
        best_g: Dict[Tuple[int, int], float] = {seed_node: 0.0}
        parents: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {seed_node: None}
        closed: Set[Tuple[int, int]] = set()
        found_escape: Optional[Tuple[int, int]] = None

        while heap and len(closed) < (ras.GRID_N * ras.GRID_N):
            _, _, node, g_val = heapq.heappop(heap)
            if node in closed:
                continue
            closed.add(node)
            if node != curr and node != start:
                explored_order.append(node)
            if node in goals:
                found_escape = node
                break

            dl_out = infer_dl_policy_step(node, cspace, goal_list, tx, ty, weights=w)
            probs = dl_out["probs"]
            sensor_mask = dl_out["input_vec"][11:19]
            for act_idx, (d1, d2, step_cost, _) in enumerate(DL_ACTIONS):
                if sensor_mask[act_idx] <= 0.5:
                    continue
                nxt = ((node[0] + d1) % 72, (node[1] + d2) % 72)
                if nxt in closed:
                    continue
                new_g = g_val + step_cost
                if new_g < best_g.get(nxt, float("inf")):
                    best_g[nxt] = new_g
                    parents[nxt] = node
                    # Heuristica hibrida: A* ponderada suavemente por preferencia de la red profunda
                    neural_bonus = -0.35 * float(probs[act_idx])
                    f_score = new_g + ras.angular_heuristic(nxt, goal_list) + neural_bonus
                    counter += 1
                    heapq.heappush(heap, (f_score, counter, nxt, new_g))

        if found_escape is not None:
            escape_tail = ras._reconstruct(parents, found_escape)
            if seed_node == start:
                shield_steps = max(0, len(escape_tail) - 1)
                path = escape_tail
                curr = found_escape
            elif len(escape_tail) > 1:
                shield_steps = len(escape_tail) - 1
                path.extend(escape_tail[1:])
                curr = found_escape

    found = curr in goals
    if not found:
        path = []

    energy = ras._path_energy(path) if path else 0.0
    ref_opt = ras._quick_astar_energy(cspace, start, goals) if found else None
    is_optimal = bool(found and ref_opt is not None and abs(energy - ref_opt) <= 0.05)

    path_frames = []
    if include_visuals and found:
        for i1, i2 in path:
            ex, ey, tip_x, tip_y = ras.forward_kinematics(i1, i2)
            path_frames.append({
                "i1": i1,
                "i2": i2,
                "deg1": i1 * ras.STEP_DEG,
                "deg2": i2 * ras.STEP_DEG,
                "ex": round(ex, 1),
                "ey": round(ey, 1),
                "tx": round(tip_x, 1),
                "ty": round(tip_y, 1),
            })

    nodes_exp = len(explored_order)
    return {
        "status": "solved" if found else "failed",
        "found": found,
        "reason": "" if found else "La politica neuronal no encontro ruta libre hacia el objetivo.",
        "start": [s1, s2],
        "cspace": cspace if include_visuals else [],
        "explored": [list(pt) for pt in explored_order] if include_visuals else [],
        "path": [list(pt) for pt in path],
        "path_frames": path_frames,
        "end_node": list(curr) if found else None,
        "nodes_expanded": nodes_exp,
        "energy": energy,
        "steps": max(0, len(path) - 1),
        "is_optimal": is_optimal,
        "within_budget": found and nodes_exp <= ras.EXPECTED_MAX_EXPANSIONS,
        "pure_neural": pure_neural,
        "neural_steps": neural_steps,
        "shield_steps": shield_steps,
    }


def inspect_dl_network_live(
    start_deg: Tuple[int, int],
    target: Optional[Tuple[float, float]] = None,
    raw_obstacles: Optional[List[Dict[str, Any]]] = None,
    waypoints: Optional[List[Dict[str, Any]]] = None,
    cargo_id: str = "battery_module",
    precomputed: Optional[Tuple[List[List[int]], List[List[Tuple[float, float]]]]] = None,
) -> Dict[str, Any]:
    """
    Devuelve la topologia y activaciones reales capa por capa de la Red Neuronal
    Profunda (20 -> 96 -> 96 -> 48 -> 8) en la postura actual + comparacion
    multi-etapa consistente contra A*.
    """
    t0 = time.perf_counter()
    d1, d2 = ras.validate_start_deg(start_deg)
    obstacles = ras.parse_obstacles(raw_obstacles)
    base_grid, tips = precomputed if precomputed is not None else ras.compute_base_cspace(obstacles)

    valid_wps: Optional[List[Dict[str, Any]]] = None
    if waypoints is not None:
        valid_wps = ras.validate_waypoints(waypoints)
        tx, ty = valid_wps[0]["x"], valid_wps[0]["y"]
    elif target is not None and len(target) >= 2:
        tx = ras._finite_float(target[0], "target[0]")
        ty = ras._finite_float(target[1], "target[1]")
    else:
        raise ValueError("Se requiere 'waypoints' o 'target' para evaluar la Red Profunda.")

    cspace, goals = ras.mark_goals_on_cspace(base_grid, tips, tx, ty)
    start = (
        round((d1 % 360) / ras.STEP_DEG) % ras.GRID_N,
        round((d2 % 360) / ras.STEP_DEG) % ras.GRID_N,
    )

    if not goals or cspace[start[0]][start[1]] == 1:
        return {
            "reachable": False,
            "reason": "Postura inicial en colision o siguiente estacion fuera de alcance.",
        }

    goal_list = tuple(goals)
    step_info = infer_dl_policy_step(start, cspace, goal_list, tx, ty)

    if valid_wps is not None:
        stage_goals = [(cspace, goals)] + [
            ras.mark_goals_on_cspace(base_grid, tips, wp["x"], wp["y"]) for wp in valid_wps[1:]
        ]
        t_dl0 = time.perf_counter()
        dl_seq = ras.solve_arm_sequence(
            algorithm="dl_net",
            start_deg=(d1, d2),
            waypoints=valid_wps,
            precomputed=(base_grid, tips),
            precomputed_stage_goals=stage_goals,
            cargo_id=cargo_id,
            include_visuals=True,
        )
        dl_ms = round((time.perf_counter() - t_dl0) * 1000.0, 2)

        t_as0 = time.perf_counter()
        as_seq = ras.solve_arm_sequence(
            algorithm="astar",
            start_deg=(d1, d2),
            waypoints=valid_wps,
            precomputed=(base_grid, tips),
            precomputed_stage_goals=stage_goals,
            cargo_id=cargo_id,
            include_visuals=False,
        )
        astar_ms = round((time.perf_counter() - t_as0) * 1000.0, 2)

        dl_stages = dl_seq.get("stages", [])
        pure_all = bool(dl_seq["found"] and all(s.get("pure_neural", True) for s in dl_stages))
        n_steps_sum = sum(int(s.get("neural_steps", 0)) for s in dl_stages)
        s_steps_sum = sum(int(s.get("shield_steps", 0)) for s in dl_stages)
        n_st = len(valid_wps)
        scope_label = f"Mision ({n_st} {'etapa' if n_st == 1 else 'etapas'})"

        cmp_payload = {
            "scope_label": scope_label,
            "dl": {
                "found": dl_seq["found"],
                "pure_neural": pure_all,
                "neural_steps": n_steps_sum,
                "shield_steps": s_steps_sum,
                "nodes_expanded": dl_seq["nodes_expanded"],
                "energy": dl_seq["energy"],
                "total_loaded_energy": dl_seq["total_loaded_energy"],
                "steps": dl_seq["steps"],
                "time_ms": dl_ms,
            },
            "astar": {
                "found": as_seq["found"],
                "nodes_expanded": as_seq["nodes_expanded"],
                "energy": as_seq["energy"],
                "total_loaded_energy": as_seq["total_loaded_energy"],
                "steps": as_seq["steps"],
                "time_ms": astar_ms,
            },
        }
    else:
        t_dl0 = time.perf_counter()
        dl_stage = solve_stage_with_dl(start, cspace, goals, tx, ty, include_visuals=False, allow_hybrid_shield=True)
        dl_ms = round((time.perf_counter() - t_dl0) * 1000.0, 2)

        t_as0 = time.perf_counter()
        astar_stage = ras._solve_stage_on_cspace("astar", start, cspace, goals, tx, ty, include_visuals=False)
        astar_ms = round((time.perf_counter() - t_as0) * 1000.0, 2)

        cmp_payload = {
            "scope_label": "Etapa directa",
            "dl": {
                "found": dl_stage["found"],
                "pure_neural": dl_stage["pure_neural"],
                "neural_steps": dl_stage["neural_steps"],
                "shield_steps": dl_stage["shield_steps"],
                "nodes_expanded": dl_stage["nodes_expanded"],
                "energy": dl_stage["energy"],
                "total_loaded_energy": dl_stage["energy"],
                "steps": dl_stage["steps"],
                "time_ms": dl_ms,
            },
            "astar": {
                "found": astar_stage["found"],
                "nodes_expanded": astar_stage["nodes_expanded"],
                "energy": astar_stage["energy"],
                "total_loaded_energy": astar_stage["energy"],
                "steps": astar_stage["steps"],
                "time_ms": astar_ms,
            },
        }

    def _sample_layer(arr: np.ndarray, k: int) -> List[float]:
        idx = np.linspace(0, len(arr) - 1, k, dtype=int)
        sub = arr[idx]
        mx = float(np.max(np.abs(sub))) if float(np.max(np.abs(sub))) > 1e-6 else 1.0
        return [round(float(v / mx), 3) for v in sub]

    probs = step_info["probs"]
    best_act = step_info["best_action"]

    return {
        "reachable": True,
        "architecture": "MLP Profunda 20 -> 96 -> 96 -> 48 -> 8 (ReLU + Softmax Enmascarado)",
        "layers": {
            "input": _sample_layer(step_info["input_vec"], 10),
            "hidden1": _sample_layer(step_info["h1"], 12),
            "hidden2": _sample_layer(step_info["h2"], 12),
            "hidden3": _sample_layer(step_info["h3"], 10),
            "output": [round(float(p), 4) for p in probs],
        },
        "actions": [
            {
                "index": idx,
                "label": DL_ACTIONS[idx][3],
                "d_theta1": DL_ACTIONS[idx][0] * 5,
                "d_theta2": DL_ACTIONS[idx][1] * 5,
                "probability": round(float(probs[idx]), 4),
                "is_selected": idx == best_act,
            }
            for idx in range(8)
        ],
        "comparison": cmp_payload,
        "total_inspect_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_full_ai_pipeline(
    class_index: int = 0,
    angle_deg: float = 30.0,
    noise_level: float = 0.08,
    occlusion: bool = False,
    start_deg: Tuple[int, int] = (170, 15),
    waypoints: Optional[List[Dict[str, Any]]] = None,
    raw_obstacles: Optional[List[Dict[str, Any]]] = None,
    had_unexpected: bool = False,
) -> Dict[str, Any]:
    """
    Orquesta el pipeline completo de IA sobre el Brazo Robotico:
      1) Camara Cenital + CNN 2D clasifica automaticamente el residuo peligroso.
      2) Machine Learning Clasico (RF + Logistica) audita riesgo SLA y predice energia.
      3) Deep Learning (MLP 4 capas) evalua la politica neuronal en el C-Space.
    """
    valid_wps = ras.validate_waypoints(waypoints)
    vision = infer_cnn_vision(
        class_index=class_index,
        angle_deg=angle_deg,
        noise_level=noise_level,
        occlusion=occlusion,
    )
    detected_cargo = vision["predicted_cargo_id"]
    parsed_obs = ras.parse_obstacles(raw_obstacles)
    precomp = ras.compute_base_cspace(parsed_obs)

    ml_audit = infer_ml_audit(
        start_deg=start_deg,
        waypoints=valid_wps,
        raw_obstacles=raw_obstacles,
        cargo_id=detected_cargo,
        had_unexpected=had_unexpected,
        precomputed=precomp,
    )

    dl_live = inspect_dl_network_live(
        start_deg=start_deg,
        raw_obstacles=raw_obstacles,
        waypoints=valid_wps,
        cargo_id=detected_cargo,
        precomputed=precomp,
    )

    return {
        "vision_cnn": vision,
        "ml_audit": ml_audit,
        "dl_controller": dl_live,
        "recommended_cargo_id": detected_cargo,
    }
