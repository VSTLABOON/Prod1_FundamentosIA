"""
train_arm_ai.py
Programa reproducible de entrenamiento y validacion experimental para el
Brazo Robotico Autonomo 3D (Clasificacion y Manejo Seguro de Residuos RAEE).

Entrena desde cero los tres paradigmas solicitados:
  1. Red Neuronal Convolucional 2D (CNN 2D con retropropagacion exacta + Adam):
     Clasificacion visual de residuos peligrosos en banda con ruido optico,
     desviacion cromatica, rotacion de 0 a 360 grados y oclusion parcial.
  2. Aprendizaje Automatico Clasico (scikit-learn): Random Forest y Regresion
     Logistica / Ridge para riesgo operativo (SLA) y prediccion de energia.
  3. Aprendizaje Profundo (Deep MLP 4 capas con retropropagacion + Adam):
     Controlador neuronal en C-Space (20 -> 96 -> 96 -> 48 -> 8) entrenado
     sobre 18,000 estados optimos del espacio toroidal.

Exporta los pesos verificados a models/arm_ai_weights.npz y todas las metricas,
curvas por epoca y matrices de confusion a models/arm_ai_metrics.json.
"""

from __future__ import annotations

import heapq
import json
import math
import os
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import arm_ai_engine as aie
import robot_arm_search as ras

SEED = 42


def set_all_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


class AdamOptimizer:
    """Optimizador estocastico Adam exacto sobre diccionario de tensores NumPy."""

    def __init__(
        self,
        params: Dict[str, np.ndarray],
        lr: float = 0.0025,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
    ) -> None:
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}
        self.v = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}

    def step(self, grads: Dict[str, np.ndarray]) -> None:
        self.t += 1
        b1_corr = 1.0 - self.beta1 ** self.t
        b2_corr = 1.0 - self.beta2 ** self.t
        for k, p in self.params.items():
            g = grads[k].astype(np.float32)
            if self.weight_decay > 0.0 and k.endswith("_w"):
                g = g + self.weight_decay * p
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[k] / b1_corr
            v_hat = self.v[k] / b2_corr
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# =========================================================================
# 1. ENTRENAMIENTO DE RED NEURONAL CONVOLUCIONAL (CNN 2D VECTORIZADA)
# =========================================================================

def _batch_conv2d_fwd(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    x: (B, C_in, H, W), w: (C_out, C_in, 3, 3), b: (C_out,)
    Retorna: out (B, C_out, H, W), windows (B, C_in, H, W, 3, 3)
    """
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
    win = sliding_window_view(padded, (3, 3), axis=(2, 3))
    out = np.einsum("bihwkl,oikl->bohw", win, w, optimize=True) + b[None, :, None, None]
    return out.astype(np.float32), win


def _batch_conv2d_bwd(
    d_out: np.ndarray, win: np.ndarray, w: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retropropagacion exacta de Conv2d 3x3 padding=1 para un lote."""
    dw = np.einsum("bohw,bihwkl->oikl", d_out, win, optimize=True).astype(np.float32)
    db = np.sum(d_out, axis=(0, 2, 3)).astype(np.float32)
    w_flip = w[:, :, ::-1, ::-1].transpose(1, 0, 2, 3)  # (C_in, C_out, 3, 3)
    pad_dout = np.pad(d_out, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
    d_win = sliding_window_view(pad_dout, (3, 3), axis=(2, 3))
    dx = np.einsum("bohwkl,iokl->bihw", d_win, w_flip, optimize=True).astype(np.float32)
    return dx, dw, db


def _batch_maxpool2x2_fwd(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    bsz, c, h, w = x.shape
    xr = x.reshape(bsz, c, h // 2, 2, w // 2, 2)
    out = xr.max(axis=(3, 5))
    mask = (xr == out[:, :, :, None, :, None]).astype(np.float32)
    # Normalizar empates raros para conservar la suma exacta del gradiente
    ties = np.maximum(mask.sum(axis=(3, 5), keepdims=True), 1.0)
    mask = (mask / ties).reshape(bsz, c, h, w)
    return out.astype(np.float32), mask


def _batch_maxpool2x2_bwd(d_out: np.ndarray, mask: np.ndarray) -> np.ndarray:
    up = np.repeat(np.repeat(d_out, 2, axis=2), 2, axis=3)
    return (up * mask).astype(np.float32)


def _softmax_ce_loss_and_grad(logits: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    bsz = len(y)
    picked = np.maximum(probs[np.arange(bsz), y], 1e-12)
    loss = float(-np.mean(np.log(picked)))
    d_logits = probs.copy()
    d_logits[np.arange(bsz), y] -= 1.0
    d_logits /= float(bsz)
    return loss, probs.astype(np.float32), d_logits.astype(np.float32)


def generate_cnn_dataset(n_per_class: int = 1200) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Genera 3,600 imagenes 32x32 RGB con rotacion 360°, ruido optico, tinte y oclusion."""
    rng = np.random.default_rng(SEED)
    images: List[np.ndarray] = []
    labels: List[int] = []
    rule_preds: List[int] = []

    for cls_idx in range(3):
        for i in range(n_per_class):
            angle = float(rng.uniform(0.0, 360.0))
            noise = float(rng.uniform(0.04, 0.26))
            occ = bool(rng.random() < 0.42)
            sx = float(rng.uniform(-3.4, 3.4))
            sy = float(rng.uniform(-3.4, 3.4))
            sc = float(rng.uniform(0.80, 1.18))
            jitter = float(rng.uniform(0.05, 0.16))
            img = aie.render_raee_camera_sample(
                class_index=cls_idx,
                angle_deg=angle,
                noise_level=noise,
                occlusion=occ,
                shift_x=sx,
                shift_y=sy,
                scale=sc,
                seed=int(SEED * 10000 + cls_idx * 2000 + i),
                color_jitter=jitter,
            )
            images.append(img)
            labels.append(cls_idx)
            rule_preds.append(aie._rule_based_color_baseline(img)["predicted_index"])

    X = np.stack(images, axis=0).astype(np.float32)
    y = np.array(labels, dtype=np.int64)
    return X, y, rule_preds


def train_cnn_program() -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    print("[1/3] Generando dataset visual RAEE (3,600 imagenes 32x32 RGB) y entrenando CNN 2D...", flush=True)
    t0 = time.perf_counter()
    X_raw, y, rule_all = generate_cnn_dataset(n_per_class=1200)
    idx_all = np.arange(len(y))
    idx_train, idx_test = train_test_split(idx_all, test_size=0.25, random_state=SEED, stratify=y)

    X_norm = ((X_raw - 0.5) / 0.5).astype(np.float32)
    X_tr, y_tr = X_norm[idx_train], y[idx_train]
    X_te, y_te = X_norm[idx_test], y[idx_test]

    rng = np.random.default_rng(SEED)
    # Inicializacion Kaiming He para capas ReLU
    params: Dict[str, np.ndarray] = {
        "cnn_conv1_w": (rng.normal(0.0, math.sqrt(2.0 / (3 * 9)), size=(8, 3, 3, 3))).astype(np.float32),
        "cnn_conv1_b": np.zeros(8, dtype=np.float32),
        "cnn_conv2_w": (rng.normal(0.0, math.sqrt(2.0 / (8 * 9)), size=(16, 8, 3, 3))).astype(np.float32),
        "cnn_conv2_b": np.zeros(16, dtype=np.float32),
        "cnn_fc1_w": (rng.normal(0.0, math.sqrt(2.0 / 1024), size=(48, 1024))).astype(np.float32),
        "cnn_fc1_b": np.zeros(48, dtype=np.float32),
        "cnn_fc2_w": (rng.normal(0.0, math.sqrt(2.0 / 48), size=(3, 48))).astype(np.float32),
        "cnn_fc2_b": np.zeros(3, dtype=np.float32),
    }

    opt = AdamOptimizer(params, lr=0.0026, weight_decay=1e-4)
    epochs = 20
    batch_size = 96
    n_train = len(y_tr)
    history: List[Dict[str, Any]] = []

    def _eval_cnn(x_eval: np.ndarray, y_eval: np.ndarray) -> Tuple[float, np.ndarray]:
        z1, _ = _batch_conv2d_fwd(x_eval, params["cnn_conv1_w"], params["cnn_conv1_b"])
        p1, _ = _batch_maxpool2x2_fwd(np.maximum(0.0, z1))
        z2, _ = _batch_conv2d_fwd(p1, params["cnn_conv2_w"], params["cnn_conv2_b"])
        p2, _ = _batch_maxpool2x2_fwd(np.maximum(0.0, z2))
        flat = p2.reshape(len(x_eval), -1)
        fc1 = np.maximum(0.0, flat @ params["cnn_fc1_w"].T + params["cnn_fc1_b"])
        logits = fc1 @ params["cnn_fc2_w"].T + params["cnn_fc2_b"]
        loss_v, _, _ = _softmax_ce_loss_and_grad(logits, y_eval)
        return loss_v, np.argmax(logits, axis=1)

    for ep in range(1, epochs + 1):
        perm = rng.permutation(n_train)
        ep_loss = 0.0
        ep_ok = 0
        for i0 in range(0, n_train, batch_size):
            b_idx = perm[i0 : i0 + batch_size]
            bx = X_tr[b_idx]
            by = y_tr[b_idx]
            bsz = len(by)

            # Forward
            z1, win1 = _batch_conv2d_fwd(bx, params["cnn_conv1_w"], params["cnn_conv1_b"])
            a1 = np.maximum(0.0, z1)
            p1, m1 = _batch_maxpool2x2_fwd(a1)

            z2, win2 = _batch_conv2d_fwd(p1, params["cnn_conv2_w"], params["cnn_conv2_b"])
            a2 = np.maximum(0.0, z2)
            p2, m2 = _batch_maxpool2x2_fwd(a2)

            flat = p2.reshape(bsz, -1)
            fc1_z = flat @ params["cnn_fc1_w"].T + params["cnn_fc1_b"]
            fc1_a = np.maximum(0.0, fc1_z)
            # Dropout 15%
            drop_mask = (rng.random(fc1_a.shape) >= 0.15).astype(np.float32) / 0.85
            fc1_d = fc1_a * drop_mask

            logits = fc1_d @ params["cnn_fc2_w"].T + params["cnn_fc2_b"]
            loss_b, probs_b, d_logits = _softmax_ce_loss_and_grad(logits, by)

            ep_loss += loss_b * bsz
            ep_ok += int(np.sum(np.argmax(probs_b, axis=1) == by))

            # Backward exacto
            d_fc2_w = d_logits.T @ fc1_d
            d_fc2_b = np.sum(d_logits, axis=0)
            d_fc1_d = d_logits @ params["cnn_fc2_w"]
            d_fc1_z = d_fc1_d * drop_mask * (fc1_z > 0.0).astype(np.float32)

            d_fc1_w = d_fc1_z.T @ flat
            d_fc1_b = np.sum(d_fc1_z, axis=0)
            d_p2 = (d_fc1_z @ params["cnn_fc1_w"]).reshape(p2.shape)

            d_a2 = _batch_maxpool2x2_bwd(d_p2, m2)
            d_z2 = d_a2 * (z2 > 0.0).astype(np.float32)
            d_p1, d_c2_w, d_c2_b = _batch_conv2d_bwd(d_z2, win2, params["cnn_conv2_w"])

            d_a1 = _batch_maxpool2x2_bwd(d_p1, m1)
            d_z1 = d_a1 * (z1 > 0.0).astype(np.float32)
            _, d_c1_w, d_c1_b = _batch_conv2d_bwd(d_z1, win1, params["cnn_conv1_w"])

            opt.step({
                "cnn_conv1_w": d_c1_w,
                "cnn_conv1_b": d_c1_b,
                "cnn_conv2_w": d_c2_w,
                "cnn_conv2_b": d_c2_b,
                "cnn_fc1_w": d_fc1_w,
                "cnn_fc1_b": d_fc1_b,
                "cnn_fc2_w": d_fc2_w,
                "cnn_fc2_b": d_fc2_b,
            })

        val_loss, val_preds = _eval_cnn(X_te, y_te)
        val_acc = float(accuracy_score(y_te, val_preds))
        history.append({
            "epoch": ep,
            "train_loss": round(ep_loss / n_train, 4),
            "train_acc": round(ep_ok / n_train, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
        })
        if ep in (1, 5, 10, 15, epochs):
            print(f"      Epoca CNN {ep:02d}/{epochs} -> train_acc={ep_ok/n_train*100:.1f}% | val_acc={val_acc*100:.2f}% | val_loss={val_loss:.4f}", flush=True)

    _, cnn_preds = _eval_cnn(X_te, y_te)
    rule_test_preds = np.array([rule_all[i] for i in idx_test], dtype=np.int64)
    rule_acc = float(accuracy_score(y_te, rule_test_preds))

    cnn_acc = float(accuracy_score(y_te, cnn_preds))
    cnn_f1 = float(f1_score(y_te, cnn_preds, average="macro"))
    cnn_prec = float(precision_score(y_te, cnn_preds, average="macro"))
    cnn_rec = float(recall_score(y_te, cnn_preds, average="macro"))
    cm = confusion_matrix(y_te, cnn_preds).tolist()
    rule_cm = confusion_matrix(y_te, rule_test_preds).tolist()

    elapsed_s = round(time.perf_counter() - t0, 2)
    print(
        f"      [OK] CNN Test Accuracy: {cnn_acc * 100:.2f}% | F1 Macro: {cnn_f1 * 100:.2f}% | "
        f"Reglas Color Baseline: {rule_acc * 100:.2f}% ({elapsed_s}s)",
        flush=True,
    )

    metrics = {
        "dataset_total": int(len(y)),
        "train_samples": int(len(idx_train)),
        "test_samples": int(len(idx_test)),
        "image_shape": [3, 32, 32],
        "architecture": "Conv2d(3->8, 3x3)+ReLU+MaxPool -> Conv2d(8->16, 3x3)+ReLU+MaxPool -> Linear(1024->48)+ReLU -> Linear(48->3)",
        "epochs": epochs,
        "training_time_sec": elapsed_s,
        "test_accuracy": round(cnn_acc, 4),
        "test_precision_macro": round(cnn_prec, 4),
        "test_recall_macro": round(cnn_rec, 4),
        "test_f1_macro": round(cnn_f1, 4),
        "rule_baseline_accuracy": round(rule_acc, 4),
        "confusion_matrix": cm,
        "rule_confusion_matrix": rule_cm,
        "class_names": [c["short_name"] for c in aie.RAEE_CLASSES],
        "history": history,
    }
    return params, metrics


# =========================================================================
# 2. ENTRENAMIENTO DE MACHINE LEARNING CLASICO (SCIKIT-LEARN)
# =========================================================================

def _random_reachable_point(rng: np.random.Generator) -> Tuple[float, float]:
    r = float(rng.uniform(48.0, 162.0))
    ang = float(rng.uniform(0.0, 2.0 * math.pi))
    x = float(np.clip(ras.BASE_X + r * math.cos(ang), 40.0, 400.0))
    y = float(np.clip(ras.BASE_Y - r * math.sin(ang), 40.0, 345.0))
    return round(x, 1), round(y, 1)


def _random_obstacles(rng: np.random.Generator, count: int) -> List[Dict[str, Any]]:
    kinds = ("car_body", "pillar", "press", "conveyor")
    obs: List[Dict[str, Any]] = []
    attempts = 0
    while len(obs) < count and attempts < 40:
        attempts += 1
        w = float(rng.uniform(26.0, 72.0))
        h = float(rng.uniform(26.0, 68.0))
        x = float(rng.uniform(42.0, 395.0 - w))
        y = float(rng.uniform(42.0, 340.0 - h))
        cx, cy = x + w * 0.5, y + h * 0.5
        if math.hypot(cx - ras.BASE_X, cy - ras.BASE_Y) < 58.0:
            continue
        obs.append({
            "id": f"sim_obs_{len(obs)}",
            "label": f"Obstaculo {len(obs) + 1}",
            "kind": kinds[len(obs) % len(kinds)],
            "x": round(x, 1),
            "y": round(y, 1),
            "w": round(w, 1),
            "h": round(h, 1),
        })
    return obs


def _export_rf_arrays(rf_model: Any, is_classifier: bool) -> Dict[str, np.ndarray]:
    trees = rf_model.estimators_
    max_nodes = max(est.tree_.node_count for est in trees)
    n_trees = len(trees)

    left = np.zeros((n_trees, max_nodes), dtype=np.int32)
    right = np.zeros((n_trees, max_nodes), dtype=np.int32)
    feat = np.zeros((n_trees, max_nodes), dtype=np.int32)
    thresh = np.zeros((n_trees, max_nodes), dtype=np.float32)
    vals = np.zeros((n_trees, max_nodes), dtype=np.float32)

    for t_idx, est in enumerate(trees):
        tr = est.tree_
        nc = tr.node_count
        left[t_idx, :nc] = tr.children_left
        right[t_idx, :nc] = tr.children_right
        feat[t_idx, :nc] = np.maximum(tr.feature, 0)
        thresh[t_idx, :nc] = tr.threshold.astype(np.float32)
        if is_classifier:
            raw_v = tr.value[:nc, 0, :]
            sums = np.maximum(raw_v.sum(axis=1), 1e-9)
            vals[t_idx, :nc] = (raw_v[:, 1] / sums).astype(np.float32)
        else:
            vals[t_idx, :nc] = tr.value[:nc, 0, 0].astype(np.float32)

    return {"left": left, "right": right, "feat": feat, "thresh": thresh, "vals": vals}


def train_ml_program() -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    print("[2/3] Simulando 900 misiones fisicas en C-Space y entrenando modelos ML (scikit-learn)...", flush=True)
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED + 7)
    cargo_ids = ("battery_module", "door_panel", "ecu_sensor")

    X_list: List[np.ndarray] = []
    y_safe_list: List[int] = []
    y_energy_list: List[float] = []
    valid_energy_mask: List[bool] = []

    preset_tasks = list(ras.TASK_PRESETS.values())
    total_target = 900

    for idx in range(total_target):
        cargo_id = cargo_ids[idx % 3]
        if idx < 240:
            base_t = preset_tasks[idx % len(preset_tasks)]
            s_deg = (
                int((base_t["start_deg"][0] + rng.integers(-25, 26)) % 360),
                int((base_t["start_deg"][1] + rng.integers(-35, 36)) % 360),
            )
            raw_obs = [dict(vars(o)) for o in base_t["obstacles"]]
            for ob in raw_obs:
                ob["x"] = float(np.clip(ob["x"] + rng.uniform(-14.0, 14.0), 30.0, 380.0))
                ob["y"] = float(np.clip(ob["y"] + rng.uniform(-14.0, 14.0), 30.0, 330.0))
            had_unexp = bool(rng.random() < 0.45)
            if had_unexp:
                unexp = dict(base_t["unexpected"])
                unexp["x"] = float(np.clip(unexp["x"] + rng.uniform(-15.0, 15.0), 40.0, 360.0))
                unexp["y"] = float(np.clip(unexp["y"] + rng.uniform(-15.0, 15.0), 40.0, 320.0))
                raw_obs.append(unexp)
            wps = [
                {
                    **w,
                    "x": float(np.clip(w["x"] + rng.uniform(-10.0, 10.0), 45.0, 395.0)),
                    "y": float(np.clip(w["y"] + rng.uniform(-10.0, 10.0), 45.0, 340.0)),
                }
                for w in base_t["waypoints"]
            ]
        else:
            n_stages = int(rng.choice([2, 2, 3]))
            n_obs = int(rng.integers(2, 5))
            had_unexp = bool(rng.random() < 0.35)
            raw_obs = _random_obstacles(rng, n_obs + (1 if had_unexp else 0))
            s_deg = (int(rng.integers(0, 72) * 5), int(rng.integers(0, 72) * 5))
            wps = []
            for st in range(n_stages):
                px, py = _random_reachable_point(rng)
                act = "pick" if st == 0 else ("place" if st == n_stages - 1 else "weld")
                wps.append({"id": f"wp_{st}", "label": f"Estacion {st + 1}", "action": act, "x": px, "y": py})

        parsed_obs = ras.parse_obstacles(raw_obs)
        base_grid, tips = ras.compute_base_cspace(parsed_obs)
        stage_goals = [ras.mark_goals_on_cspace(base_grid, tips, w["x"], w["y"]) for w in wps]
        feat_vec, _ = aie.extract_ml_scene_features(
            start_deg=s_deg,
            waypoints=wps,
            obstacles=parsed_obs,
            cargo_id=cargo_id,
            had_unexpected=had_unexp,
            precomputed=(base_grid, tips),
        )
        seq_res = ras.solve_arm_sequence(
            algorithm="astar",
            start_deg=s_deg,
            waypoints=wps,
            precomputed=(base_grid, tips),
            precomputed_stage_goals=stage_goals,
            cargo_id=cargo_id,
            include_visuals=False,
        )

        is_safe = 1 if (seq_res["found"] and seq_res["within_budget"]) else 0
        X_list.append(feat_vec)
        y_safe_list.append(is_safe)
        y_energy_list.append(float(seq_res["total_loaded_energy"]))
        valid_energy_mask.append(bool(seq_res["found"]))

    X = np.stack(X_list, axis=0)
    y_safe = np.array(y_safe_list, dtype=np.int64)
    y_energy = np.array(y_energy_list, dtype=np.float32)
    solved_mask = np.array(valid_energy_mask, dtype=bool)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y_safe, test_size=0.25, random_state=SEED, stratify=y_safe)

    rf_clf = RandomForestClassifier(n_estimators=40, max_depth=8, min_samples_leaf=3, random_state=SEED)
    rf_clf.fit(X_tr, y_tr)
    rf_probs = rf_clf.predict_proba(X_te)[:, 1]
    rf_preds = (rf_probs >= 0.5).astype(np.int64)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    lr_clf = LogisticRegression(max_iter=500, random_state=SEED)
    lr_clf.fit(X_tr_s, y_tr)
    lr_probs = lr_clf.predict_proba(X_te_s)[:, 1]
    lr_preds = (lr_probs >= 0.5).astype(np.int64)

    X_sol = X[solved_mask]
    y_sol = y_energy[solved_mask]
    Xe_tr, Xe_te, ye_tr, ye_te = train_test_split(X_sol, y_sol, test_size=0.25, random_state=SEED)

    rf_reg = RandomForestRegressor(n_estimators=40, max_depth=9, min_samples_leaf=2, random_state=SEED)
    rf_reg.fit(Xe_tr, ye_tr)
    rf_e_pred = rf_reg.predict(Xe_te)

    ridge_reg = Ridge(alpha=1.0)
    ridge_reg.fit(Xe_tr, ye_tr)
    ridge_e_pred = ridge_reg.predict(Xe_te)

    clf_trees = _export_rf_arrays(rf_clf, is_classifier=True)
    reg_trees = _export_rf_arrays(rf_reg, is_classifier=False)

    rf_acc = float(accuracy_score(y_te, rf_preds))
    rf_f1 = float(f1_score(y_te, rf_preds))
    rf_auc = float(roc_auc_score(y_te, rf_probs))
    lr_acc = float(accuracy_score(y_te, lr_preds))
    lr_f1 = float(f1_score(y_te, lr_preds))
    lr_auc = float(roc_auc_score(y_te, lr_probs))

    rf_mae = float(mean_absolute_error(ye_te, rf_e_pred))
    rf_rmse = float(math.sqrt(mean_squared_error(ye_te, rf_e_pred)))
    rf_r2 = float(r2_score(ye_te, rf_e_pred))
    ridge_mae = float(mean_absolute_error(ye_te, ridge_e_pred))
    ridge_r2 = float(r2_score(ye_te, ridge_e_pred))

    elapsed_s = round(time.perf_counter() - t0, 2)
    print(
        f"      [OK] RF Clasificador Acc: {rf_acc * 100:.2f}% (AUC {rf_auc:.3f}) vs Logistica: {lr_acc * 100:.2f}% | "
        f"RF Energia R2: {rf_r2:.3f}, MAE: {rf_mae:.2f} ({elapsed_s}s)",
        flush=True,
    )

    weights = {
        "rf_clf_left": clf_trees["left"],
        "rf_clf_right": clf_trees["right"],
        "rf_clf_feat": clf_trees["feat"],
        "rf_clf_thresh": clf_trees["thresh"],
        "rf_clf_prob1": clf_trees["vals"],
        "rf_clf_importances": rf_clf.feature_importances_.astype(np.float32),
        "ml_scaler_mean": scaler.mean_.astype(np.float32),
        "ml_scaler_scale": scaler.scale_.astype(np.float32),
        "lr_clf_coef": lr_clf.coef_[0].astype(np.float32),
        "lr_clf_intercept": lr_clf.intercept_.astype(np.float32),
        "rf_reg_left": reg_trees["left"],
        "rf_reg_right": reg_trees["right"],
        "rf_reg_feat": reg_trees["feat"],
        "rf_reg_thresh": reg_trees["thresh"],
        "rf_reg_val": reg_trees["vals"],
    }

    importances_list = [
        {
            "feature": aie.ML_FEATURE_NAMES[i],
            "label": aie.ML_FEATURE_LABELS_ES[i],
            "importance": round(float(rf_clf.feature_importances_[i]), 4),
            "lr_weight": round(float(lr_clf.coef_[0][i]), 4),
        }
        for i in range(len(aie.ML_FEATURE_NAMES))
    ]
    importances_list.sort(key=lambda d: d["importance"], reverse=True)

    metrics = {
        "dataset_total": int(total_target),
        "safe_positive_rate": round(float(np.mean(y_safe)), 4),
        "solved_missions_for_energy": int(np.sum(solved_mask)),
        "training_time_sec": elapsed_s,
        "random_forest_classifier": {
            "n_estimators": 40,
            "max_depth": 8,
            "accuracy": round(rf_acc, 4),
            "precision": round(float(precision_score(y_te, rf_preds)), 4),
            "recall": round(float(recall_score(y_te, rf_preds)), 4),
            "f1": round(rf_f1, 4),
            "roc_auc": round(rf_auc, 4),
            "confusion_matrix": confusion_matrix(y_te, rf_preds).tolist(),
        },
        "logistic_regression_classifier": {
            "accuracy": round(lr_acc, 4),
            "f1": round(lr_f1, 4),
            "roc_auc": round(lr_auc, 4),
            "confusion_matrix": confusion_matrix(y_te, lr_preds).tolist(),
        },
        "random_forest_energy_regressor": {
            "mae": round(rf_mae, 2),
            "rmse": round(rf_rmse, 2),
            "r2": round(rf_r2, 4),
        },
        "ridge_energy_baseline": {
            "mae": round(ridge_mae, 2),
            "r2": round(ridge_r2, 4),
        },
        "feature_importances": importances_list,
    }
    return weights, metrics


# =========================================================================
# 3. ENTRENAMIENTO DE DEEP LEARNING (MLP PROFUNDA 4 CAPAS)
# =========================================================================

def _step_to_action_index(curr: Tuple[int, int], nxt: Tuple[int, int]) -> int:
    d1 = (nxt[0] - curr[0] + 36) % 72 - 36
    d2 = (nxt[1] - curr[1] + 36) % 72 - 36
    for idx, (a1, a2, _, _) in enumerate(aie.DL_ACTIONS):
        if d1 == a1 and d2 == a2:
            return idx
    raise ValueError(f"Transicion invalida en C-Space: {curr} -> {nxt}")


def _extract_optimal_policy_field(
    cspace: List[List[int]],
    goals: set[Tuple[int, int]],
) -> Dict[Tuple[int, int], Tuple[int, int]]:
    heap: List[Tuple[float, int, Tuple[int, int]]] = []
    best_cost: Dict[Tuple[int, int], float] = {}
    next_hop: Dict[Tuple[int, int], Tuple[int, int]] = {}
    counter = 0

    for g in sorted(goals):
        best_cost[g] = 0.0
        heapq.heappush(heap, (0.0, counter, g))
        counter += 1

    closed: set[Tuple[int, int]] = set()
    while heap:
        cost_u, _, u = heapq.heappop(heap)
        if u in closed:
            continue
        closed.add(u)
        for v1, v2, step_e in ras._valid_neighbors(cspace, u[0], u[1]):
            v = (v1, v2)
            if v in closed or v in goals:
                continue
            cand_cost = cost_u + step_e
            if cand_cost < best_cost.get(v, float("inf")) - 1e-9:
                best_cost[v] = cand_cost
                next_hop[v] = u
                heapq.heappush(heap, (cand_cost, counter, v))
                counter += 1
    return next_hop


def collect_expert_astar_demonstrations(target_transitions: int = 18000) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED + 99)
    X_rows: List[np.ndarray] = []
    y_rows: List[int] = []

    canonical_scenes: List[Tuple[List[Dict[str, Any]], List[Tuple[float, float]]]] = []
    for sc in ras.PRESET_SCENARIOS.values():
        canonical_scenes.append(([vars(o) for o in sc["obstacles"]], [sc["target"]]))
    for tk in ras.TASK_PRESETS.values():
        base_obs = [vars(o) for o in tk["obstacles"]]
        pts = [(w["x"], w["y"]) for w in tk["waypoints"]]
        canonical_scenes.append((base_obs, pts))
        canonical_scenes.append((base_obs + [tk["unexpected"]], pts))

    def _harvest_scene(raw_obs: List[Dict[str, Any]], targets: List[Tuple[float, float]], sample_per_target: int) -> None:
        obs = ras.parse_obstacles(raw_obs)
        base_grid, tips = ras.compute_base_cspace(obs)
        for tx, ty in targets:
            cspace, goals = ras.mark_goals_on_cspace(base_grid, tips, tx, ty)
            if not goals:
                continue
            policy_map = _extract_optimal_policy_field(cspace, goals)
            states = list(policy_map.keys())
            if not states:
                continue
            goal_list = tuple(goals)
            chosen_idx = rng.choice(len(states), size=min(sample_per_target, len(states)), replace=False)
            for idx_s in chosen_idx:
                curr = states[int(idx_s)]
                nxt = policy_map[curr]
                X_rows.append(aie.build_dl_state_vector(curr, cspace, goal_list, tx, ty))
                y_rows.append(_step_to_action_index(curr, nxt))
                if len(y_rows) >= target_transitions:
                    return

    for raw_obs, targets in canonical_scenes:
        _harvest_scene(raw_obs, targets, sample_per_target=480)
        if len(y_rows) >= target_transitions:
            break

    while len(y_rows) < target_transitions:
        raw_obs = _random_obstacles(rng, int(rng.integers(2, 5)))
        tx, ty = _random_reachable_point(rng)
        _harvest_scene(raw_obs, [(tx, ty)], sample_per_target=360)

    return np.stack(X_rows[:target_transitions], axis=0).astype(np.float32), np.array(y_rows[:target_transitions], dtype=np.int64)


def train_dl_program() -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    print("[3/3] Recolectando 18,000 transiciones optimas A* y entrenando Red Profunda MLP (20->96->96->48->8)...", flush=True)
    t0 = time.perf_counter()
    X, y = collect_expert_astar_demonstrations(target_transitions=18000)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED, stratify=y)

    rng = np.random.default_rng(SEED + 19)
    params: Dict[str, np.ndarray] = {
        "dl_fc1_w": rng.normal(0.0, math.sqrt(2.0 / 20), size=(96, 20)).astype(np.float32),
        "dl_fc1_b": np.zeros(96, dtype=np.float32),
        "dl_fc2_w": rng.normal(0.0, math.sqrt(2.0 / 96), size=(96, 96)).astype(np.float32),
        "dl_fc2_b": np.zeros(96, dtype=np.float32),
        "dl_fc3_w": rng.normal(0.0, math.sqrt(2.0 / 96), size=(48, 96)).astype(np.float32),
        "dl_fc3_b": np.zeros(48, dtype=np.float32),
        "dl_fc4_w": rng.normal(0.0, math.sqrt(2.0 / 48), size=(8, 48)).astype(np.float32),
        "dl_fc4_b": np.zeros(8, dtype=np.float32),
    }

    opt = AdamOptimizer(params, lr=0.0028, weight_decay=1e-5)
    epochs = 28
    batch_size = 128
    n_tr = len(y_tr)
    history: List[Dict[str, Any]] = []

    def _eval_mlp(x_eval: np.ndarray, y_eval: np.ndarray) -> Tuple[float, np.ndarray]:
        h1 = np.maximum(0.0, x_eval @ params["dl_fc1_w"].T + params["dl_fc1_b"])
        h2 = np.maximum(0.0, h1 @ params["dl_fc2_w"].T + params["dl_fc2_b"])
        h3 = np.maximum(0.0, h2 @ params["dl_fc3_w"].T + params["dl_fc3_b"])
        logits = h3 @ params["dl_fc4_w"].T + params["dl_fc4_b"]
        loss_v, _, _ = _softmax_ce_loss_and_grad(logits, y_eval)
        return loss_v, logits

    for ep in range(1, epochs + 1):
        perm = rng.permutation(n_tr)
        tot_loss = 0.0
        tot_ok = 0
        for i0 in range(0, n_tr, batch_size):
            b_idx = perm[i0 : i0 + batch_size]
            bx = X_tr[b_idx]
            by = y_tr[b_idx]
            bsz = len(by)

            z1 = bx @ params["dl_fc1_w"].T + params["dl_fc1_b"]
            h1 = np.maximum(0.0, z1)
            z2 = h1 @ params["dl_fc2_w"].T + params["dl_fc2_b"]
            h2 = np.maximum(0.0, z2)
            drop2 = (rng.random(h2.shape) >= 0.10).astype(np.float32) / 0.90
            h2d = h2 * drop2
            z3 = h2d @ params["dl_fc3_w"].T + params["dl_fc3_b"]
            h3 = np.maximum(0.0, z3)
            logits = h3 @ params["dl_fc4_w"].T + params["dl_fc4_b"]

            loss_b, probs_b, d_logits = _softmax_ce_loss_and_grad(logits, by)
            tot_loss += loss_b * bsz
            tot_ok += int(np.sum(np.argmax(probs_b, axis=1) == by))

            d_fc4_w = d_logits.T @ h3
            d_fc4_b = np.sum(d_logits, axis=0)
            d_h3 = d_logits @ params["dl_fc4_w"]
            d_z3 = d_h3 * (z3 > 0.0).astype(np.float32)

            d_fc3_w = d_z3.T @ h2d
            d_fc3_b = np.sum(d_z3, axis=0)
            d_h2d = d_z3 @ params["dl_fc3_w"]
            d_z2 = d_h2d * drop2 * (z2 > 0.0).astype(np.float32)

            d_fc2_w = d_z2.T @ h1
            d_fc2_b = np.sum(d_z2, axis=0)
            d_h1 = d_z2 @ params["dl_fc2_w"]
            d_z1 = d_h1 * (z1 > 0.0).astype(np.float32)

            d_fc1_w = d_z1.T @ bx
            d_fc1_b = np.sum(d_z1, axis=0)

            opt.step({
                "dl_fc1_w": d_fc1_w,
                "dl_fc1_b": d_fc1_b,
                "dl_fc2_w": d_fc2_w,
                "dl_fc2_b": d_fc2_b,
                "dl_fc3_w": d_fc3_w,
                "dl_fc3_b": d_fc3_b,
                "dl_fc4_w": d_fc4_w,
                "dl_fc4_b": d_fc4_b,
            })

        v_loss, v_logits = _eval_mlp(X_te, y_te)
        v_pred = np.argmax(v_logits, axis=1)
        v_acc = float(accuracy_score(y_te, v_pred))
        top2 = np.argsort(-v_logits, axis=1)[:, :2]
        v_top2 = float(np.mean([y_te[i] in top2[i] for i in range(len(y_te))]))

        history.append({
            "epoch": ep,
            "train_loss": round(tot_loss / n_tr, 4),
            "train_acc": round(tot_ok / n_tr, 4),
            "val_loss": round(v_loss, 4),
            "val_acc": round(v_acc, 4),
            "val_top2_acc": round(v_top2, 4),
        })

    _, final_logits = _eval_mlp(X_te, y_te)
    preds = np.argmax(final_logits, axis=1)
    top2_idx = np.argsort(-final_logits, axis=1)[:, :2]
    val_acc = float(accuracy_score(y_te, preds))
    val_top2 = float(np.mean([y_te[i] in top2_idx[i] for i in range(len(y_te))]))
    val_f1 = float(f1_score(y_te, preds, average="macro"))

    elapsed_s = round(time.perf_counter() - t0, 2)
    print(
        f"      [OK] MLP Profunda Top-1 Acc: {val_acc * 100:.2f}% | Top-2 Acc: {val_top2 * 100:.2f}% | "
        f"F1 Macro: {val_f1 * 100:.2f}% ({elapsed_s}s)",
        flush=True,
    )

    metrics = {
        "dataset_transitions": int(len(y)),
        "train_transitions": int(len(y_tr)),
        "test_transitions": int(len(y_te)),
        "architecture": "MLP Profunda 20 -> 96 (ReLU) -> 96 (ReLU+Dropout) -> 48 (ReLU) -> 8 Acciones",
        "epochs": epochs,
        "training_time_sec": elapsed_s,
        "test_top1_accuracy": round(val_acc, 4),
        "test_top2_accuracy": round(val_top2, 4),
        "test_f1_macro": round(val_f1, 4),
        "confusion_matrix": confusion_matrix(y_te, preds).tolist(),
        "action_labels": [a[3] for a in aie.DL_ACTIONS],
        "history": history,
    }
    return params, metrics


def benchmark_dl_rollouts() -> List[Dict[str, Any]]:
    rollout_rows: List[Dict[str, Any]] = []
    for tid, task in ras.TASK_PRESETS.items():
        obs = [vars(o) for o in task["obstacles"]]
        parsed_obs = ras.parse_obstacles(obs)
        base_grid, tips = ras.compute_base_cspace(parsed_obs)

        astar_seq = ras.solve_arm_sequence(
            "astar", task["start_deg"], task["waypoints"], precomputed=(base_grid, tips), cargo_id=task["default_cargo"], include_visuals=False
        )

        curr_pure = (
            round((task["start_deg"][0] % 360) / 5) % 72,
            round((task["start_deg"][1] % 360) / 5) % 72,
        )
        curr_hyb = curr_pure
        pure_ok = True
        pure_exp = 0
        pure_energy = 0.0

        hyb_ok = True
        hyb_exp = 0
        hyb_energy = 0.0
        hyb_steps = 0
        neural_steps_sum = 0
        shield_steps_sum = 0

        t_dl0 = time.perf_counter()
        for wp in task["waypoints"]:
            cspace, goals = ras.mark_goals_on_cspace(base_grid, tips, wp["x"], wp["y"])
            if pure_ok:
                r_pure = aie.solve_stage_with_dl(curr_pure, cspace, goals, wp["x"], wp["y"], include_visuals=False, allow_hybrid_shield=False)
                pure_exp += r_pure["nodes_expanded"]
                pure_energy += r_pure["energy"]
                if r_pure["found"]:
                    curr_pure = tuple(r_pure["end_node"])
                else:
                    pure_ok = False

            if hyb_ok:
                r_hyb = aie.solve_stage_with_dl(curr_hyb, cspace, goals, wp["x"], wp["y"], include_visuals=False, allow_hybrid_shield=True)
                hyb_exp += r_hyb["nodes_expanded"]
                hyb_energy += r_hyb["energy"]
                hyb_steps += r_hyb["steps"]
                neural_steps_sum += r_hyb["neural_steps"]
                shield_steps_sum += r_hyb["shield_steps"]
                if r_hyb["found"]:
                    curr_hyb = tuple(r_hyb["end_node"])
                else:
                    hyb_ok = False
        dl_ms = round((time.perf_counter() - t_dl0) * 1000.0, 2)

        rollout_rows.append({
            "task_id": tid,
            "task_name": task["name"],
            "astar_nodes": astar_seq["nodes_expanded"],
            "astar_base_energy": astar_seq["energy"],
            "astar_time_ms": astar_seq["execution_time_ms"],
            "dl_pure_found": pure_ok,
            "dl_pure_nodes": pure_exp,
            "dl_pure_base_energy": round(pure_energy, 1),
            "dl_hybrid_found": hyb_ok,
            "dl_hybrid_nodes": hyb_exp,
            "dl_hybrid_base_energy": round(hyb_energy, 1),
            "dl_hybrid_steps": hyb_steps,
            "dl_neural_steps": neural_steps_sum,
            "dl_shield_steps": shield_steps_sum,
            "dl_time_ms": dl_ms,
        })
    return rollout_rows


def main() -> None:
    set_all_seeds(SEED)
    os.makedirs(aie.MODELS_DIR, exist_ok=True)

    cnn_w, cnn_m = train_cnn_program()
    ml_w, ml_m = train_ml_program()
    dl_w, dl_m = train_dl_program()

    all_weights = {**cnn_w, **ml_w, **dl_w}
    np.savez_compressed(aie.WEIGHTS_PATH, **all_weights)
    aie.reload_ai_artifacts()

    print("[Verificacion] Evaluando el controlador DL integrado sobre las tareas multi-etapa...", flush=True)
    dl_rollouts = benchmark_dl_rollouts()
    dl_m["task_rollout_benchmarks"] = dl_rollouts

    smoke = aie.run_full_ai_pipeline(class_index=0, angle_deg=35.0, noise_level=0.09, occlusion=False)
    assert smoke["vision_cnn"]["predicted_cargo_id"] == "battery_module", "Fallo humo CNN clase 0"

    full_metrics = {
        "trained": True,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "social_problem": {
            "title": "Clasificacion y Confinamiento Autonomo sin Contacto de Residuos Peligrosos y Electronicos (RAEE)",
            "location": "Zona Metropolitana de Puebla, Mexico",
            "classes": list(aie.RAEE_CLASSES),
        },
        "cnn": cnn_m,
        "ml": ml_m,
        "dl": dl_m,
    }

    with open(aie.METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(full_metrics, fh, indent=2, ensure_ascii=False)

    size_kb = round(os.path.getsize(aie.WEIGHTS_PATH) / 1024.0, 1)
    print(f"\n[OK] Artefactos guardados en {aie.WEIGHTS_PATH} ({size_kb} KB) y {aie.METRICS_PATH}", flush=True)
    for r in dl_rollouts:
        print(
            f"  - {r['task_name']:<22} | A* exp={r['astar_nodes']:>4} E={r['astar_base_energy']:>5.1f} | "
            f"DL Puro ok={str(r['dl_pure_found']):<5} exp={r['dl_pure_nodes']:>3} | "
            f"DL Hibrido ok={str(r['dl_hybrid_found']):<5} exp={r['dl_hybrid_nodes']:>4} E={r['dl_hybrid_base_energy']:>5.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
