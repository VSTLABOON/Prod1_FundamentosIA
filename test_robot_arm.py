"""
test_robot_arm.py
Pruebas unitarias y de integracion Flask para el Brazo Robotico 3D,
la Bitacora SQLite, Memoria de Rutas (CBR) y Mini-RAG.
"""

import os
import tempfile
import unittest

import arm_storage
import database as db
import robot_arm_search
from app import app


class TestRobotArmSearch(unittest.TestCase):
    def test_all_presets_solve_with_astar_more_efficient_than_ucs(self):
        for pid, sc in robot_arm_search.PRESET_SCENARIOS.items():
            obs = [vars(o) for o in sc["obstacles"]]
            astar = robot_arm_search.solve_arm_motion("astar", sc["start_deg"], sc["target"], obs)
            ucs = robot_arm_search.solve_arm_motion("ucs", sc["start_deg"], sc["target"], obs)

            self.assertTrue(astar["found"], f"A* fallo en preset {pid}")
            self.assertTrue(astar["is_optimal"])
            self.assertTrue(ucs["found"])
            self.assertAlmostEqual(astar["energy"], ucs["energy"], places=1)
            self.assertLess(astar["nodes_expanded"], ucs["nodes_expanded"])

    def test_dfs_fails_and_greedy_takes_suboptimal_detour(self):
        sc = robot_arm_search.PRESET_SCENARIOS["narrow_chassis"]
        obs = [vars(o) for o in sc["obstacles"]]

        dfs = robot_arm_search.solve_arm_motion("dfs", sc["start_deg"], sc["target"], obs)
        self.assertFalse(dfs["found"])
        self.assertEqual(dfs["status"], "failed")

        greedy = robot_arm_search.solve_arm_motion("greedy", sc["start_deg"], sc["target"], obs)
        self.assertTrue(greedy["found"])
        self.assertFalse(greedy["is_optimal"])

    def test_dfs_path_transitions_are_valid_steps(self):
        sc = robot_arm_search.PRESET_SCENARIOS["double_barrier"]
        obs = [vars(o) for o in sc["obstacles"]]
        dfs = robot_arm_search.solve_arm_motion("dfs", sc["start_deg"], sc["target"], obs)
        self.assertTrue(dfs["found"])
        path = dfs["path"]
        for i in range(1, len(path)):
            d1 = robot_arm_search.circular_step_dist(path[i][0], path[i - 1][0])
            d2 = robot_arm_search.circular_step_dist(path[i][1], path[i - 1][1])
            self.assertEqual(max(d1, d2), 1)

    def test_unreachable_goal_detected_cleanly(self):
        res = robot_arm_search.solve_arm_motion("astar", (165, 340), (430.0, 360.0), [])
        self.assertFalse(res["found"])
        self.assertEqual(res["status"], "unreachable_goal")

    def test_all_practical_tasks_complete_and_reroute_around_unexpected(self):
        for tid, task in robot_arm_search.TASK_PRESETS.items():
            obs = [vars(o) for o in task["obstacles"]]
            astar = robot_arm_search.solve_arm_sequence("astar", task["start_deg"], task["waypoints"], obs)
            self.assertTrue(astar["found"], f"A* fallo en tarea practica {tid}")
            self.assertTrue(astar["is_optimal"], f"A* debe ser optimo en {tid}")
            if tid == "pick_and_place":
                self.assertTrue(astar["within_budget"], "A* debe mantenerse bajo 900 en pick_and_place")
            self.assertEqual(astar["completed_stages"], len(task["waypoints"]))

            astar_unexp = robot_arm_search.solve_arm_sequence(
                "astar", task["start_deg"], task["waypoints"], obs + [task["unexpected"]]
            )
            self.assertTrue(astar_unexp["found"], f"A* fallo con imprevisto en {tid}")

            dfs = robot_arm_search.solve_arm_sequence("dfs", task["start_deg"], task["waypoints"], obs)
            self.assertFalse(dfs["within_budget"], f"Se esperaba DFS fuera de margen (900) en {tid}")
            if tid == "pick_and_place":
                self.assertTrue(dfs["found"])
            else:
                self.assertFalse(dfs["found"], f"Se esperaba fallo de DFS en {tid}")


class TestFlaskArmEndpoints(unittest.TestCase):
    def setUp(self):
        self.orig_db_path = db.DB_PATH
        self.tmp_dir = tempfile.TemporaryDirectory()
        db.DB_PATH = os.path.join(self.tmp_dir.name, "test_glossary.db")
        db.init_db()
        arm_storage.init_arm_tables()
        self.client = app.test_client()

    def tearDown(self):
        db.DB_PATH = self.orig_db_path
        self.tmp_dir.cleanup()

    def test_health_and_index_render_brazo_section(self):
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.get_json()["status"], "ok")

        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("sectionBrazo", html)
        self.assertIn("brazo_robotico.js", html)
        # Verificar que los modales del brazo estan fuera de <section id="sectionBrazo">
        sec_start = html.index('id="sectionBrazo"')
        sec_end = html.index("</section>", sec_start)
        self.assertGreater(html.index('id="armCompareModal"'), sec_end)
        self.assertGreater(html.index('id="armLogModal"'), sec_end)

    def test_arm_presets_solve_and_compare_endpoints(self):
        presets_resp = self.client.get("/api/arm/presets")
        self.assertEqual(presets_resp.status_code, 200)
        data = presets_resp.get_json()["data"]
        self.assertEqual(len(data["presets"]), 3)
        self.assertEqual(len(data["tasks"]), 3)

        solve_resp = self.client.post(
            "/api/arm/solve",
            json={"algorithm": "astar", "start_deg": [165, 340], "target": [335, 130]},
        )
        self.assertEqual(solve_resp.status_code, 200)
        self.assertTrue(solve_resp.get_json()["data"]["found"])

        cmp_single_resp = self.client.post(
            "/api/arm/compare",
            json={"start_deg": [165, 340], "target": [335, 130]},
        )
        self.assertEqual(cmp_single_resp.status_code, 200)
        self.assertEqual(len(cmp_single_resp.get_json()["data"]["comparisons"]), 5)

        seq_resp = self.client.post(
            "/api/arm/solve-sequence",
            json={"algorithm": "astar", "start_deg": [170, 15]},
        )
        self.assertEqual(seq_resp.status_code, 200)
        self.assertTrue(seq_resp.get_json()["data"]["found"])

        cmp_seq_resp = self.client.post(
            "/api/arm/compare-sequence",
            json={"start_deg": [170, 15]},
        )
        self.assertEqual(cmp_seq_resp.status_code, 200)
        self.assertEqual(len(cmp_seq_resp.get_json()["data"]["comparisons"]), 5)

        summary_resp = self.client.get("/api/arm/history?summary_only=1")
        self.assertEqual(summary_resp.status_code, 200)
        sdata = summary_resp.get_json()["data"]
        self.assertEqual(sdata["kpis"]["total_runs"], 1)
        self.assertEqual(sdata["runs"], [])
        self.assertEqual(sdata["cargo_ledger"], [])
        self.assertEqual(sdata["cache_entries"], [])

    def test_arm_validation_rejects_malformed_inputs_with_400(self):
        self.assertEqual(
            self.client.post("/api/arm/solve-sequence", json={"algorithm": "invalido"}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post("/api/arm/solve-sequence", json={"waypoints": [{}]}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post("/api/arm/solve-sequence", json={"waypoints": []}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post("/api/arm/solve-sequence", json={"start_deg": [10]}).status_code,
            400,
        )
        self.assertEqual(
            self.client.delete("/api/arm/history?scope=invalid").status_code,
            400,
        )

    def test_sql_history_route_memory_and_mini_rag(self):
        r1 = self.client.post(
            "/api/arm/solve-sequence",
            json={
                "task_id": "pick_and_place",
                "task_name": "Pick & Place",
                "algorithm": "astar",
                "start_deg": [170, 15],
                "use_memory": True,
                "record_run": True,
            },
        )
        self.assertEqual(r1.status_code, 200)
        r1_data = r1.get_json()["data"]
        self.assertTrue(r1_data["found"])
        self.assertFalse(r1_data["from_cache"])
        self.assertTrue(r1_data["cargo"]["delivered"])
        self.assertEqual(r1_data["cargo"]["cargo_id"], "battery_module")
        self.assertGreater(r1_data["cargo"]["transport_distance_m"], 0.0)
        self.assertGreater(r1_data["cargo"]["payload_energy_tax"], 0.0)

        r2 = self.client.post(
            "/api/arm/solve-sequence",
            json={
                "task_id": "pick_and_place",
                "task_name": "Pick & Place",
                "algorithm": "astar",
                "start_deg": [170, 15],
                "use_memory": True,
                "record_run": True,
            },
        )
        self.assertEqual(r2.status_code, 200)
        self.assertTrue(r2.get_json()["data"]["from_cache"])

        multi_task = robot_arm_search.TASK_PRESETS["multi_weld"]
        r3 = self.client.post(
            "/api/arm/solve-sequence",
            json={
                "task_id": "multi_weld",
                "task_name": multi_task["name"],
                "algorithm": "dfs",
                "start_deg": list(multi_task["start_deg"]),
                "waypoints": multi_task["waypoints"],
                "obstacles": [vars(o) for o in multi_task["obstacles"]],
                "use_memory": True,
                "record_run": True,
            },
        )
        self.assertEqual(r3.status_code, 200)
        self.assertFalse(r3.get_json()["data"]["found"])
        self.assertFalse(r3.get_json()["data"]["within_budget"])

        hist = self.client.get("/api/arm/history?filter=all")
        self.assertEqual(hist.status_code, 200)
        hdata = hist.get_json()["data"]
        self.assertEqual(hdata["kpis"]["total_runs"], 3)
        self.assertEqual(hdata["kpis"]["total_failures"], 1)
        self.assertEqual(hdata["kpis"]["total_from_cache"], 1)
        self.assertEqual(hdata["kpis"]["cache_count"], 1)
        self.assertEqual(hdata["kpis"]["total_deliveries"], 2)
        self.assertAlmostEqual(hdata["kpis"]["total_kg_delivered"], 36.0, places=1)
        self.assertEqual(hdata["kpis"]["aborted_transports"], 1)
        self.assertEqual(len(hdata["cargo_ledger"]), 3)

        r4 = self.client.post(
            "/api/arm/solve-sequence",
            json={
                "task_id": "pick_and_place",
                "task_name": "Pick & Place",
                "algorithm": "dfs",
                "start_deg": [170, 15],
                "use_memory": True,
                "record_run": True,
            },
        )
        self.assertEqual(r4.status_code, 200)
        self.assertTrue(r4.get_json()["data"]["found"])
        self.assertFalse(r4.get_json()["data"]["within_budget"])

        rag_fail = self.client.post("/api/arm/rag", json={"question": "¿Que estrategia fallo mas?"})
        self.assertEqual(rag_fail.status_code, 200)
        self.assertIn("Profundidad", rag_fail.get_json()["data"]["answer"])

        rag_budget = self.client.post("/api/arm/rag", json={"question": "¿Que quedo fuera de expectativas?"})
        self.assertEqual(rag_budget.status_code, 200)
        self.assertIn("900", rag_budget.get_json()["data"]["answer"])

        rag_cargo = self.client.post("/api/arm/rag", json={"question": "¿Cuanta carga y peso se ha entregado?"})
        self.assertEqual(rag_cargo.status_code, 200)
        self.assertIn("kg", rag_cargo.get_json()["data"]["answer"])

        rag_energy = self.client.post("/api/arm/rag", json={"question": "¿Cual gasto menos energia?"})
        self.assertEqual(rag_energy.status_code, 200)
        self.assertGreater(len(rag_energy.get_json()["data"]["sources"]), 0)

    def test_sqlite_legacy_migration_multi_cargo_and_midcycle_origin(self):
        # Simular una tabla arm_runs heredada (sin columnas within_budget ni cargo_*)
        conn = db.get_db_connection()
        try:
            conn.execute("DROP TABLE IF EXISTS arm_runs")
            conn.execute("DROP TABLE IF EXISTS arm_cargo_ledger")
            conn.execute(
                """
                CREATE TABLE arm_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    task_id TEXT NOT NULL,
                    task_name TEXT NOT NULL,
                    algorithm_id TEXT NOT NULL,
                    algorithm_name TEXT NOT NULL,
                    found INTEGER NOT NULL,
                    is_optimal INTEGER NOT NULL,
                    completed_stages INTEGER NOT NULL,
                    total_stages INTEGER NOT NULL,
                    nodes_expanded INTEGER NOT NULL,
                    energy REAL NOT NULL,
                    steps INTEGER NOT NULL,
                    cycle_seconds REAL NOT NULL,
                    had_unexpected INTEGER NOT NULL,
                    from_cache INTEGER NOT NULL DEFAULT 0,
                    reason TEXT NOT NULL,
                    scene_json TEXT NOT NULL,
                    summary_doc TEXT NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

        arm_storage.init_arm_tables()

        # Registrar las 3 cargas distintas (18 + 12 + 5 = 35 kg)
        pickup_deg = [170, 15]
        for cid in ("battery_module", "door_panel", "ecu_sensor"):
            resp = self.client.post(
                "/api/arm/solve-sequence",
                json={
                    "task_id": "pick_and_place",
                    "task_name": "Pick & Place",
                    "algorithm": "astar",
                    "cargo_id": cid,
                    "start_deg": [170, 15],
                    "use_memory": True,
                    "record_run": True,
                },
            )
            self.assertEqual(resp.status_code, 200)
            payload = resp.get_json()["data"]
            self.assertTrue(payload["cargo"]["delivered"])
            self.assertEqual(payload["cargo"]["cargo_id"], cid)
            last_f = payload["stages"][0]["path_frames"][-1]
            pickup_deg = [last_f["deg1"], last_f["deg2"]]

        # Recalculo a medio ciclo (ya habia recogido el residuo en Banda y solo falta Tolva)
        place_wp = robot_arm_search.TASK_PRESETS["pick_and_place"]["waypoints"][1]
        mid_resp = self.client.post(
            "/api/arm/solve-sequence",
            json={
                "task_id": "pick_and_place",
                "task_name": "1. Confinar Litio",
                "algorithm": "astar",
                "cargo_id": "door_panel",
                "origin_station": "Tomar residuo en Banda",
                "start_deg": pickup_deg,
                "waypoints": [place_wp],
                "had_unexpected": True,
                "use_memory": False,
                "record_run": True,
            },
        )
        self.assertEqual(mid_resp.status_code, 200)
        mid_data = mid_resp.get_json()["data"]
        self.assertTrue(mid_data["found"])
        self.assertTrue(mid_data["cargo"]["delivered"])
        self.assertEqual(mid_data["cargo"]["origin_station"], "Tomar residuo en Banda")
        self.assertEqual(mid_data["cargo"]["destination_station"], "Depositar en Tolva Ignifuga")

        hist = self.client.get("/api/arm/history?filter=all")
        self.assertEqual(hist.status_code, 200)
        hdata = hist.get_json()["data"]
        self.assertEqual(hdata["kpis"]["total_runs"], 4)
        self.assertEqual(hdata["kpis"]["total_deliveries"], 4)
        self.assertAlmostEqual(hdata["kpis"]["total_kg_delivered"], 47.0, places=1)
        self.assertEqual(len(hdata["cargo_ledger"]), 4)
        self.assertEqual(hdata["cargo_ledger"][0]["origin_station"], "Tomar residuo en Banda")
        self.assertEqual(hdata["cargo_ledger"][0]["destination_station"], "Depositar en Tolva Ignifuga")

        clr = self.client.delete("/api/arm/history?scope=all")
        self.assertEqual(clr.status_code, 200)
        self.assertEqual(clr.get_json()["data"]["deleted_runs"], 4)
        self.assertEqual(clr.get_json()["data"]["deleted_cargo"], 4)


class TestArmArtificialIntelligence(unittest.TestCase):
    def setUp(self):
        self.orig_db_path = db.DB_PATH
        self.tmp_dir = tempfile.TemporaryDirectory()
        db.DB_PATH = os.path.join(self.tmp_dir.name, "test_ai_glossary.db")
        db.init_db()
        arm_storage.init_arm_tables()
        self.client = app.test_client()

    def tearDown(self):
        db.DB_PATH = self.orig_db_path
        self.tmp_dir.cleanup()

    def test_cnn_vision_classifies_all_three_raee_classes(self):
        import arm_ai_engine as aie

        expected = ("battery_module", "door_panel", "ecu_sensor")
        for cls_idx, exp_cargo in enumerate(expected):
            res = aie.infer_cnn_vision(
                class_index=cls_idx,
                angle_deg=35.0,
                noise_level=0.08,
                occlusion=False,
                seed=100 + cls_idx,
            )
            self.assertEqual(res["predicted_cargo_id"], exp_cargo)
            self.assertGreater(res["confidence"], 0.80)
            self.assertEqual(len(res["rgb_grid"]), 32)
            self.assertEqual(len(res["saliency_grid"]), 32)
            self.assertEqual(len(res["conv1_maps"]), 4)
            self.assertEqual(len(res["conv2_maps"]), 4)
            prob_sum = sum(p["probability"] for p in res["probabilities"])
            self.assertAlmostEqual(prob_sum, 1.0, places=3)

    def test_ml_audit_and_dl_controller_solve_sequence(self):
        task = robot_arm_search.TASK_PRESETS["pick_and_place"]
        obs = [vars(o) for o in task["obstacles"]]
        dl_seq = robot_arm_search.solve_arm_sequence(
            "dl_net", task["start_deg"], task["waypoints"], obs, cargo_id="battery_module"
        )
        self.assertTrue(dl_seq["found"])
        self.assertEqual(dl_seq["completed_stages"], len(task["waypoints"]))

        cmp5 = robot_arm_search.compare_arm_sequences(task["start_deg"], task["waypoints"], obs)
        self.assertEqual(len(cmp5["comparisons"]), 5)

        cmp6 = robot_arm_search.compare_arm_sequences(
            task["start_deg"], task["waypoints"], obs, include_dl=True
        )
        self.assertEqual(len(cmp6["comparisons"]), 6)

    def test_flask_ai_endpoints_and_metrics_modal(self):
        html = self.client.get("/").get_data(as_text=True)
        sec_start = html.index('id="sectionBrazo"')
        sec_end = html.index("</section>", sec_start)
        self.assertGreater(html.index('id="armAiMetricsModal"'), sec_end)

        m_resp = self.client.get("/api/arm/ai/metrics")
        self.assertEqual(m_resp.status_code, 200)
        m_data = m_resp.get_json()["data"]
        self.assertTrue(m_data["trained"])
        self.assertGreater(m_data["cnn"]["test_accuracy"], 0.90)

        v_resp = self.client.post(
            "/api/arm/ai/vision",
            json={"class_index": 2, "angle_deg": 45, "noise_level": 0.06, "occlusion": False},
        )
        self.assertEqual(v_resp.status_code, 200)
        self.assertEqual(v_resp.get_json()["data"]["predicted_cargo_id"], "ecu_sensor")

        a_resp = self.client.post("/api/arm/ai/audit", json={"start_deg": [170, 15]})
        self.assertEqual(a_resp.status_code, 200)
        self.assertIn("ml_audit", a_resp.get_json()["data"])
        self.assertIn("dl_controller", a_resp.get_json()["data"])

        p_resp = self.client.post("/api/arm/ai/pipeline", json={"class_index": 1, "angle_deg": 20})
        self.assertEqual(p_resp.status_code, 200)
        self.assertEqual(p_resp.get_json()["data"]["recommended_cargo_id"], "door_panel")

        bad_resp = self.client.post("/api/arm/ai/vision", json={"angle_deg": "no_numerico"})
        self.assertEqual(bad_resp.status_code, 400)

    def test_dl_rag_multistage_audit_and_stress_contrast(self):
        import arm_ai_engine as aie

        # 1. Verificar que los presets de estres rompen reglas de color pero la CNN acierta en las 3 clases
        for cls_idx, seed_val in enumerate((1, 4, 3)):
            vis = aie.infer_cnn_vision(
                class_index=cls_idx,
                angle_deg=135.0,
                noise_level=0.24,
                occlusion=True,
                color_jitter=0.22,
                seed=seed_val,
            )
            self.assertTrue(vis["is_correct"], f"CNN debio acertar en clase {cls_idx}")
            self.assertFalse(vis["rule_baseline"]["is_correct"], f"Reglas debieron fallar en estres clase {cls_idx}")

        # 2. Verificar consistencia multi-etapa de /api/arm/ai/audit frente a solve-sequence
        seq_dl = self.client.post(
            "/api/arm/solve-sequence",
            json={"algorithm": "dl_net", "start_deg": [170, 15], "record_run": True},
        ).get_json()["data"]
        audit_dl = self.client.post(
            "/api/arm/ai/audit",
            json={"start_deg": [170, 15]},
        ).get_json()["data"]["dl_controller"]

        self.assertEqual(audit_dl["comparison"]["dl"]["nodes_expanded"], seq_dl["nodes_expanded"])
        self.assertAlmostEqual(
            audit_dl["comparison"]["dl"]["total_loaded_energy"],
            seq_dl["total_loaded_energy"],
            places=1,
        )

        # 3. Verificar que Mini-RAG responde consultas sobre Red Profunda (DL) y residuos RAEE
        rag_dl = self.client.post("/api/arm/rag", json={"question": "¿Como rindio la Red Profunda DL?"})
        self.assertEqual(rag_dl.status_code, 200)
        self.assertIn("Red Profunda", rag_dl.get_json()["data"]["answer"])

        rag_raee = self.client.post("/api/arm/rag", json={"question": "¿Cuanto residuo RAEE se confino?"})
        self.assertEqual(rag_raee.status_code, 200)
        self.assertIn("kg", rag_raee.get_json()["data"]["answer"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
