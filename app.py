"""
app.py
Servidor principal del Glosario de Inteligencia Artificial (Flask).

Gestiona la entrega de paginas web, la API RESTful para el filtrado reactivo
de conceptos, la generacion de cuestionarios interactivos y la comprobacion
automatica de estado de archivos multimedia para despliegue en la nube.
"""

import os
from flask import Flask, render_template, jsonify, request
import database as db
import seed_db
import chatbot as ml_chatbot
import robot_arm_search
import arm_storage
import arm_ai_engine

app = Flask(__name__, static_folder="static", template_folder="templates")

# Configuracion de clave secreta para entornos de produccion y sesiones
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "glosario-ia-clave-secreta-produccion")


def ensure_database_ready() -> None:
    """
    Verifica que la base de datos este inicializada y poblada con los 20 conceptos.
    Si la base de datos no existe o esta incompleta, ejecuta la siembra automaticamente.
    Esto permite el despliegue directo en plataformas en la nube (Render, Railway, Heroku)
    sin necesidad de ejecutar scripts manuales posteriores al despliegue.
    """
    try:
        db.init_db()
        arm_storage.init_arm_tables()
        total = db.count_concepts()
        if total < 20:
            print(f"[INICIALIZACION] Se detectaron {total} conceptos. Ejecutando siembra inicial...")
            seed_db.seed()
        else:
            print(f"[INICIALIZACION] Base de datos verificada. Total de conceptos: {total}")
    except Exception as error:
        print(f"[ERROR INICIALIZACION] Ocurrio un fallo al preparar la base de datos: {error}")


# Ejecutar comprobacion automatica al cargar el modulo
ensure_database_ready()


def enrich_concept_with_media_status(concept: dict) -> dict:
    """
    Verifica si el archivo de imagen fisica existe en la carpeta static/images/.
    Retorna el diccionario enriquecido con el indicador 'has_custom_image' y la URL.
    """
    image_name = concept.get("image_name", "")
    images_dir = os.path.join(app.static_folder, "images")
    image_path = os.path.join(images_dir, image_name)

    has_image = bool(image_name and os.path.isfile(image_path))
    concept_copy = dict(concept)
    concept_copy["has_custom_image"] = has_image
    concept_copy["image_url"] = f"/static/images/{image_name}" if image_name else ""
    return concept_copy


@app.route("/")
def index():
    """
    Ruta principal. Renderiza la maqueta visual con el listado inicial
    de conceptos y las categorias disponibles para el filtrado interactivo.
    """
    categories = db.get_categories()
    raw_concepts = db.get_all_concepts()
    concepts = [enrich_concept_with_media_status(c) for c in raw_concepts]
    return render_template(
        "index.html",
        concepts=concepts,
        categories=categories,
        total_count=len(concepts)
    )


@app.route("/api/concepts", methods=["GET"])
def api_get_concepts():
    """
    Endpoint REST para consultar la lista de conceptos.
    Parametros de consulta opcionales:
      - category: Filtro por categoria tematica
      - q o search: Termino de busqueda en texto
      - tag: Filtro por etiqueta
      - favorites: 'true' para filtrar unicamente marcados como favoritos
    """
    category = request.args.get("category")
    search = request.args.get("q") or request.args.get("search")
    tag = request.args.get("tag")
    favorites_param = request.args.get("favorites", "").lower()
    favorites_only = favorites_param in ["true", "1", "yes"]

    raw_concepts = db.get_all_concepts(
        category=category,
        search=search,
        tag=tag,
        favorites_only=favorites_only
    )
    enriched = [enrich_concept_with_media_status(c) for c in raw_concepts]

    return jsonify({
        "status": "success",
        "count": len(enriched),
        "data": enriched
    })


@app.route("/api/concepts/<int:concept_id>", methods=["GET"])
def api_get_concept_detail(concept_id: int):
    """
    Endpoint REST para obtener la ficha tecnica completa de un concepto especifico.
    """
    concept = db.get_concept_by_id(concept_id)
    if not concept:
        return jsonify({"status": "error", "message": "Concepto no encontrado"}), 404

    return jsonify({
        "status": "success",
        "data": enrich_concept_with_media_status(concept)
    })


@app.route("/api/concepts/<int:concept_id>/favorite", methods=["POST"])
def api_toggle_favorite(concept_id: int):
    """
    Endpoint REST para alternar el estado de favorito de un concepto.
    """
    new_state = db.toggle_favorite(concept_id)
    if new_state is None:
        return jsonify({"status": "error", "message": "Concepto no encontrado"}), 404

    return jsonify({
        "status": "success",
        "concept_id": concept_id,
        "is_favorite": new_state
    })


@app.route("/api/categories", methods=["GET"])
def api_get_categories():
    """
    Endpoint REST para obtener el catalogo de categorias existentes.
    """
    categories = db.get_categories()
    return jsonify({
        "status": "success",
        "data": categories
    })


@app.route("/api/quiz", methods=["GET"])
def api_get_quiz():
    """
    Endpoint REST para generar un cuestionario aleatorio de seleccion multiple.
    Acepta el parametro 'limit' para fijar el numero de preguntas (defecto: 5).
    """
    limit = request.args.get("limit", default=5, type=int)
    questions = db.get_quiz_questions(limit=max(1, min(limit, 15)))
    return jsonify({
        "status": "success",
        "count": len(questions),
        "data": questions
    })


@app.route("/api/chatbot/classify", methods=["POST"])
def api_chatbot_classify():
    """
    Endpoint REST para clasificar un mensaje mediante el modelo de ML for Kids
    entrenado con las 4 etiquetas: Heuristica, Ciega, Evolutiva y Desconocido.
    Incluye desambiguacion discursiva cuando se mencionan multiples algoritmos
    en un mismo texto.
    """
    payload = request.get_json(silent=True) or {}
    text = payload.get("text", "")
    api_key = payload.get("api_key", "")

    result = ml_chatbot.classify_message(text=text, api_key=api_key)
    return jsonify({
        "status": "success",
        "data": result
    })


@app.route("/api/chatbot/verify-key", methods=["POST"])
def api_chatbot_verify_key():
    """
    Endpoint REST para verificar y normalizar una API Key o URL de un proyecto
    entrenado en Machine Learning for Kids (machinelearningforkids.co.uk).
    """
    payload = request.get_json(silent=True) or {}
    raw_key = payload.get("api_key", "")
    status_info = ml_chatbot.check_mlforkids_status(raw_key)
    return jsonify({
        "status": "success",
        "data": status_info
    })


@app.route("/api/chatbot/training-data", methods=["GET"])
def api_chatbot_training_data():
    """
    Endpoint REST que devuelve el corpus de entrenamiento de las 4 etiquetas
    (Heuristica, Ciega, Evolutiva, Desconocido) para consulta o carga en ML for Kids.
    """
    return jsonify({
        "status": "success",
        "labels": list(ml_chatbot.LABELS),
        "corpus": ml_chatbot.TRAINING_CORPUS
    })


@app.route("/api/chatbot/train", methods=["POST"])
def api_chatbot_train():
    """
    Endpoint REST para agregar un nuevo ejemplo de entrenamiento a una de las
    4 cubetas (Heuristica, Ciega, Evolutiva, Desconocido) y reentrenar en vivo
    el modelo local, igual que en el modo sin cuenta de ML for Kids.
    """
    payload = request.get_json(silent=True) or {}
    label = payload.get("label", "")
    text = payload.get("text", "")
    added = ml_chatbot.LOCAL_CLASSIFIER.add_example(label, text)
    if not added:
        return jsonify({
            "status": "error",
            "message": "Por favor ingresa un texto valido y selecciona una de las 4 etiquetas."
        }), 400

    canon = ml_chatbot.canonicalize_label(label)
    return jsonify({
        "status": "success",
        "label": canon,
        "total_in_bucket": len(ml_chatbot.TRAINING_CORPUS.get(canon, [])),
        "message": f"Ejemplo agregado a la cubeta '{canon}' y modelo reentrenado exitosamente."
    })


@app.route("/api/arm/presets", methods=["GET"])
def api_arm_presets():
    """
    Endpoint REST que entrega los escenarios reales de planta automotriz
    y la geometria del brazo robotico 2D.
    """
    return jsonify({
        "status": "success",
        "data": robot_arm_search.get_presets_payload()
    })


@app.route("/api/arm/solve", methods=["POST"])
def api_arm_solve():
    """
    Endpoint REST que ejecuta en Python la planificacion de movimiento del
    brazo robotico 2D (astar, ucs, greedy, bfs, dfs) en el Espacio de Configuraciones.
    """
    payload = request.get_json(silent=True) or {}
    algorithm = payload.get("algorithm", "astar")
    start_deg = payload.get("start_deg", [165, 340])
    target = payload.get("target", [335.0, 130.0])
    obstacles = payload.get("obstacles")

    try:
        parsed_start = robot_arm_search.validate_start_deg(start_deg)
        result = robot_arm_search.solve_arm_motion(
            algorithm=algorithm,
            start_deg=parsed_start,
            target=target,
            raw_obstacles=obstacles,
        )
    except (ValueError, TypeError, IndexError, KeyError) as err:
        return jsonify({"status": "error", "message": str(err)}), 400

    return jsonify({
        "status": "success",
        "data": result
    })


@app.route("/api/arm/compare", methods=["POST"])
def api_arm_compare():
    """
    Endpoint REST que compara en Python los 5 algoritmos sobre la celda
    robotica actual (mostrando eficiencia y posibles fallos).
    """
    payload = request.get_json(silent=True) or {}
    start_deg = payload.get("start_deg", [165, 340])
    target = payload.get("target", [335.0, 130.0])
    obstacles = payload.get("obstacles")
    include_dl = bool(payload.get("include_dl", False))

    try:
        parsed_start = robot_arm_search.validate_start_deg(start_deg)
        if not isinstance(target, (list, tuple)) or len(target) < 2:
            raise ValueError("target debe contener [x, y]")
        cmp_data = robot_arm_search.compare_arm_algorithms(
            start_deg=parsed_start,
            target=(
                robot_arm_search._finite_float(target[0], "target[0]"),
                robot_arm_search._finite_float(target[1], "target[1]"),
            ),
            raw_obstacles=obstacles,
            include_dl=include_dl,
        )
    except (ValueError, TypeError, IndexError, KeyError) as err:
        return jsonify({"status": "error", "message": str(err)}), 400

    return jsonify({
        "status": "success",
        "data": cmp_data
    })


@app.route("/api/arm/solve-sequence", methods=["POST"])
def api_arm_solve_sequence():
    """
    Endpoint REST que ejecuta en Python una tarea practica multi-etapa
    (Pick & Place, Soldadura multi-punto o recalculo tras obstaculo imprevisto).
    Integra Memoria de Rutas SQL (CBR) y registro automatico en SQLite.
    """
    payload = request.get_json(silent=True) or {}
    algorithm = payload.get("algorithm", "astar")
    start_deg = payload.get("start_deg", [170, 15])
    waypoints = payload.get("waypoints")
    obstacles = payload.get("obstacles")
    task_id = payload.get("task_id", "pick_and_place")
    task_name = payload.get("task_name", "Pick & Place")
    cargo_id = payload.get("cargo_id")
    origin_station = payload.get("origin_station")
    had_unexpected = bool(payload.get("had_unexpected", False))
    use_memory = bool(payload.get("use_memory", True))
    record_run = bool(payload.get("record_run", True))

    try:
        parsed_start = robot_arm_search.validate_start_deg(start_deg)
        effective_waypoints = robot_arm_search.validate_waypoints(waypoints)
        raw_obs = obstacles if obstacles is not None else [
            vars(o) for o in robot_arm_search.TASK_PRESETS["pick_and_place"]["obstacles"]
        ]
        parsed_obs = robot_arm_search.parse_obstacles(raw_obs)
        effective_obstacles = [vars(o) for o in parsed_obs]

        default_cargo = robot_arm_search.TASK_PRESETS.get(str(task_id), {}).get("default_cargo", "battery_module")
        cargo_spec = robot_arm_search.resolve_cargo_spec(cargo_id or default_cargo)
        effective_cargo_id = cargo_spec["id"]

        algo_clean = str(algorithm or "astar").strip().lower()
        if algo_clean not in robot_arm_search.ALGORITHMS_INFO:
            raise ValueError(f"Algoritmo no soportado: '{algorithm}'")

        scene_hash = arm_storage.compute_scene_hash(
            parsed_start, effective_waypoints, effective_obstacles, cargo_id=effective_cargo_id
        )
        result = None

        if use_memory:
            result = arm_storage.lookup_cached_sequence(scene_hash, algo_clean)

        if result is None:
            result = robot_arm_search.solve_arm_sequence(
                algorithm=algo_clean,
                start_deg=parsed_start,
                waypoints=effective_waypoints,
                raw_obstacles=effective_obstacles,
                cargo_id=effective_cargo_id,
                origin_station_override=origin_station,
            )
            result["from_cache"] = False
            if use_memory and result.get("found"):
                arm_storage.save_cached_sequence(scene_hash, algo_clean, task_name, result)

        if record_run:
            scene_snapshot = {
                "task_id": task_id,
                "task_name": task_name,
                "algorithm_id": algo_clean,
                "cargo_id": effective_cargo_id,
                "start_deg": list(parsed_start),
                "waypoints": effective_waypoints,
                "obstacles": effective_obstacles,
                "had_unexpected": had_unexpected,
            }
            result["run_id"] = arm_storage.log_arm_run(
                task_id=task_id,
                task_name=task_name,
                result=result,
                scene_payload=scene_snapshot,
                had_unexpected=had_unexpected,
            )
    except (ValueError, TypeError, IndexError, KeyError) as err:
        return jsonify({"status": "error", "message": str(err)}), 400

    return jsonify({
        "status": "success",
        "data": result
    })


@app.route("/api/arm/history", methods=["GET"])
def api_arm_get_history():
    """
    Endpoint REST para consultar la bitacora SQLite de corridas, fallos
    y entradas almacenadas en la memoria de rutas (CBR).
    """
    filter_mode = request.args.get("filter", "all")
    limit = request.args.get("limit", default=40, type=int)
    summary_only = request.args.get("summary_only", "").lower() in ("1", "true", "yes")
    data = arm_storage.get_arm_history(filter_mode=filter_mode, limit=limit, summary_only=summary_only)
    return jsonify({"status": "success", "data": data})


@app.route("/api/arm/history", methods=["DELETE"])
def api_arm_clear_history():
    """
    Endpoint REST para limpiar la bitacora SQL o la memoria de rutas.
    """
    scope = request.args.get("scope", "runs")
    try:
        deleted = arm_storage.clear_arm_storage(scope=scope)
    except ValueError as err:
        return jsonify({"status": "error", "message": str(err)}), 400
    return jsonify({"status": "success", "data": deleted})


@app.route("/api/arm/rag", methods=["POST"])
def api_arm_rag():
    """
    Endpoint REST del consultor Mini-RAG sobre los registros SQLite de arm_runs.
    """
    payload = request.get_json(silent=True) or {}
    question = payload.get("question", "")
    rag_res = arm_storage.query_arm_rag(question)
    return jsonify({"status": "success", "data": rag_res})


@app.route("/api/arm/compare-sequence", methods=["POST"])
def api_arm_compare_sequence():
    """
    Endpoint REST que compara las 5 estrategias en Python ejecutando la
    secuencia practica completa (Pick & Place o Soldadura multi-punto).
    """
    payload = request.get_json(silent=True) or {}
    start_deg = payload.get("start_deg", [170, 15])
    waypoints = payload.get("waypoints")
    obstacles = payload.get("obstacles")
    cargo_id = payload.get("cargo_id", "battery_module")
    include_dl = bool(payload.get("include_dl", False))

    try:
        parsed_start = robot_arm_search.validate_start_deg(start_deg)
        raw_obs = obstacles if obstacles is not None else [
            vars(o) for o in robot_arm_search.TASK_PRESETS["pick_and_place"]["obstacles"]
        ]
        cmp_data = robot_arm_search.compare_arm_sequences(
            start_deg=parsed_start,
            waypoints=waypoints,
            raw_obstacles=raw_obs,
            cargo_id=cargo_id,
            include_dl=include_dl,
        )
    except (ValueError, TypeError, IndexError, KeyError) as err:
        return jsonify({"status": "error", "message": str(err)}), 400

    return jsonify({
        "status": "success",
        "data": cmp_data
    })


@app.route("/api/arm/ai/metrics", methods=["GET"])
def api_arm_ai_metrics():
    """Devuelve las metricas reales de entrenamiento y validacion de CNN, ML y DL."""
    return jsonify({
        "status": "success",
        "data": arm_ai_engine.get_training_metrics()
    })


@app.route("/api/arm/ai/vision", methods=["POST"])
def api_arm_ai_vision():
    """Ejecuta en tiempo real la CNN 2D sobre una captura cenital del residuo RAEE."""
    payload = request.get_json(silent=True) or {}
    try:
        class_index = int(payload.get("class_index", 0))
        angle_deg = robot_arm_search._finite_float(payload.get("angle_deg", 25.0), "angle_deg")
        noise_level = robot_arm_search._finite_float(payload.get("noise_level", 0.08), "noise_level")
        color_jitter = robot_arm_search._finite_float(payload.get("color_jitter", 0.04), "color_jitter")
        occlusion = bool(payload.get("occlusion", False))
        seed = payload.get("seed")
        parsed_seed = int(seed) if seed is not None else None
        res = arm_ai_engine.infer_cnn_vision(
            class_index=class_index,
            angle_deg=angle_deg,
            noise_level=noise_level,
            occlusion=occlusion,
            color_jitter=color_jitter,
            seed=parsed_seed,
        )
    except (ValueError, TypeError, FileNotFoundError) as err:
        return jsonify({"status": "error", "message": str(err)}), 400

    return jsonify({"status": "success", "data": res})


@app.route("/api/arm/ai/audit", methods=["POST"])
def api_arm_ai_audit():
    """
    Evalua en vivo el modelo de Machine Learning Clasico (riesgo SLA + energia)
    y la Red Neuronal Profunda (MLP 4 capas) sobre la escena activa del brazo 3D.
    """
    payload = request.get_json(silent=True) or {}
    start_deg = payload.get("start_deg", [170, 15])
    waypoints = payload.get("waypoints")
    obstacles = payload.get("obstacles")
    cargo_id = payload.get("cargo_id", "battery_module")
    had_unexpected = bool(payload.get("had_unexpected", False))

    try:
        parsed_start = robot_arm_search.validate_start_deg(start_deg)
        valid_wps = robot_arm_search.validate_waypoints(waypoints)
        raw_obs = obstacles if obstacles is not None else [
            vars(o) for o in robot_arm_search.TASK_PRESETS["pick_and_place"]["obstacles"]
        ]
        parsed_obs = robot_arm_search.parse_obstacles(raw_obs)
        precomp = robot_arm_search.compute_base_cspace(parsed_obs)
        eff_cargo = str(cargo_id or "battery_module")

        ml_res = arm_ai_engine.infer_ml_audit(
            start_deg=parsed_start,
            waypoints=valid_wps,
            raw_obstacles=raw_obs,
            cargo_id=eff_cargo,
            had_unexpected=had_unexpected,
            precomputed=precomp,
        )
        dl_res = arm_ai_engine.inspect_dl_network_live(
            start_deg=parsed_start,
            raw_obstacles=raw_obs,
            waypoints=valid_wps,
            cargo_id=eff_cargo,
            precomputed=precomp,
        )
    except (ValueError, TypeError, IndexError, KeyError, FileNotFoundError) as err:
        return jsonify({"status": "error", "message": str(err)}), 400

    return jsonify({
        "status": "success",
        "data": {
            "ml_audit": ml_res,
            "dl_controller": dl_res,
        }
    })


@app.route("/api/arm/ai/pipeline", methods=["POST"])
def api_arm_ai_pipeline():
    """Ejecuta el pipeline completo CNN -> ML -> DL en una sola llamada REST."""
    payload = request.get_json(silent=True) or {}
    try:
        class_index = int(payload.get("class_index", 0))
        angle_deg = robot_arm_search._finite_float(payload.get("angle_deg", 30.0), "angle_deg")
        noise_level = robot_arm_search._finite_float(payload.get("noise_level", 0.08), "noise_level")
        occlusion = bool(payload.get("occlusion", False))
        parsed_start = robot_arm_search.validate_start_deg(payload.get("start_deg", [170, 15]))
        valid_wps = robot_arm_search.validate_waypoints(payload.get("waypoints"))
        raw_obs = payload.get("obstacles")
        if raw_obs is None:
            raw_obs = [vars(o) for o in robot_arm_search.TASK_PRESETS["pick_and_place"]["obstacles"]]
        had_unexpected = bool(payload.get("had_unexpected", False))

        pipeline_res = arm_ai_engine.run_full_ai_pipeline(
            class_index=class_index,
            angle_deg=angle_deg,
            noise_level=noise_level,
            occlusion=occlusion,
            start_deg=parsed_start,
            waypoints=valid_wps,
            raw_obstacles=raw_obs,
            had_unexpected=had_unexpected,
        )
    except (ValueError, TypeError, IndexError, KeyError, FileNotFoundError) as err:
        return jsonify({"status": "error", "message": str(err)}), 400

    return jsonify({"status": "success", "data": pipeline_res})


@app.route("/health", methods=["GET"])
def health_check():
    """Endpoint ligero de verificacion de salud para despliegues en Render."""
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    # Deteccion de puerto dinamico para despliegues en la nube (Render, Railway, Heroku)
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_ENV") == "development"
    print(f"[SERVIDOR] Iniciando Glosario de IA en http://0.0.0.0:{port}")
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
