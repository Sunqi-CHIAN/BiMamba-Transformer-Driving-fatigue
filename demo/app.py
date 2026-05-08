"""
Flask Web Server for Driving Fatigue Monitoring Demo.

Provides:
    GET  /              → Main dashboard HTML
    GET  /api/status    → Current fatigue assessment (JSON)
    GET  /api/history   → Assessment history (JSON)
    GET  /api/trend     → Fatigue trend analysis (JSON)
    POST /api/set_level → Set demo fatigue level (for demonstration)
    GET  /api/stream    → Server-Sent Events stream for real-time updates

Usage:
    cd <project_root>
    pip install -r demo/requirements_demo.txt
    python demo/app.py
    → Open http://localhost:5000
"""
import sys
import time
import json
from pathlib import Path

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# If stdlib "code" was imported first (e.g., by torch/pdb), remove it so the
# project package "code/" can be imported as a package.
existing_code_module = sys.modules.get("code")
if existing_code_module is not None and not hasattr(existing_code_module, "__path__"):
    del sys.modules["code"]

from flask import Flask, jsonify, Response, send_from_directory, request
from flask_cors import CORS

from code.fatigue.fatigue_config import FatigueConfig
from code.fatigue.fatigue_classifier import FatigueClassifier
from code.fatigue.signal_simulator import SignalSimulator
from code.fatigue.inference_engine import InferenceEngine

app = Flask(__name__, static_folder="static")
CORS(app)

# ── Global state ─────────────────────────────────────────────────────────────
_engine: InferenceEngine = None
_simulator: SignalSimulator = None


def initialize():
    """Initialize classifier, simulator, and inference engine."""
    global _engine, _simulator
    import torch

    print("Initializing Fatigue System Backend...")
    cfg = FatigueConfig()
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {DEVICE}")

    classifier = FatigueClassifier(
        config=cfg,
        inference_only=True,
        device=DEVICE,
        checkpoint_path=None,   # Set to actual checkpoint path if available
    )

    # In pure demo mode without a trained checkpoint, the random neural network
    # will output VAD ~ 0.5, mapping everything to Level 1. 
    # To make the demo interactive, we mock the assessment if no checkpoint is used.
    _is_demo = True
    if _is_demo:
        def demo_assess(eeg, eog, emg, smooth=True, timestamp=None):
            level = _engine.get_demo_level() if _engine else 0
            # Synthetic V/A/D probabilities corresponding to fatigue level
            if level == 0: v, a, d = 0.8, 0.7, 0.8
            elif level == 1: v, a, d = 0.6, 0.5, 0.6
            elif level == 2: v, a, d = 0.4, 0.3, 0.4
            else: v, a, d = 0.2, 0.1, 0.2

            # Add random jitter for realism
            import random
            v = max(0, min(1, v + random.uniform(-0.05, 0.05)))
            a = max(0, min(1, a + random.uniform(-0.05, 0.05)))
            d = max(0, min(1, d + random.uniform(-0.05, 0.05)))

            from code.fatigue.fatigue_classifier import FatigueLevel, FatigueAssessment
            lvl_enum = FatigueLevel(level)
            desc, action = classifier._get_action_text(lvl_enum, 0.9)
            
            return FatigueAssessment(
                fatigue_level=lvl_enum,
                confidence=0.85 + random.uniform(0, 0.1),
                valence_prob=v,
                arousal_prob=a,
                dominance_prob=d,
                alert_required=(level >= 2),
                description=desc,
                recommended_action=action,
                timestamp=timestamp,
            )
        classifier.assess = demo_assess

    _simulator = SignalSimulator(config=cfg, seed=None)

    def alert_callback(assessment):
        print(f"🚨 ALERT: {assessment.fatigue_level.name} — {assessment.recommended_action}")

    _engine = InferenceEngine(
        classifier=classifier,
        config=cfg,
        alert_callback=alert_callback,
    )
    _engine.start(signal_source=_simulator, demo_fatigue_level=0)


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/status")
def get_status():
    """Get the most recent fatigue assessment."""
    latest = _engine.get_latest()
    if latest is None:
        return jsonify({"status": "initializing"})
    return jsonify(latest.to_dict())


@app.route("/api/history")
def get_history():
    """Get last N assessments."""
    n = min(int(request.args.get("n", 60)), 120)
    history = _engine.get_history()[-n:]
    return jsonify([a.to_dict() for a in history])


@app.route("/api/trend")
def get_trend():
    """Get fatigue trend analysis."""
    window = int(request.args.get("window", 10))
    trend = _engine.compute_trend(window=window)
    return jsonify(trend)


@app.route("/api/set_level", methods=["POST"])
def set_level():
    """Set the simulated fatigue level for demo purposes."""
    data = request.get_json()
    level = int(data.get("level", 0))
    level = max(0, min(3, level))
    
    if _engine:
        # Utilize the thread-safe level switching implemented in InferenceEngine
        _engine.set_demo_level(level)

    return jsonify({"ok": True, "level": level})


@app.route("/api/stream")
def stream():
    """Server-Sent Events stream for real-time dashboard updates."""
    def event_generator():
        last_ts = 0.0
        while True:
            latest = _engine.get_latest()
            if latest and latest.timestamp and latest.timestamp != last_ts:
                last_ts = latest.timestamp
                data = json.dumps(latest.to_dict())
                yield f"data: {data}\n\n"
            time.sleep(0.5)

    return Response(event_generator(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache",
                             "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    initialize()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
