import time
from datetime import datetime, timezone
from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from analyzer import detect_brand_impersonation, explain_prediction
from database import get_connection, get_latest_model, init_db, log_scan
from features import extract_features
from retriever import fetch_website
from validator import validate_url

app = Flask(__name__)

MODEL_PATH = Path(__file__).parent / "models" / "phishing_pipeline.joblib"
LOADED_ARTEFACT = None
init_db()


def load_model_artefact():
    global LOADED_ARTEFACT
    if LOADED_ARTEFACT is None and MODEL_PATH.exists():
        LOADED_ARTEFACT = joblib.load(MODEL_PATH)
    return LOADED_ARTEFACT


def get_recent_scans(limit: int = 10) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT scan_id, submitted_url, retrieval_status, http_status_code,
                   predicted_class, confidence_score, response_time_seconds, scan_started_at
            FROM url_scan_history
            ORDER BY scan_id DESC
            LIMIT ?;
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def run_url_analysis(submitted_url: str) -> dict:
    """Execute the full end-to-end automated anti-phishing pipeline."""
    start_perf = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()

    model_meta = get_latest_model()
    model_id = model_meta["model_id"] if model_meta else None
    artefact = load_model_artefact()

    # Step 1: URL Validation & SSRF Security Check (FR2, NFR1)
    is_valid, val_status, val_msg = validate_url(submitted_url)
    if not is_valid:
        elapsed = time.perf_counter() - start_perf
        completed_at = datetime.now(timezone.utc).isoformat()
        log_scan(
            submitted_url=submitted_url,
            scan_started_at=started_at,
            scan_completed_at=completed_at,
            retrieval_status=val_status,
            response_time_seconds=elapsed,
            model_id=model_id,
        )
        return {
            "status": "ERROR",
            "retrieval_status": val_status,
            "message": val_msg,
            "submitted_url": submitted_url,
            "response_time_seconds": round(elapsed, 3),
        }

    # Step 2: Controlled Live Website Retrieval (FR3, NFR2)
    retrieval = fetch_website(val_msg)
    if not retrieval.success:
        elapsed = time.perf_counter() - start_perf
        completed_at = datetime.now(timezone.utc).isoformat()
        log_scan(
            submitted_url=submitted_url,
            scan_started_at=started_at,
            scan_completed_at=completed_at,
            retrieval_status=retrieval.status,
            response_time_seconds=elapsed,
            model_id=model_id,
            http_status_code=retrieval.http_status_code,
        )
        return {
            "status": "INSUFFICIENT_DATA",
            "retrieval_status": retrieval.status,
            "http_status_code": retrieval.http_status_code,
            "message": f"Unable to classify reliably: {retrieval.error_message}",
            "submitted_url": submitted_url,
            "response_time_seconds": round(elapsed, 3),
        }

    # Step 3: Live Feature Extraction (FR4, NFR5)
    ok, features, feat_msg = extract_features(
        url=retrieval.final_url,
        headers=retrieval.headers,
        html_content=retrieval.html_content,
        redirect_count=retrieval.redirect_count,
    )
    if not ok or features is None:
        elapsed = time.perf_counter() - start_perf
        completed_at = datetime.now(timezone.utc).isoformat()
        log_scan(
            submitted_url=submitted_url,
            scan_started_at=started_at,
            scan_completed_at=completed_at,
            retrieval_status="INSUFFICIENT_DATA",
            response_time_seconds=elapsed,
            model_id=model_id,
            http_status_code=retrieval.http_status_code,
        )
        return {
            "status": "INSUFFICIENT_DATA",
            "retrieval_status": "INSUFFICIENT_DATA",
            "http_status_code": retrieval.http_status_code,
            "message": feat_msg,
            "submitted_url": submitted_url,
            "response_time_seconds": round(elapsed, 3),
        }

    # Step 4: Machine Learning Inference (FR5)
    if artefact is None:
        return {
            "status": "ERROR",
            "retrieval_status": "MODEL_MISSING",
            "message": "Trained model not found. Please run train_model.py first.",
            "submitted_url": submitted_url,
            "response_time_seconds": round(time.perf_counter() - start_perf, 3),
        }

    pipeline = artefact["pipeline"]
    feature_cols = artefact["feature_columns"]
    input_df = pd.DataFrame([features])[feature_cols]

    pred_label = int(pipeline.predict(input_df)[0])
    proba = pipeline.predict_proba(input_df)[0]
    confidence = round(float(proba[pred_label]) * 100, 2)
    is_phishing = pred_label == 1

    # Step 4B: Brand Impersonation & Typosquatting Check
    brand_check = detect_brand_impersonation(retrieval.final_url, retrieval.html_content)
    if brand_check["impersonation_detected"] and not is_phishing:
        is_phishing = True
        confidence = max(confidence, 85.0)

    predicted_class = (
        "Potentially Phishing" if is_phishing else "Potentially Legitimate"
    )

    # Step 4C: Explainable AI (XAI) Top Feature Breakdown
    xai_factors = explain_prediction(pipeline, feature_cols, features, is_phishing)

    elapsed = time.perf_counter() - start_perf
    completed_at = datetime.now(timezone.utc).isoformat()

    # Step 5: Store Scan Metadata in SQLite (Table 3.3)
    log_scan(
        submitted_url=submitted_url,
        scan_started_at=started_at,
        scan_completed_at=completed_at,
        retrieval_status="SUCCESS",
        response_time_seconds=elapsed,
        model_id=model_id,
        http_status_code=retrieval.http_status_code,
        predicted_class=predicted_class,
        confidence_score=confidence,
    )

    return {
        "status": "COMPLETED",
        "retrieval_status": "SUCCESS",
        "submitted_url": submitted_url,
        "final_url": retrieval.final_url,
        "http_status_code": retrieval.http_status_code,
        "predicted_class": predicted_class,
        "is_phishing": is_phishing,
        "confidence_score": confidence,
        "model_name": artefact["model_name"],
        "brand_check": brand_check,
        "xai_factors": xai_factors,
        "features": features,
        "response_time_seconds": round(elapsed, 3),
    }


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    submitted_url = ""
    if request.method == "POST":
        submitted_url = request.form.get("url", "").strip()
        result = run_url_analysis(submitted_url)

    recent_scans = get_recent_scans(limit=10)
    model_info = get_latest_model()
    return render_template(
        "index.html",
        result=result,
        submitted_url=submitted_url,
        recent_scans=recent_scans,
        model_info=model_info,
    )


@app.route("/api/scan", methods=["POST"])
def api_scan():
    payload = request.get_json(silent=True) or {}
    submitted_url = str(payload.get("url", "")).strip()
    result = run_url_analysis(submitted_url)
    return jsonify(result)


if __name__ == "__main__":
    init_db()
    load_model_artefact()
    app.run(host="127.0.0.1", port=5000, debug=True)
