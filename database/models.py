import json
from werkzeug.security import generate_password_hash, check_password_hash

from database.db import get_conn


def create_user(username, password):
    conn = get_conn()
    cur = conn.cursor()
    password_hash = generate_password_hash(password)

    try:
        cur.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            (username, password_hash)
        )
        conn.commit()
        user_id = cur.lastrowid
    finally:
        conn.close()

    return user_id


def get_user_by_username(username):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE username = ?", (username,))
    row = cur.fetchone()
    conn.close()
    return row


def get_user_by_id(user_id):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE id = ?", (user_id,))
    row = cur.fetchone()
    conn.close()
    return row


def verify_user(username, password):
    user = get_user_by_username(username)
    if user is None:
        return None
    if not check_password_hash(user["password_hash"], password):
        return None
    return user


def create_record(
    user_id,
    video_name,
    video_path,
    dd,
    result,
    explanation,
    attention_plot_path,
):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
    INSERT INTO records (
        user_id,
        video_name,
        video_path,
        dd,
        final_score,
        judge_scores_json,
        stage_scores_json,
        worst_stage,
        worst_stage_name,
        keyframe_paths_json,
        temporal_gate_json,
        uncertainty,
        explanation,
        attention_plot_path
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        user_id,
        video_name,
        video_path,
        float(dd),
        float(result.get("final_score", 0.0)),
        json.dumps(result.get("judge_scores", []), ensure_ascii=False),
        json.dumps(result.get("stage_scores", []), ensure_ascii=False),
        int(result.get("worst_stage", 0)),
        result.get("worst_stage_name", ""),
        json.dumps(result.get("keyframe_paths", []), ensure_ascii=False),
        json.dumps(result.get("temporal_gate", []), ensure_ascii=False),
        float(result.get("uncertainty", 0.0)),
        explanation,
        attention_plot_path,
    ))

    conn.commit()
    record_id = cur.lastrowid
    conn.close()
    return record_id


def get_record_by_id(record_id, user_id):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
    SELECT * FROM records
    WHERE id = ? AND user_id = ?
    """, (record_id, user_id))
    row = cur.fetchone()
    conn.close()
    return row


def get_user_records(user_id):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
    SELECT * FROM records
    WHERE user_id = ?
    ORDER BY id DESC
    """, (user_id,))
    rows = cur.fetchall()
    conn.close()
    return rows


def parse_record(row):
    if row is None:
        return None

    record = dict(row)
    record["judge_scores"] = json.loads(record.get("judge_scores_json") or "[]")
    record["stage_scores"] = json.loads(record.get("stage_scores_json") or "[]")
    record["keyframe_paths"] = json.loads(record.get("keyframe_paths_json") or "[]")
    record["temporal_gate"] = json.loads(record.get("temporal_gate_json") or "[]")
    return record