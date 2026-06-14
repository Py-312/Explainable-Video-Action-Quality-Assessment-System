import os
import uuid
from functools import wraps

from flask import Flask, render_template, request, redirect, url_for, flash, session

from database.db import init_db
from database.models import (
    create_user,
    get_user_by_username,
    verify_user,
    create_record,
    get_record_by_id,
    get_user_records,
    parse_record,
)
from demo.video_utils import extract_video_frames, transcode_to_mp4
from demo.infer_simple import infer_one_sample
from demo.llm_local import LlmExplainer


BASE_DIR = os.path.abspath(os.path.dirname(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_DIR = os.path.join(STATIC_DIR, "uploads")
EXTRACT_DIR = os.path.join(STATIC_DIR, "extract")
KEYFRAME_DIR = os.path.join(STATIC_DIR, "keyframes")
PLOT_DIR = os.path.join(STATIC_DIR, "plots")

for d in [UPLOAD_DIR, EXTRACT_DIR, KEYFRAME_DIR, PLOT_DIR]:
    os.makedirs(d, exist_ok=True)

app = Flask(__name__)
app.config["SECRET_KEY"] = "aqa_project_secret_key_change_me"

init_db()

llm = None


def get_llm():
    global llm
    if llm is None:
        llm = LlmExplainer(
            model_name=os.path.join("llm_models", "Qwen2.5-0.5B-Instruct")
        )
    return llm


def login_required(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            flash("请先登录。", "warning")
            return redirect(url_for("login"))
        return func(*args, **kwargs)
    return wrapper


@app.context_processor
def inject_user():
    return {
        "current_username": session.get("username")
    }


def to_web_path(abs_path):
    abs_path = os.path.abspath(abs_path)
    static_abs = os.path.abspath(STATIC_DIR)
    if abs_path.startswith(static_abs):
        rel = os.path.relpath(abs_path, static_abs).replace("\\", "/")
        return url_for("static", filename=rel)
    return abs_path


@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("home"))
    return redirect(url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        password2 = request.form.get("password2", "").strip()

        if not username or not password:
            flash("用户名和密码不能为空。", "danger")
            return render_template("register.html")

        if password != password2:
            flash("两次输入的密码不一致。", "danger")
            return render_template("register.html")

        if get_user_by_username(username) is not None:
            flash("用户名已存在，请换一个。", "danger")
            return render_template("register.html")

        create_user(username, password)
        flash("注册成功，请登录。", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        user = verify_user(username, password)
        if user is None:
            flash("用户名或密码错误。", "danger")
            return render_template("login.html")

        session["user_id"] = user["id"]
        session["username"] = user["username"]
        flash("登录成功。", "success")
        return redirect(url_for("home"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("已退出登录。", "success")
    return redirect(url_for("login"))


@app.route("/home")
@login_required
def home():
    return render_template("home.html")


@app.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    if request.method == "POST":
        video = request.files.get("video")
        dd_text = request.form.get("dd", "").strip()

        if video is None or video.filename == "":
            flash("请先选择一个视频文件。", "danger")
            return render_template("upload.html")

        try:
            dd = float(dd_text)
        except Exception:
            flash("难度系数 DD 必须是数字。", "danger")
            return render_template("upload.html")

        if dd <= 0:
            flash("难度系数 DD 必须大于 0。", "danger")
            return render_template("upload.html")

        uid = uuid.uuid4().hex
        video_ext = os.path.splitext(video.filename)[1].lower() or ".mp4"
        safe_video_name = f"{uid}{video_ext}"

        # 原始上传视频
        video_save_path = os.path.join(UPLOAD_DIR, safe_video_name)

        # 转码后视频
        transcoded_video_path = os.path.join(UPLOAD_DIR, f"{uid}_transcoded.mp4")

        # 中间结果目录
        extract_dir = os.path.join(EXTRACT_DIR, uid)
        keyframe_dir = os.path.join(KEYFRAME_DIR, uid)
        plot_path = os.path.join(PLOT_DIR, f"{uid}.png")

        try:
            # 1. 保存原始视频
            video.save(video_save_path)

            if not os.path.exists(video_save_path):
                raise RuntimeError("上传后的视频文件不存在。")

            if os.path.getsize(video_save_path) == 0:
                raise RuntimeError("上传后的视频文件大小为 0。")

            # 2. 将任意上传视频转码为标准 mp4
            transcode_to_mp4(video_save_path, transcoded_video_path)

            # 3. 从转码后的视频中抽帧
            extract_video_frames(transcoded_video_path, extract_dir)

            # 4. 对抽帧目录进行统一采样并推理
            result = infer_one_sample(
                frame_dir=extract_dir,
                dd=dd,
                project_root=BASE_DIR,
                save_keyframe_dir=keyframe_dir,
                save_plot_path=plot_path,
            )

            # 5. 补充解释模型需要的信息
            result["dd"] = dd
            result["video_name"] = video.filename

            # 6. 调用千问生成解释
            llm_model = get_llm()
            explanation = llm_model.generate_explanation(result)

            # 7. 保存数据库记录
            record_id = create_record(
                user_id=session["user_id"],
                video_name=video.filename,
                video_path=video_save_path,
                dd=dd,
                result=result,
                explanation=explanation,
                attention_plot_path=plot_path,
            )

            flash("视频评估完成。", "success")
            return redirect(url_for("result", record_id=record_id))

        except Exception as e:
            flash(f"评估失败：{e}", "danger")
            return render_template("upload.html")

    return render_template("upload.html")


@app.route("/result/<int:record_id>")
@login_required
def result(record_id):
    row = get_record_by_id(record_id, session["user_id"])
    if row is None:
        flash("结果不存在或无权访问。", "danger")
        return redirect(url_for("history"))

    record = parse_record(row)
    record["keyframe_web_paths"] = [to_web_path(p) for p in record["keyframe_paths"]]
    record["attention_plot_web_path"] = (
        to_web_path(record["attention_plot_path"])
        if record.get("attention_plot_path") else None
    )

    return render_template("result.html", record=record)


@app.route("/history")
@login_required
def history():
    rows = get_user_records(session["user_id"])
    records = [parse_record(r) for r in rows]
    for r in records:
        r["attention_plot_web_path"] = (
            to_web_path(r["attention_plot_path"])
            if r.get("attention_plot_path") else None
        )
    return render_template("history.html", records=records)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)