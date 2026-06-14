import os
import shutil
import subprocess


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def check_ffmpeg():
    """
    检查系统是否安装了 ffmpeg
    """
    return shutil.which("ffmpeg") is not None


def run_cmd(cmd):
    """
    执行命令并返回结果
    """
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    return result


def transcode_to_mp4(input_path, output_path):
    """
    使用 ffmpeg 将任意视频转码为标准 mp4(H.264 + yuv420p)
    """
    if not check_ffmpeg():
        raise RuntimeError("系统未检测到 ffmpeg，请先安装 ffmpeg，并加入环境变量 PATH。")

    ensure_dir(os.path.dirname(output_path))

    if not os.path.exists(input_path):
        raise RuntimeError(f"输入视频不存在: {input_path}")

    if os.path.getsize(input_path) == 0:
        raise RuntimeError("输入视频大小为 0，无法转码。")

    cmd = [
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        output_path
    ]

    print("[FFMPEG] 转码命令:", " ".join(cmd))
    result = run_cmd(cmd)

    print("[FFMPEG] 转码返回码:", result.returncode)
    if result.returncode != 0:
        print("[FFMPEG] 转码 stderr:\n", result.stderr)
        raise RuntimeError("视频转码失败，请检查 ffmpeg 是否安装正确，或视频文件是否损坏。")

    if not os.path.exists(output_path):
        raise RuntimeError("视频转码失败，未生成输出 mp4 文件。")

    if os.path.getsize(output_path) == 0:
        raise RuntimeError("视频转码失败，输出 mp4 文件大小为 0。")

    print(f"[FFMPEG] 转码成功: {output_path}")
    return output_path


def extract_video_frames(video_path, out_dir, fps=None, max_frames=None):
    """
    使用 ffmpeg 直接抽帧，不依赖 OpenCV 解码
    """
    if not check_ffmpeg():
        raise RuntimeError("系统未检测到 ffmpeg，请先安装 ffmpeg，并加入环境变量 PATH。")

    ensure_dir(out_dir)

    if not os.path.exists(video_path):
        raise RuntimeError(f"待抽帧视频不存在: {video_path}")

    if os.path.getsize(video_path) == 0:
        raise RuntimeError("待抽帧视频大小为 0，无法抽帧。")

    out_pattern = os.path.join(out_dir, "%05d.jpg")

    cmd = ["ffmpeg", "-y", "-i", video_path]

    if fps is not None:
        cmd.extend(["-vf", f"fps={fps}"])

    if max_frames is not None:
        cmd.extend(["-frames:v", str(max_frames)])

    cmd.append(out_pattern)

    print("[FFMPEG] 抽帧命令:", " ".join(cmd))
    result = run_cmd(cmd)

    print("[FFMPEG] 抽帧返回码:", result.returncode)
    if result.returncode != 0:
        print("[FFMPEG] 抽帧 stderr:\n", result.stderr)
        raise RuntimeError("ffmpeg 抽帧失败，请检查视频是否可被 ffmpeg 正常解码。")

    frame_files = sorted(
        [
            os.path.join(out_dir, x)
            for x in os.listdir(out_dir)
            if x.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
    )

    print(f"[FFMPEG] 抽帧完成，共生成 {len(frame_files)} 帧")

    if len(frame_files) == 0:
        raise RuntimeError("视频抽帧失败，没有提取到任何帧。请检查视频格式是否受支持。")

    return frame_files