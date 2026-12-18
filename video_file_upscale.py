"""Stream a finished video file through an image upscale model.

The node reads the video with ffmpeg one frame at a time, runs each frame
through a ComfyUI upscale model (ESRGAN / SPAN / ClearReality ...), resizes it
to the requested output scale and pipes it straight into an ffmpeg encoder.
The source audio is copied unchanged.

Unlike a VHS meta-batch, nothing is re-queued, so it can sit at the end of a
generation workflow without re-running the generation for every batch, and
memory use stays at one frame regardless of the video's length.  Each frame is
processed on its own, so there is no temporal history to drift.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile

import numpy as np
import torch

import comfy.model_management as model_management
import comfy.utils
import folder_paths


def _ffmpeg_tools() -> tuple[str, str]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError(
            "Upscale Video File needs ffmpeg and ffprobe on PATH.")
    return ffmpeg, ffprobe


def _probe(ffprobe: str, path: str) -> dict:
    out = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries",
         "stream=codec_type,width,height,r_frame_rate,nb_frames",
         "-of", "json", path],
        capture_output=True, text=True, check=True)
    streams = json.loads(out.stdout).get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise RuntimeError("No video stream in %s" % path)
    try:
        frames = int(video.get("nb_frames") or 0)
    except ValueError:
        frames = 0
    return {
        "width": int(video["width"]),
        "height": int(video["height"]),
        "rate": video.get("r_frame_rate") or "24/1",
        "frames": frames,
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
    }


def _even(value: float) -> int:
    return max(2, int(round(value / 2.0)) * 2)


class MiniMaxH3UpscaleVideoFile:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": ("STRING", {"forceInput": True}),
                "upscale_model": ("UPSCALE_MODEL",),
                "output_scale": ("FLOAT", {
                    "default": 2.0, "min": 0.25, "max": 8.0, "step": 0.05,
                    "tooltip": "Final size relative to the source video. A 4x model "
                               "with 2.0 upscales 4x, then resizes down to 2x."}),
                "crf": ("INT", {
                    "default": 17, "min": 0, "max": 51,
                    "tooltip": "x264 quality; lower is better and larger."}),
                "preset": (["medium", "slow", "fast", "veryfast"],),
                "filename_prefix": ("STRING", {"default": "upscaled/REF2V_2x"}),
                "enabled": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Off passes the source path straight through."}),
                "resize_method": (["bicubic", "lanczos"], {
                    "default": "bicubic",
                    "tooltip": "How the model output is resized to output_scale. bicubic runs "
                               "antialiased on the GPU; lanczos runs on the CPU and is "
                               "about 4x slower overall."}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    FUNCTION = "upscale"
    OUTPUT_NODE = True
    CATEGORY = "MiniMax H3/Chain"

    def upscale(self, video_path, upscale_model, output_scale, crf, preset,
                filename_prefix, enabled, resize_method="bicubic"):
        video_path = (video_path or "").strip().strip('"')
        if not enabled:
            return {"ui": {"text": [video_path]}, "result": (video_path,)}
        if not os.path.isfile(video_path):
            raise FileNotFoundError("Video not found: %s" % video_path)

        ffmpeg, ffprobe = _ffmpeg_tools()
        info = _probe(ffprobe, video_path)
        src_w, src_h = info["width"], info["height"]
        dst_w, dst_h = _even(src_w * output_scale), _even(src_h * output_scale)

        out_dir, name, counter, _sub, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory(), dst_w, dst_h)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "%s_%05d.mp4" % (name, counter))
        while os.path.exists(out_path):
            counter += 1
            out_path = os.path.join(out_dir, "%s_%05d.mp4" % (name, counter))

        device = upscale_model.patcher.load_device
        model_scale = float(getattr(upscale_model, "scale", 1.0) or 1.0)
        memory_required = (512 * 512 * 3) * 4 * max(model_scale, 1.0) * 384.0
        memory_required += src_w * src_h * 3 * 4
        model_management.load_models_gpu(
            [upscale_model.patcher], memory_required=memory_required,
            force_full_load=True)

        print("[H3 Upscale Video File] %s: %dx%d -> %dx%d with %gx model, %s frames"
              % (os.path.basename(video_path), src_w, src_h, dst_w, dst_h,
                 model_scale, info["frames"] or "?"))

        decoder = subprocess.Popen(
            [ffmpeg, "-v", "error", "-i", video_path, "-map", "0:v:0",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            bufsize=src_w * src_h * 3 * 4)
        enc_log = tempfile.TemporaryFile()
        encode_cmd = [
            ffmpeg, "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "%dx%d" % (dst_w, dst_h), "-r", info["rate"], "-i", "-",
            "-i", video_path, "-map", "0:v:0"]
        if info["has_audio"]:
            encode_cmd += ["-map", "1:a?", "-c:a", "copy"]
        encode_cmd += [
            "-c:v", "libx264", "-preset", preset, "-crf", str(int(crf)),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path]
        encoder = subprocess.Popen(
            encode_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=enc_log)

        frame_bytes = src_w * src_h * 3
        pbar = comfy.utils.ProgressBar(info["frames"] or 1)
        tile, overlap = None, 32
        done = 0
        ok = False
        try:
            while True:
                model_management.throw_exception_if_processing_interrupted()
                raw = decoder.stdout.read(frame_bytes)
                if not raw or len(raw) < frame_bytes:
                    break
                frame = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                frame = frame.view(1, src_h, src_w, 3).movedim(-1, 1)
                frame = frame.to(device).float() / 255.0
                # Whole frame first; on OOM fall back to tiles, halving them as needed.
                while True:
                    try:
                        if tile is None:
                            up = upscale_model(frame)
                        else:
                            up = comfy.utils.tiled_scale(
                                frame, lambda a: upscale_model(a.float()),
                                tile_x=tile, tile_y=tile, overlap=overlap,
                                upscale_amount=model_scale, output_device=device)
                        break
                    except Exception as exc:
                        model_management.raise_non_oom(exc)
                        tile = 512 if tile is None else tile // 2
                        if tile < 128:
                            raise
                up = up.clamp(0.0, 1.0)
                if up.shape[-1] != dst_w or up.shape[-2] != dst_h:
                    if resize_method == "lanczos":
                        up = comfy.utils.common_upscale(
                            up.cpu(), dst_w, dst_h, "lanczos", "disabled")
                    else:
                        up = torch.nn.functional.interpolate(
                            up, size=(dst_h, dst_w), mode="bicubic", antialias=True)
                out = (up[0].movedim(0, -1).float().clamp(0.0, 1.0) * 255.0
                       ).round_().to(torch.uint8).cpu().numpy()
                encoder.stdin.write(np.ascontiguousarray(out).tobytes())
                done += 1
                pbar.update_absolute(done, info["frames"] or done)
            encoder.stdin.close()
            code = encoder.wait()
            if code != 0:
                enc_log.seek(0)
                raise RuntimeError("ffmpeg encode failed (%s): %s" % (
                    code, enc_log.read().decode("utf-8", "replace")[-1500:]))
            if done == 0:
                raise RuntimeError("No frames could be read from %s" % video_path)
            ok = True
        finally:
            for proc in (decoder, encoder):
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            enc_log.close()
            if not ok and os.path.exists(out_path):
                try:
                    os.remove(out_path)
                except OSError:
                    pass

        print("[H3 Upscale Video File] wrote %d frames -> %s" % (done, out_path))
        return {"ui": {"text": [out_path]}, "result": (out_path,)}


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3UpscaleVideoFile": MiniMaxH3UpscaleVideoFile,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3UpscaleVideoFile": "MiniMax H3 Upscale Video File (model, per-frame)",
}
