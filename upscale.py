#!/usr/bin/env python3
"""Local GPU-accelerated AI image upscaler (CLI + interactive mode)."""

from __future__ import annotations

import argparse
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from PIL import Image, ImageColor, ImageOps

Image.MAX_IMAGE_PIXELS = None

APP_DIR = Path(__file__).resolve().parent
BIN_DIR = APP_DIR / "bin"
REALESRGAN_EXE = BIN_DIR / ("realesrgan-ncnn-vulkan.exe" if os.name == "nt" else "realesrgan-ncnn-vulkan")
REALESRGAN_WIN_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/"
    "realesrgan-ncnn-vulkan-20220424-windows.zip"
)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

# Keep realesrgan-ncnn-vulkan intermediate outputs well below its 32-bit buffer limit (~2.14 GB)
MAX_PASS_OUTPUT_PIXELS_RGB = 240_000_000
MAX_PASS_OUTPUT_PIXELS_RGBA = 180_000_000

# ISO paper / poster presets in millimeters (portrait: width, height)
PAPER_PRESETS_MM: dict[str, tuple[float, float]] = {
    "a0": (841.0, 1189.0),
    "a1": (594.0, 841.0),
    "a2": (420.0, 594.0),
    "a3": (297.0, 420.0),
    "a4": (210.0, 297.0),
    "a5": (148.0, 210.0),
    "letter": (215.9, 279.4),
    "50x70": (500.0, 700.0),
    "70x100": (700.0, 1000.0),
}

# Screen presets in pixels (landscape: width, height)
SCREEN_PRESETS_PX: dict[str, tuple[int, int]] = {
    "2k": (2560, 1440),
    "4k": (3840, 2160),
    "8k": (7680, 4320),
}

MODELS: dict[str, tuple[str, int, str]] = {
    "photo": ("realesrgan-x4plus", 4, "Best for photos, prints, posters, and fine textures"),
    "anime": ("realesrgan-x4plus-anime", 4, "Best for anime, cartoons, and clean line-art"),
    "fast": ("realesr-animevideov3", 4, "Faster lightweight model for clean graphics"),
}


@dataclass(frozen=True)
class UpscaleConfig:
    mode: str  # "scale", "preset", "size"
    scale: Optional[float] = None
    preset: Optional[str] = None
    size: Optional[tuple[int, int]] = None
    dpi: int = 300
    fit: str = "crop"  # "crop", "contain", "pad", "stretch"
    orientation: str = "auto"  # "auto", "portrait", "landscape"
    model: str = "photo"
    output_format: str = "png"  # "png", "jpg", "webp"
    quality: int = 95
    bg_color: str = "#ffffff"
    gpu: Optional[int] = 0
    tile: int = 512
    output_dir: Optional[Path] = None
    suffix: Optional[str] = None
    overwrite: bool = False
    recursive: bool = False


def parse_size(value: str) -> tuple[int, int]:
    parts = value.lower().replace("×", "x").split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid size '{value}'. Expected WIDTHxHEIGHT (e.g. 3840x2160).")
    w, h = int(parts[0].strip()), int(parts[1].strip())
    if w <= 0 or h <= 0:
        raise ValueError("Width and height must be positive integers.")
    return w, h


def resolve_preset_size(
    preset: str, dpi: int, src_size: tuple[int, int], orientation: str = "auto"
) -> tuple[int, int]:
    key = preset.lower()
    if key in PAPER_PRESETS_MM:
        w_mm, h_mm = PAPER_PRESETS_MM[key]
        base_w = round(w_mm / 25.4 * dpi)
        base_h = round(h_mm / 25.4 * dpi)
    elif key in SCREEN_PRESETS_PX:
        base_w, base_h = SCREEN_PRESETS_PX[key]
    else:
        valid = ", ".join(sorted(list(PAPER_PRESETS_MM) + list(SCREEN_PRESETS_PX)))
        raise ValueError(f"Unknown preset '{preset}'. Available: {valid}")

    short_side, long_side = min(base_w, base_h), max(base_w, base_h)
    if orientation == "portrait":
        return short_side, long_side
    if orientation == "landscape":
        return long_side, short_side
    # auto: match source orientation
    src_w, src_h = src_size
    if src_w > src_h:
        return long_side, short_side
    return short_side, long_side


def compute_target_and_scale(
    src_size: tuple[int, int], cfg: UpscaleConfig
) -> tuple[tuple[int, int], float]:
    """Return ((target_w, target_h), required_uniform_scale) for the image."""
    src_w, src_h = src_size
    if cfg.mode == "scale":
        if cfg.scale is None or cfg.scale <= 0:
            raise ValueError("Scale must be a positive number.")
        return (max(1, round(src_w * cfg.scale)), max(1, round(src_h * cfg.scale))), cfg.scale

    if cfg.mode == "preset":
        assert cfg.preset is not None
        target_w, target_h = resolve_preset_size(cfg.preset, cfg.dpi, src_size, cfg.orientation)
    elif cfg.mode == "size":
        assert cfg.size is not None
        target_w, target_h = cfg.size
    else:
        raise ValueError(f"Unsupported mode: {cfg.mode}")

    if cfg.fit == "contain":
        factor = min(target_w / src_w, target_h / src_h)
        out_w = max(1, round(src_w * factor))
        out_h = max(1, round(src_h * factor))
        return (out_w, out_h), factor
    if cfg.fit == "pad":
        factor = min(target_w / src_w, target_h / src_h)
        return (target_w, target_h), factor
    # "crop" or "stretch" need at least max scale ratio so nothing gets stretched up
    factor = max(target_w / src_w, target_h / src_h)
    return (target_w, target_h), factor


def compute_ai_passes(required_scale: float, model_scale: int = 4, max_passes: int = 3) -> int:
    """Choose the minimum AI passes so the final resize is always a crisp downsample."""
    if required_scale <= 1.01:
        return 0
    # Avoid an extra full pass when already within 5% of target resolution
    effective_scale = required_scale / 1.05
    if effective_scale <= 1.0:
        return 1
    passes = math.ceil(math.log(effective_scale, model_scale))
    return max(1, min(passes, max_passes))


def compute_safe_pass_input_size(
    cur_size: tuple[int, int],
    src_size: tuple[int, int],
    target_size: tuple[int, int],
    model_scale: int,
    is_final_pass: bool,
    keep_alpha: bool = False,
) -> tuple[int, int]:
    """Ensure the next AI pass stays within safe memory limits and avoids excessive overshoot."""
    cur_w, cur_h = cur_size
    proj_w = cur_w * model_scale
    proj_h = cur_h * model_scale
    shrink = 1.0

    # On the final pass, avoid generating >2x target (e.g. 3.5x on 3-pass small screenshots);
    # pre-scale to ~1.5x target so the final AI pass + Lanczos stays fast and crisp without
    # shrinking below the original source resolution.
    if is_final_pass and proj_w > target_size[0] * 2.0 and proj_h > target_size[1] * 2.0:
        overshoot_shrink = max(
            (target_size[0] * 1.5) / proj_w,
            (target_size[1] * 1.5) / proj_h,
        )
        min_keep_src = max(src_size[0] / cur_w, src_size[1] / cur_h)
        shrink = min(shrink, max(overshoot_shrink, min_keep_src))

    max_pixels = MAX_PASS_OUTPUT_PIXELS_RGBA if keep_alpha else MAX_PASS_OUTPUT_PIXELS_RGB
    if proj_w * proj_h > max_pixels:
        limit_shrink = math.sqrt(max_pixels / (proj_w * proj_h))
        shrink = min(shrink, limit_shrink)
        return max(1, math.floor(cur_w * shrink)), max(1, math.floor(cur_h * shrink))

    if shrink >= 0.995:
        return cur_size
    return max(1, round(cur_w * shrink)), max(1, round(cur_h * shrink))


def has_transparency(im: Image.Image) -> bool:
    if im.mode in ("RGBA", "LA"):
        alpha = im.getchannel("A")
        return alpha.getextrema()[0] < 255
    if im.mode == "P" and "transparency" in im.info:
        return True
    return False


def center_crop_to_ratio(im: Image.Image, target_w: int, target_h: int) -> Image.Image:
    w, h = im.size
    target_ratio = target_w / target_h
    src_ratio = w / h
    if abs(src_ratio - target_ratio) < 1e-6:
        return im
    if src_ratio > target_ratio:
        new_w = max(1, round(h * target_ratio))
        left = (w - new_w) // 2
        return im.crop((left, 0, left + new_w, h))
    new_h = max(1, round(w / target_ratio))
    top = (h - new_h) // 2
    return im.crop((0, top, w, top + new_h))


def precrop_with_margin(im: Image.Image, target_w: int, target_h: int, margin: int = 16) -> Image.Image:
    """Trim unused borders between multi-pass runs while keeping a small edge margin."""
    w, h = im.size
    target_ratio = target_w / target_h
    src_ratio = w / h
    if src_ratio > target_ratio:
        desired_w = min(w, round(h * target_ratio) + 2 * margin)
        if desired_w < w:
            left = (w - desired_w) // 2
            return im.crop((left, 0, left + desired_w, h))
    elif src_ratio < target_ratio:
        desired_h = min(h, round(w / target_ratio) + 2 * margin)
        if desired_h < h:
            top = (h - desired_h) // 2
            return im.crop((0, top, w, top + desired_h))
    return im


def finalize_geometry(
    im: Image.Image,
    target_size: tuple[int, int],
    fit: str,
    bg_color: str,
    keep_alpha: bool,
) -> Image.Image:
    target_w, target_h = target_size
    if fit == "crop":
        im = center_crop_to_ratio(im, target_w, target_h)
        if im.size != (target_w, target_h):
            im = im.resize((target_w, target_h), Image.Resampling.LANCZOS)
        return im

    if fit == "pad":
        src_w, src_h = im.size
        factor = min(target_w / src_w, target_h / src_h)
        new_w = max(1, round(src_w * factor))
        new_h = max(1, round(src_h * factor))
        resized = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
        rgb = ImageColor.getrgb(bg_color)
        mode = "RGBA" if keep_alpha else "RGB"
        fill = (*rgb[:3], 255) if mode == "RGBA" else rgb[:3]
        canvas = Image.new(mode, (target_w, target_h), fill)
        offset = ((target_w - new_w) // 2, (target_h - new_h) // 2)
        if resized.mode == "RGBA":
            canvas.paste(resized, offset, resized)
        else:
            canvas.paste(resized, offset)
        return canvas

    # "contain" (target_size already adjusted to aspect ratio) or "stretch"
    if im.size != (target_w, target_h):
        im = im.resize((target_w, target_h), Image.Resampling.LANCZOS)
    return im


def ensure_realesrgan() -> Path:
    if REALESRGAN_EXE.exists():
        return REALESRGAN_EXE

    if os.name != "nt":
        raise RuntimeError(
            f"realesrgan-ncnn-vulkan not found at {REALESRGAN_EXE}. "
            "Please install it into the bin/ folder."
        )

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = BIN_DIR / "realesrgan.zip"
    print("First-time setup: downloading Real-ESRGAN Vulkan engine (~45 MB)...")

    def _progress(blocks: int, block_size: int, total: int) -> None:
        if total > 0:
            pct = min(100.0, blocks * block_size * 100.0 / total)
            print(f"\r  Downloading... {pct:5.1f}%", end="", flush=True)

    try:
        urllib.request.urlretrieve(REALESRGAN_WIN_URL, zip_path, reporthook=_progress)
        print()
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(BIN_DIR)
    finally:
        if zip_path.exists():
            zip_path.unlink()

    if not REALESRGAN_EXE.exists():
        raise RuntimeError(f"Download completed, but {REALESRGAN_EXE} was not found.")

    # Remove bundled demo media to keep bin/ tidy
    for junk in ("input.jpg", "input2.jpg", "onepiece_demo.mp4"):
        p = BIN_DIR / junk
        if p.exists():
            p.unlink()

    print(f"Engine installed at {BIN_DIR}")
    return REALESRGAN_EXE


def list_vulkan_gpus() -> list[str]:
    exe = ensure_realesrgan()
    with tempfile.TemporaryDirectory() as td:
        tiny = Path(td) / "probe.png"
        out = Path(td) / "out.png"
        Image.new("RGB", (8, 8), (0, 0, 0)).save(tiny)
        proc = subprocess.run(
            [str(exe), "-i", str(tiny), "-o", str(out), "-n", "realesr-animevideov3", "-s", "2", "-v"],
            capture_output=True,
            text=True,
        )
    lines = (proc.stdout + "\n" + proc.stderr).splitlines()
    gpus: list[str] = []
    seen = set()
    for line in lines:
        s = line.strip()
        if s.startswith("[") and "queueC=" in s:
            label = s.split("]", 1)[0] + "]"
            if label not in seen:
                seen.add(label)
                gpus.append(label)
    return gpus


def run_realesrgan_pass(
    exe: Path,
    src_png: Path,
    dst_png: Path,
    model_name: str,
    scale: int,
    gpu: Optional[int],
    tile: int,
) -> None:
    cmd = [
        str(exe),
        "-i",
        str(src_png),
        "-o",
        str(dst_png),
        "-n",
        model_name,
        "-s",
        str(scale),
        "-t",
        str(tile),
        "-f",
        "png",
    ]
    if gpu is not None:
        cmd.extend(["-g", str(gpu)])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not dst_png.exists():
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"Real-ESRGAN failed (exit {proc.returncode}): {detail}")


def collect_images(paths: Iterable[Path], recursive: bool = False) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = raw.expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Path not found: {raw}")
        if p.is_file():
            if p.suffix.lower() in SUPPORTED_EXTENSIONS and p not in seen:
                seen.add(p)
                files.append(p)
        elif p.is_dir():
            iterator = p.rglob("*") if recursive else p.iterdir()
            for child in sorted(iterator):
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                    # Skip our own default 'upscaled' output folder when scanning a directory
                    if "upscaled" in child.relative_to(p).parts[:-1]:
                        continue
                    resolved = child.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        files.append(resolved)
    return files


def build_output_path(src: Path, cfg: UpscaleConfig) -> Path:
    ext = ".jpg" if cfg.output_format == "jpg" else f".{cfg.output_format}"
    if cfg.suffix is not None:
        tag = cfg.suffix
    elif cfg.mode == "preset" and cfg.preset:
        tag = f"_{cfg.preset.upper()}_{cfg.dpi}dpi"
    elif cfg.mode == "scale" and cfg.scale is not None:
        scale_str = f"{cfg.scale:g}"
        tag = f"_{scale_str}x"
    elif cfg.mode == "size" and cfg.size:
        tag = f"_{cfg.size[0]}x{cfg.size[1]}"
    else:
        tag = "_upscaled"

    out_dir = cfg.output_dir.expanduser().resolve() if cfg.output_dir else (src.parent / "upscaled")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{src.stem}{tag}{ext}"


def save_output_image(im: Image.Image, out_path: Path, cfg: UpscaleConfig) -> None:
    fmt = cfg.output_format.lower()
    if fmt == "jpg":
        if im.mode == "RGBA":
            bg = Image.new("RGB", im.size, ImageColor.getrgb(cfg.bg_color)[:3])
            bg.paste(im, mask=im.getchannel("A"))
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        im.save(
            out_path,
            format="JPEG",
            quality=cfg.quality,
            subsampling=0,
            optimize=True,
            dpi=(cfg.dpi, cfg.dpi),
        )
    elif fmt == "png":
        im.save(out_path, format="PNG", dpi=(cfg.dpi, cfg.dpi), compress_level=6)
    elif fmt == "webp":
        lossless = cfg.quality >= 100
        im.save(
            out_path,
            format="WEBP",
            quality=cfg.quality,
            lossless=lossless,
            method=6,
        )
    else:
        raise ValueError(f"Unsupported output format: {fmt}")


def upscale_image(src: Path, cfg: UpscaleConfig, exe: Optional[Path] = None) -> tuple[Path, tuple[int, int], float]:
    t0 = time.perf_counter()
    out_path = build_output_path(src, cfg)
    if out_path.exists() and not cfg.overwrite:
        raise FileExistsError(f"Output already exists (use --overwrite): {out_path}")

    with Image.open(src) as raw:
        im = ImageOps.exif_transpose(raw)
        keep_alpha = has_transparency(im) and cfg.output_format != "jpg"
        im = im.convert("RGBA" if keep_alpha else "RGB")
        src_size = im.size

        target_size, required_scale = compute_target_and_scale(src_size, cfg)
        model_name, model_scale, _ = MODELS[cfg.model]
        passes = compute_ai_passes(required_scale, model_scale=model_scale)

        if passes == 0:
            final = finalize_geometry(im, target_size, cfg.fit, cfg.bg_color, keep_alpha)
        else:
            if exe is None:
                exe = ensure_realesrgan()
            with tempfile.TemporaryDirectory(prefix="local_upscaler_") as td:
                td_path = Path(td)
                cur_png = td_path / "pass_0.png"
                im.save(cur_png, format="PNG", compress_level=1)

                for i in range(1, passes + 1):
                    with Image.open(cur_png) as cur_im:
                        safe_size = compute_safe_pass_input_size(
                            cur_size=cur_im.size,
                            src_size=src_size,
                            target_size=target_size,
                            model_scale=model_scale,
                            is_final_pass=(i == passes),
                            keep_alpha=keep_alpha,
                        )
                        if safe_size != cur_im.size:
                            scaled_png = td_path / f"pass_{i - 1}_prescaled.png"
                            cur_im.resize(safe_size, Image.Resampling.LANCZOS).save(
                                scaled_png, format="PNG", compress_level=1
                            )
                            cur_png = scaled_png

                    next_png = td_path / f"pass_{i}.png"
                    run_realesrgan_pass(
                        exe=exe,
                        src_png=cur_png,
                        dst_png=next_png,
                        model_name=model_name,
                        scale=model_scale,
                        gpu=cfg.gpu,
                        tile=cfg.tile,
                    )
                    # Between passes in crop mode, trim discarded margins to speed up the next pass
                    if i < passes and cfg.mode in ("preset", "size") and cfg.fit == "crop":
                        with Image.open(next_png) as mid:
                            trimmed = precrop_with_margin(mid, target_size[0], target_size[1], margin=16)
                            if trimmed.size != mid.size:
                                trimmed_png = td_path / f"pass_{i}_trimmed.png"
                                trimmed.save(trimmed_png, format="PNG", compress_level=1)
                                next_png = trimmed_png
                    cur_png = next_png

                with Image.open(cur_png) as upscaled:
                    upscaled = upscaled.convert("RGBA" if keep_alpha else "RGB")
                    final = finalize_geometry(upscaled, target_size, cfg.fit, cfg.bg_color, keep_alpha)

        save_output_image(final, out_path, cfg)
        elapsed = time.perf_counter() - t0
        return out_path, final.size, elapsed


def parse_user_paths(raw_input: str) -> list[Path]:
    text = raw_input.strip()
    if not text:
        return []
    single = text.strip('"').strip("'")
    if single and Path(single).expanduser().exists():
        return [Path(single)]
    # Strip stray outer quotes from Windows drag-and-drop while keeping spaces inside quoted paths
    try:
        tokens = shlex.split(text, posix=False)
    except ValueError:
        tokens = [text]
    cleaned: list[Path] = []
    for tok in tokens:
        t = tok.strip().strip('"').strip("'")
        if t:
            cleaned.append(Path(t))
    return cleaned


def _prompt(question: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    ans = input(f"{question}{suffix}: ").strip()
    return ans if ans else default


def run_interactive(initial_paths: Optional[list[Path]] = None) -> int:
    print("=" * 60)
    print("  Local AI Image Upscaler (Real-ESRGAN Vulkan)")
    print("=" * 60)
    print("Tip: You can drag & drop a file or folder right into this window.\n")

    pending_paths = list(initial_paths) if initial_paths else None

    while True:
        if pending_paths is not None:
            paths = pending_paths
            pending_paths = None
        else:
            raw_paths = input("Path to image(s) or folder (or 'q' to quit): ").strip()
            if raw_paths.lower() in ("q", "quit", "exit"):
                return 0
            paths = parse_user_paths(raw_paths)
        try:
            images = collect_images(paths, recursive=False)
        except FileNotFoundError as exc:
            print(f"  Error: {exc}\n")
            continue

        if not images:
            print("  No supported images found at that path.\n")
            continue

        print(f"\nFound {len(images)} image(s):")
        for img in images[:5]:
            with Image.open(img) as im:
                print(f"  - {img.name} ({im.size[0]}x{im.size[1]})")
        if len(images) > 5:
            print(f"  ... and {len(images) - 5} more")

        print("\nChoose target upscale mode:")
        print("  1) Scale factor (e.g. 2x, 4x, 8x)")
        print("  2) Print / screen preset (A4, A3, A2, A1, A0, 4K, 8K)")
        print("  3) Exact pixel dimensions (e.g. 3840x2160)")
        choice = _prompt("Selection", "1")

        mode = "scale"
        scale: Optional[float] = None
        preset: Optional[str] = None
        size: Optional[tuple[int, int]] = None
        dpi = 300
        fit = "crop"

        if choice == "2":
            mode = "preset"
            print("  Available presets: A4, A3, A2, A1, A0, Letter, 50x70, 70x100, 2K, 4K, 8K")
            preset = _prompt("Preset", "A1").lower()
            if preset in PAPER_PRESETS_MM:
                dpi = int(_prompt("Print DPI (300=best, 150=poster distance)", "300"))
            print("  Aspect fit: 1) crop (fill exact size)  2) contain (keep ratio)  3) pad (add border)")
            fit_map = {"1": "crop", "2": "contain", "3": "pad"}
            fit = fit_map.get(_prompt("Fit mode", "1"), "crop")
        elif choice == "3":
            mode = "size"
            size = parse_size(_prompt("Target size WIDTHxHEIGHT", "3840x2160"))
            print("  Aspect fit: 1) crop  2) contain  3) pad  4) stretch")
            fit_map = {"1": "crop", "2": "contain", "3": "pad", "4": "stretch"}
            fit = fit_map.get(_prompt("Fit mode", "1"), "crop")
        else:
            mode = "scale"
            scale_str = _prompt("Scale factor (e.g. 2, 4, 8)", "4").lower().rstrip("x")
            scale = float(scale_str)

        print("\nModel: 1) photo (best for photos/prints/textures)  2) anime (line-art)  3) fast")
        model_map = {"1": "photo", "2": "anime", "3": "fast"}
        model = model_map.get(_prompt("Model", "1"), "photo")

        fmt = _prompt("Output format (png / jpg / webp)", "png").lower()
        if fmt == "jpeg":
            fmt = "jpg"
        if fmt not in ("png", "jpg", "webp"):
            fmt = "png"

        quality = 95
        if fmt in ("jpg", "webp"):
            quality = int(_prompt("Quality (1-100)", "95"))

        out_dir_raw = _prompt("Output folder (blank = 'upscaled' next to source)", "")
        out_dir = Path(out_dir_raw.strip().strip('"')) if out_dir_raw else None

        cfg = UpscaleConfig(
            mode=mode,
            scale=scale,
            preset=preset,
            size=size,
            dpi=dpi,
            fit=fit,
            model=model,
            output_format=fmt,
            quality=quality,
            output_dir=out_dir,
            overwrite=True,
        )

        print()
        process_batch(images, cfg)
        print()
        again = _prompt("Upscale more images? (y/n)", "n").lower()
        if again not in ("y", "yes"):
            return 0


def process_batch(images: list[Path], cfg: UpscaleConfig) -> int:
    exe = ensure_realesrgan()
    failures = 0
    total = len(images)
    for idx, img in enumerate(images, 1):
        try:
            with Image.open(img) as probe:
                src_w, src_h = ImageOps.exif_transpose(probe).size
            target_size, req_scale = compute_target_and_scale((src_w, src_h), cfg)
            _, model_scale, _ = MODELS[cfg.model]
            passes = compute_ai_passes(req_scale, model_scale=model_scale)
            print(
                f"[{idx}/{total}] {img.name} ({src_w}x{src_h}) -> "
                f"{target_size[0]}x{target_size[1]} ({passes} AI pass{'es' if passes != 1 else ''})...",
                end=" ",
                flush=True,
            )
            out_path, final_size, elapsed = upscale_image(img, cfg, exe=exe)
            mb = out_path.stat().st_size / (1024 * 1024)
            print(f"done in {elapsed:.1f}s -> {out_path.name} ({final_size[0]}x{final_size[1]}, {mb:.1f} MB)")
        except Exception as exc:
            failures += 1
            print(f"FAILED: {exc}")
    if total > 0 and failures == 0:
        sample_dir = build_output_path(images[0], cfg).parent
        print(f"\nAll {total} image(s) saved in: {sample_dir}")
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="upscale",
        description="High-quality local GPU image upscaler powered by Real-ESRGAN (Vulkan).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  upscale                                         (interactive mode)\n"
            '  upscale "C:\\pics\\folder" --preset A1 --dpi 300 --format png\n'
            '  upscale photo.webp --scale 4 --format jpg --quality 95\n'
            '  upscale a.png b.webp --size 3840x2160 --fit crop --output ./out\n'
        ),
    )
    p.add_argument("inputs", nargs="*", type=Path, help="Image file(s) or folder(s) to upscale.")

    target = p.add_mutually_exclusive_group()
    target.add_argument("-s", "--scale", type=float, help="Scale multiplier (e.g. 2, 4, 8).")
    target.add_argument(
        "-p",
        "--preset",
        choices=sorted(list(PAPER_PRESETS_MM) + list(SCREEN_PRESETS_PX)),
        type=str.lower,
        help="Target print/screen preset (a0-a5, letter, 50x70, 70x100, 2k, 4k, 8k).",
    )
    target.add_argument("--size", type=str, help="Exact target pixel size WIDTHxHEIGHT (e.g. 3840x2160).")

    p.add_argument("--dpi", type=int, default=300, help="Print DPI for paper presets & metadata (default: 300).")
    p.add_argument(
        "--fit",
        choices=["crop", "contain", "pad", "stretch"],
        default="crop",
        help="How to handle aspect-ratio differences for --preset/--size (default: crop).",
    )
    p.add_argument(
        "--orientation",
        choices=["auto", "portrait", "landscape"],
        default="auto",
        help="Orientation for presets (default: auto matches each image).",
    )
    p.add_argument(
        "-m",
        "--model",
        choices=list(MODELS.keys()),
        default="photo",
        help="AI model: photo (default, best quality), anime, or fast.",
    )
    p.add_argument(
        "-f",
        "--format",
        dest="output_format",
        choices=["png", "jpg", "webp"],
        default="png",
        help="Output image format (default: png).",
    )
    p.add_argument("-q", "--quality", type=int, default=95, help="JPG/WebP quality 1-100 (default: 95).")
    p.add_argument("--bg", default="#ffffff", help="Background color for --fit pad or JPG alpha (default: #ffffff).")
    p.add_argument("-o", "--output", type=Path, help="Output directory (default: 'upscaled/' next to input).")
    p.add_argument("--suffix", type=str, default=None, help="Custom filename suffix (default: auto from preset/scale).")
    p.add_argument("-r", "--recursive", action="store_true", help="Include subfolders when given a directory.")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")
    p.add_argument("-g", "--gpu", type=int, default=0, help="Vulkan GPU index (default: 0).")
    p.add_argument("--tile", type=int, default=512, help="Tile size for GPU memory control (default: 512).")
    p.add_argument("-i", "--interactive", action="store_true", help="Launch interactive prompts (even when paths are provided).")
    p.add_argument("--list-gpus", action="store_true", help="List detected Vulkan GPUs and exit.")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_gpus:
        gpus = list_vulkan_gpus()
        if gpus:
            print("Detected Vulkan GPUs:")
            for g in gpus:
                print(f"  {g}")
        else:
            print("No Vulkan GPUs detected.")
        return 0

    if args.interactive or not args.inputs:
        return run_interactive(initial_paths=args.inputs or None)

    if args.preset:
        mode = "preset"
        size = None
        scale = None
    elif args.size:
        mode = "size"
        size = parse_size(args.size)
        scale = None
    else:
        mode = "scale"
        scale = args.scale if args.scale is not None else 4.0
        size = None

    images = collect_images(args.inputs, recursive=args.recursive)
    if not images:
        print("No supported images found in the provided path(s).", file=sys.stderr)
        return 1

    cfg = UpscaleConfig(
        mode=mode,
        scale=scale,
        preset=args.preset,
        size=size,
        dpi=args.dpi,
        fit=args.fit,
        orientation=args.orientation,
        model=args.model,
        output_format=args.output_format,
        quality=args.quality,
        bg_color=args.bg,
        gpu=args.gpu,
        tile=args.tile,
        output_dir=args.output,
        suffix=args.suffix,
        overwrite=args.overwrite,
        recursive=args.recursive,
    )
    return process_batch(images, cfg)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCancelled.")
        raise SystemExit(130)
