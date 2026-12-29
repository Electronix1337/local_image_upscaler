# Local Image Upscaler

A lightweight, offline, GPU-accelerated CLI and interactive image upscaler powered by **Real-ESRGAN (Vulkan)** and **Pillow**.

Works out of the box on **AMD, NVIDIA, and Intel** Vulkan-capable GPUs with no PyTorch, CUDA, or ROCm installation required.

## Features

- **Interactive & CLI modes:** Double-click `upscale.bat` (or drag & drop files/folders onto it) for guided prompts, or script everything via CLI flags.
- **High-quality multi-pass upscaling:** Automatically chooses 1–3 AI passes and downsamples with Lanczos for crisp print-ready edges, while capping intermediate sizes to prevent GPU/memory crashes on extreme upscales (e.g., small screenshots → A1 @ 300 DPI).
- **Print & screen presets:** Built-in `A0`–`A5`, `Letter`, `50x70`, `70x100` (with configurable DPI metadata) plus `2K`, `4K`, `8K`, arbitrary `--scale`, or exact `--size WIDTHxHEIGHT`.
- **Aspect-ratio handling:** `crop` (center-crop to fill), `contain` (preserve aspect ratio), `pad` (fit with background border), or `stretch`.
- **Batch processing:** Accepts single images, multiple files, or whole folders (`--recursive` supported). Saves into an `upscaled/` subfolder without modifying originals.
- **Format & metadata support:** Reads PNG, JPG, WebP, BMP, TIFF; writes PNG, JPG (4:4:4 chroma), or WebP; preserves EXIF orientation, PNG/WebP transparency, and embedded print DPI.
- **100% offline after first run:** Downloads the standalone `realesrgan-ncnn-vulkan` binary (~45 MB) automatically on Windows during first launch.

## Requirements

- **OS:** Windows (auto-downloads the Vulkan binary; Linux/macOS work if you place `realesrgan-ncnn-vulkan` + `models/` into `bin/`)
- **Python:** 3.10+
- **GPU:** Any Vulkan-capable GPU (AMD, NVIDIA, or Intel)

## Setup

```bash
git clone https://github.com/Electronix1337/local_image_upscaler.git
cd local_image_upscaler

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Verify your GPU is detected (this also downloads the Real-ESRGAN Vulkan binary on first run):

```bat
upscale.bat --list-gpus
```

## Usage

### Interactive Mode (Easiest)

Run `upscale.bat` with no arguments (or pass `--interactive` / `-i`):

```bat
upscale.bat
```

You can also create a Windows Desktop shortcut pointing to `upscale.bat --interactive` — then either double-click it or drag & drop images/folders straight onto the icon.

### CLI Examples

```bat
:: Batch upscale a folder to print-ready A1 @ 300 DPI lossless PNG
upscale.bat "C:\path\to\images" --preset a1 --dpi 300 --format png

:: Upscale a single image 4x to high-quality JPG
upscale.bat "photo.webp" --scale 4 --format jpg --quality 95

:: Upscale multiple files to 4K (center-cropped) into a custom folder
upscale.bat "img1.png" "img2.webp" --preset 4k --fit crop --output "C:\out"

:: Use the anime/line-art model and keep original aspect ratio inside A3
upscale.bat "art.png" --preset a3 --fit contain --model anime

:: Upscale to exact pixel dimensions with white padding
upscale.bat "poster.jpg" --size 3000x4000 --fit pad --bg "#ffffff"

:: Include subfolders and overwrite existing outputs
upscale.bat "C:\path\to\folder" --scale 2 --recursive --overwrite
```

> **Tip:** Add the cloned repository folder to your Windows `PATH` environment variable to run `upscale` from any terminal.

## Options Reference

| Flag | Description | Default |
| --- | --- | --- |
| `-s`, `--scale` | Scale multiplier (e.g. `2`, `4`, `8`) | `4` |
| `-p`, `--preset` | `a0`–`a5`, `letter`, `50x70`, `70x100`, `2k`, `4k`, `8k` | — |
| `--size` | Exact target size `WIDTHxHEIGHT` (e.g. `3840x2160`) | — |
| `--dpi` | Print DPI for paper presets and output metadata | `300` |
| `--fit` | Aspect handling: `crop`, `contain`, `pad`, `stretch` | `crop` |
| `--orientation` | Preset orientation: `auto`, `portrait`, `landscape` | `auto` |
| `-m`, `--model` | `photo` (`realesrgan-x4plus`), `anime` (`x4plus-anime`), `fast` (`animevideov3`) | `photo` |
| `-f`, `--format` | Output format: `png`, `jpg`, `webp` | `png` |
| `-q`, `--quality` | JPG/WebP quality (`1`–`100`; `100` = lossless WebP) | `95` |
| `--bg` | Background hex/name for `--fit pad` or JPG transparency | `#ffffff` |
| `-o`, `--output` | Output directory | `<input>/upscaled` |
| `--suffix` | Custom filename suffix | Auto |
| `-r`, `--recursive` | Scan subfolders when given a directory | Off |
| `--overwrite` | Overwrite existing output files | Off |
| `-g`, `--gpu` | Vulkan GPU index (see `--list-gpus`) | `0` |
| `--tile` | Tile size for GPU memory control (lower if low VRAM) | `512` |
| `-i`, `--interactive` | Force interactive mode even when paths are passed | Off |

## How It Works

1. Computes target pixel dimensions from `--scale`, `--size`, or physical paper dimensions (`round(mm / 25.4 * dpi)`), auto-matching source orientation.
2. Runs the minimum number of 4× Real-ESRGAN passes needed to overshoot the target resolution, trimming discarded crop margins between passes and capping intermediate buffers (≤240 MP RGB / ≤180 MP RGBA) so large multi-pass upscales stay fast and crash-free.
3. Downsamples cleanly with Lanczos resampling to the exact target dimensions and embeds print DPI metadata.

## Running Tests

```bash
pip install pytest
pytest
```

## Credits

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) & [Real-ESRGAN-ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan) by Xintao Wang and contributors.
- [Pillow](https://python-pillow.org/) for image I/O and resampling.
