from pathlib import Path
from PIL import Image

import upscale


def test_a1_preset_300dpi_auto_orientation():
    # Portrait source -> portrait A1 (7016 x 9933)
    assert upscale.resolve_preset_size("a1", 300, (864, 1152), "auto") == (7016, 9933)
    # Landscape source -> landscape A1 (9933 x 7016)
    assert upscale.resolve_preset_size("a1", 300, (1152, 864), "auto") == (9933, 7016)
    # Forced orientation overrides auto
    assert upscale.resolve_preset_size("a1", 300, (1152, 864), "portrait") == (7016, 9933)


def test_compute_ai_passes():
    assert upscale.compute_ai_passes(0.5) == 0
    assert upscale.compute_ai_passes(1.0) == 0
    assert upscale.compute_ai_passes(2.0) == 1
    assert upscale.compute_ai_passes(4.0) == 1
    assert upscale.compute_ai_passes(4.15) == 1  # within 5% tolerance
    assert upscale.compute_ai_passes(4.5) == 2
    assert upscale.compute_ai_passes(8.6) == 2
    assert upscale.compute_ai_passes(16.0) == 2
    assert upscale.compute_ai_passes(18.16) == 3


def test_compute_safe_pass_input_size_prevents_3pass_overflow():
    # 414x547 -> A1 (7016x9933): after Pass 2 we have ~6214x8752.
    # Uncapped Pass 3 would be ~24856x35008 (870 MP -> crash).
    safe_w, safe_h = upscale.compute_safe_pass_input_size(
        cur_size=(6214, 8752),
        src_size=(414, 547),
        target_size=(7016, 9933),
        model_scale=4,
        is_final_pass=True,
        keep_alpha=False,
    )
    assert (safe_w * 4) * (safe_h * 4) <= upscale.MAX_PASS_OUTPUT_PIXELS_RGB
    assert safe_w * 4 >= 7016 and safe_h * 4 >= 9933

    # 864x1152 -> A1 Pass 2 (3264x4608 -> 13056x18432 = 240.6 MP) stays slightly capped <= 240 MP
    safe2_w, safe2_h = upscale.compute_safe_pass_input_size(
        cur_size=(3264, 4608),
        src_size=(864, 1152),
        target_size=(7016, 9933),
        model_scale=4,
        is_final_pass=True,
        keep_alpha=False,
    )
    assert (safe2_w * 4) * (safe2_h * 4) <= upscale.MAX_PASS_OUTPUT_PIXELS_RGB
    assert safe2_w * 4 >= 7016 and safe2_h * 4 >= 9933

    # RGBA uses stricter pixel cap
    rgba_w, rgba_h = upscale.compute_safe_pass_input_size(
        cur_size=(3264, 4608),
        src_size=(864, 1152),
        target_size=(7016, 9933),
        model_scale=4,
        is_final_pass=True,
        keep_alpha=True,
    )
    assert (rgba_w * 4) * (rgba_h * 4) <= upscale.MAX_PASS_OUTPUT_PIXELS_RGBA


def test_fit_modes_geometry():
    src = Image.new("RGB", (800, 1000), (10, 20, 30))

    cropped = upscale.finalize_geometry(src, (700, 1000), "crop", "#ffffff", False)
    assert cropped.size == (700, 1000)

    padded = upscale.finalize_geometry(src, (1000, 1000), "pad", "#ffffff", False)
    assert padded.size == (1000, 1000)
    # Left border should be white padding, center should be source color
    assert padded.getpixel((5, 500)) == (255, 255, 255)
    assert padded.getpixel((500, 500)) == (10, 20, 30)

    cfg_contain = upscale.UpscaleConfig(mode="size", size=(1000, 1000), fit="contain")
    target, factor = upscale.compute_target_and_scale((800, 1000), cfg_contain)
    assert target == (800, 1000)
    assert factor == 1.0


def test_collect_images_skips_upscaled_subdir(tmp_path: Path):
    Image.new("RGB", (16, 16), (255, 0, 0)).save(tmp_path / "a.png")
    Image.new("RGB", (16, 16), (0, 255, 0)).save(tmp_path / "b.webp")
    (tmp_path / "notes.txt").write_text("ignore")
    upscaled_dir = tmp_path / "upscaled"
    upscaled_dir.mkdir()
    Image.new("RGB", (16, 16), (0, 0, 255)).save(upscaled_dir / "a_4x.png")

    found = upscale.collect_images([tmp_path], recursive=True)
    assert [p.name for p in found] == ["a.png", "b.webp"]


def test_parse_user_paths_handles_windows_quotes():
    raw = r'"C:\images\my folder\1.webp" "C:\images\my folder\2.webp"'
    paths = upscale.parse_user_paths(raw)
    assert len(paths) == 2
    assert paths[0].name == "1.webp"
    assert paths[1].name == "2.webp"
