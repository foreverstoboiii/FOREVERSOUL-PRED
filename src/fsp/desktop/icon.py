from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ICON_PATH = Path(__file__).resolve().parent / "assets" / "reach_studio.ico"
_ICON_SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def generate_icon(output_path: Path | str = ICON_PATH) -> Path:
    """Generate the multi-resolution Reach Studio .ico (dark rounded square + crisp dot)."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    # Render at 1024x1024 and downsample with LANCZOS for crisp anti-aliased edges.
    canvas = 1024
    padding = 48
    radius = 230
    border_width = 16
    dot_radius = 150

    img = Image.new("RGBA", (canvas, canvas), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    box = (padding, padding, canvas - padding, canvas - padding)
    draw.rounded_rectangle(
        box,
        radius=radius,
        fill=(19, 19, 23, 255),        # #131317
        outline=(42, 42, 50, 255),    # #2a2a32
        width=border_width,
    )

    center = canvas // 2
    dot_box = (center - dot_radius, center - dot_radius, center + dot_radius, center + dot_radius)
    draw.ellipse(dot_box, fill=(244, 244, 245, 255))  # #f4f4f5

    base = img.resize((512, 512), Image.Resampling.LANCZOS)
    base.save(target, format="ICO", sizes=_ICON_SIZES)
    return target
