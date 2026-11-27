"""100% local, CPU-friendly image and chart generation using Pillow, Matplotlib, and NumPy."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
from typing import Any
import uuid

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def default_generated_images_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "datasets" / "generated_images"


def _seed_from_prompt(prompt: str) -> int:
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def _extract_numbers(text: str) -> list[float]:
    return [float(m) for m in re.findall(r"(?<![A-Za-z0-9_.])[-+]?\d+(?:\.\d+)?", text)]


def _extract_labeled_values(text: str) -> tuple[list[str], list[float]] | None:
    pairs = re.findall(r"([A-Za-z][A-Za-z0-9_-]{0,20})\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", text)
    if len(pairs) >= 2:
        labels = [p[0] for p in pairs]
        values = [float(p[1]) for p in pairs]
        return labels, values
    return None


def _render_chart(prompt: str, out_path: Path) -> str:
    lower = prompt.lower()
    labeled = _extract_labeled_values(prompt)
    if labeled is not None:
        labels, values = labeled
    else:
        values = _extract_numbers(prompt)
        if not values:
            values = [10.0, 25.0, 18.0, 32.0, 45.0]
        labels = [f"Item {i + 1}" for i in range(len(values))]

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    if "pie" in lower and all(v >= 0 for v in values) and sum(values) > 0:
        ax.pie(values, labels=labels, autopct="%1.1f%%", textprops={"color": "#f1f5f9"})
    elif "bar" in lower or "chart" in lower or "sales" in lower or "histogram" in lower:
        ax.bar(labels, values, color="#38bdf8", edgecolor="#0284c7", linewidth=1.2)
        ax.grid(axis="y", color="#334155", linestyle="--", alpha=0.7)
    elif "scatter" in lower:
        x = np.arange(len(values))
        ax.scatter(x, values, color="#38bdf8", s=70)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.grid(color="#334155", linestyle="--", alpha=0.7)
    else:
        ax.plot(labels, values, marker="o", color="#38bdf8", linewidth=2.5, markersize=7)
        ax.fill_between(range(len(values)), values, color="#38bdf8", alpha=0.15)
        ax.grid(color="#334155", linestyle="--", alpha=0.7)

    title_text = prompt.strip()
    if len(title_text) > 55:
        title_text = title_text[:52] + "..."
    ax.set_title(title_text, color="#f1f5f9", fontsize=11, pad=10)
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#475569")

    fig.tight_layout()
    fig.savefig(out_path, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return "chart"


def _render_mandelbrot(prompt: str, out_path: Path) -> str:
    width, height = 512, 384
    max_iter = 64
    is_julia = "julia" in prompt.lower()

    x = np.linspace(-2.2 if not is_julia else -1.6, 1.0 if not is_julia else 1.6, width)
    y = np.linspace(-1.2, 1.2, height)
    xx, yy = np.meshgrid(x, y)
    z0 = xx + 1j * yy

    if is_julia:
        z = z0.copy()
        c = np.full_like(z, -0.7 + 0.27015j)
    else:
        z = np.zeros_like(z0)
        c = z0

    iters = np.zeros(z0.shape, dtype=np.float32)
    mask = np.ones(z0.shape, dtype=bool)
    for i in range(max_iter):
        z[mask] = z[mask] * z[mask] + c[mask]
        escaped = mask & (np.abs(z) > 2.0)
        iters[escaped] = i + 1
        mask &= ~escaped

    norm = iters / max_iter
    cmap = matplotlib.colormaps["inferno"]
    rgba = (cmap(norm) * 255).astype(np.uint8)
    Image.fromarray(rgba[:, :, :3], mode="RGB").save(out_path, format="PNG")
    return "fractal"


def _render_sunset_gradient(prompt: str, out_path: Path) -> str:
    width, height = 512, 384
    lower = prompt.lower()
    y, x = np.meshgrid(
        np.linspace(0.0, 1.0, height),
        np.linspace(0.0, 1.0, width),
        indexing="ij",
    )

    if "rainbow" in lower:
        r = 0.5 + 0.5 * np.sin(2 * np.pi * (x + 0.0))
        g = 0.5 + 0.5 * np.sin(2 * np.pi * (x + 0.33))
        b = 0.5 + 0.5 * np.sin(2 * np.pi * (x + 0.67))
        rgb = np.stack([r * (1 - 0.25 * y), g * (1 - 0.25 * y), b * (1 - 0.25 * y)], axis=-1)
    elif "ocean" in lower or "aurora" in lower:
        r = 0.05 + 0.2 * np.sin(np.pi * x) * (1 - y)
        g = 0.25 + 0.55 * (1 - np.abs(y - 0.4))
        b = 0.45 + 0.45 * y
        rgb = np.stack([r, g, b], axis=-1)
    else:
        # Warm sunset sky + horizon + water
        r = np.where(y < 0.65, 0.15 + 0.85 * (y / 0.65), 0.75 - 0.45 * ((y - 0.65) / 0.35))
        g = np.where(y < 0.65, 0.12 + 0.45 * (y / 0.65) ** 1.4, 0.28 - 0.18 * ((y - 0.65) / 0.35))
        b = np.where(y < 0.65, 0.42 - 0.20 * (y / 0.65), 0.35 + 0.20 * ((y - 0.65) / 0.35))
        rgb = np.stack([r, g, b], axis=-1)

        if "sunset" in lower or "sunrise" in lower or "sun" in lower:
            sun_dist = np.sqrt((x - 0.5) ** 2 + ((y - 0.56) * (height / width)) ** 2)
            sun_glow = np.exp(-(sun_dist ** 2) / 0.008)
            rgb[:, :, 0] = np.clip(rgb[:, :, 0] + 0.6 * sun_glow, 0, 1)
            rgb[:, :, 1] = np.clip(rgb[:, :, 1] + 0.45 * sun_glow, 0, 1)
            rgb[:, :, 2] = np.clip(rgb[:, :, 2] + 0.15 * sun_glow, 0, 1)

    arr = (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(out_path, format="PNG")
    return "gradient"


def _render_starfield(prompt: str, out_path: Path) -> str:
    width, height = 512, 384
    rng = np.random.default_rng(_seed_from_prompt(prompt))
    y = np.linspace(0.0, 1.0, height)[:, None]
    x = np.linspace(0.0, 1.0, width)[None, :]

    # Deep space background with subtle nebula
    nebula = np.exp(-(((x - 0.45) ** 2) / 0.08 + ((y - 0.5) ** 2) / 0.06))
    r = 0.03 + 0.22 * nebula
    g = 0.04 + 0.10 * nebula
    b = 0.10 + 0.35 * nebula
    rgb = np.stack([r, g, b], axis=-1)
    img = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    for _ in range(180):
        sx = int(rng.integers(0, width))
        sy = int(rng.integers(0, height))
        rad = int(rng.choice([1, 1, 1, 2]))
        brightness = int(rng.integers(170, 256))
        tint = (brightness, brightness, min(255, brightness + int(rng.integers(0, 25))))
        draw.ellipse((sx - rad, sy - rad, sx + rad, sy + rad), fill=tint)

    img.save(out_path, format="PNG")
    return "starfield"


def _extract_banner_text(prompt: str) -> str:
    quoted = re.search(r"[\"']([^\"']{1,60})[\"']", prompt)
    if quoted:
        return quoted.group(1).strip()
    m = re.search(r"(?:with text|saying|text)\s+(.+)$", prompt, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()[:60]
    return prompt.strip()[:60]


def _render_text_banner(prompt: str, out_path: Path) -> str:
    width, height = 640, 320
    y, x = np.meshgrid(
        np.linspace(0.0, 1.0, height),
        np.linspace(0.0, 1.0, width),
        indexing="ij",
    )
    r = 0.08 + 0.12 * x
    g = 0.14 + 0.22 * (1 - y)
    b = 0.30 + 0.35 * x
    rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)

    draw.rectangle((14, 14, width - 14, height - 14), outline="#38bdf8", width=3)
    text = _extract_banner_text(prompt)
    font = ImageFont.load_default()
    tw = th = 0
    for font_size in (34, 28, 22, 18, 14):
        try:
            font = ImageFont.load_default(size=font_size)
        except TypeError:
            font = ImageFont.load_default()
            bbox = draw.textbbox((0, 0), text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            break
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if tw <= width - 48:
            break
    tx = max(24, (width - tw) // 2)
    ty = max(24, (height - th) // 2)
    draw.text((tx + 2, ty + 2), text, fill="#0f172a", font=font)
    draw.text((tx, ty), text, fill="#f8fafc", font=font)

    img.save(out_path, format="PNG")
    return "text_banner"


def _render_geometric_art(prompt: str, out_path: Path) -> str:
    width, height = 512, 384
    rng = np.random.default_rng(_seed_from_prompt(prompt))
    img = Image.new("RGB", (width, height), (15, 23, 42))
    draw = ImageDraw.Draw(img, "RGBA")

    palette = [
        (56, 189, 248, 175),
        (168, 85, 247, 165),
        (34, 197, 94, 165),
        (244, 114, 182, 165),
        (250, 204, 21, 165),
    ]

    for i in range(18):
        color = palette[i % len(palette)]
        shape_kind = i % 3
        cx = int(rng.integers(40, width - 40))
        cy = int(rng.integers(40, height - 40))
        size = int(rng.integers(28, 95))
        if shape_kind == 0:
            draw.ellipse((cx - size, cy - size, cx + size, cy + size), fill=color, outline=(248, 250, 252, 120))
        elif shape_kind == 1:
            draw.rectangle((cx - size, cy - size // 2, cx + size, cy + size // 2), fill=color, outline=(248, 250, 252, 120))
        else:
            pts = [
                (cx, cy - size),
                (cx - size, cy + size),
                (cx + size, cy + size),
            ]
            draw.polygon(pts, fill=color, outline=(248, 250, 252, 120))

    img.save(out_path, format="PNG")
    return "geometric_art"


def generate_local_image(prompt: str, output_dir: str | Path | None = None) -> dict[str, Any]:
    """Generate a local PNG image from a text prompt without external APIs or heavy models."""
    cleaned = prompt.strip()
    if not cleaned:
        raise ValueError("Image prompt cannot be empty.")

    out_dir = Path(output_dir) if output_dir else default_generated_images_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"img_{stamp}_{uuid.uuid4().hex[:8]}.png"
    out_path = out_dir / filename

    lower = cleaned.lower()
    numbers = _extract_numbers(cleaned)
    is_chart_intent = any(
        kw in lower for kw in ("plot", "chart", "graph", "histogram", "bar ", "pie ", "scatter")
    ) and (len(numbers) >= 2 or _extract_labeled_values(cleaned) is not None)

    if is_chart_intent:
        kind = _render_chart(cleaned, out_path)
    elif any(kw in lower for kw in ("mandelbrot", "fractal", "julia")):
        kind = _render_mandelbrot(cleaned, out_path)
    elif any(kw in lower for kw in ("sunset", "sunrise", "gradient", "rainbow", "ocean", "aurora")):
        kind = _render_sunset_gradient(cleaned, out_path)
    elif any(kw in lower for kw in ("starfield", "galaxy", "nebula", "cosmos", "night sky", "stars")):
        kind = _render_starfield(cleaned, out_path)
    elif any(kw in lower for kw in ("with text", "banner", "saying")) or re.search(r"[\"'][^\"']+[\"']", cleaned):
        kind = _render_text_banner(cleaned, out_path)
    else:
        kind = _render_geometric_art(cleaned, out_path)

    return {
        "filename": filename,
        "image_path": str(out_path),
        "image_url": f"/generated_images/{filename}",
        "kind": kind,
        "prompt": cleaned,
    }
