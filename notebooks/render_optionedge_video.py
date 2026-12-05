"""Render OptionEdge_Project_Showcase.mp4 (1920x1080, 30 FPS, H.264 + AAC 192k).

Inspired by punchy Apple/ViDEX kinetic product promos:
- Fast kinetic problem hook -> Electric blue brand reveal -> Animated MacBook Pro
  reveal of the real live NIFTY 50 & BANKNIFTY Streamlit quant terminal -> All 8 real
  verified 300-DPI paper figures & live ViT attention overlays -> Punchy finale & credits.
- Synchronized frame-accurately to video_assets/scene_timings.json + master_audio.wav.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "paper_assets" / "figures"
SHOT_DIR = ROOT / "video_assets" / "screenshots"
AUDIO_WAV = ROOT / "video_assets" / "audio" / "master_audio.wav"
TIMINGS_JSON = ROOT / "video_assets" / "scene_timings.json"
OUT_MP4 = ROOT / "OptionEdge_Project_Showcase.mp4"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

W, H = 1920, 1080
FPS = 24

# Fonts
FONT_DIR = Path("C:/Windows/Fonts")
_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(style: str, size: int) -> ImageFont.FreeTypeFont:
    key = (style, size)
    if key not in _FONT_CACHE:
        fname = {
            "bold": "segoeuib.ttf",
            "semibold": "seguisb.ttf",
            "regular": "segoeui.ttf",
            "light": "segoeuil.ttf",
            "mono": "consola.ttf",
            "monob": "consolab.ttf",
        }[style]
        _FONT_CACHE[key] = ImageFont.truetype(str(FONT_DIR / fname), size)
    return _FONT_CACHE[key]


# Easing helpers
def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def ease_out(x: float) -> float:
    x = clamp01(x)
    return 1.0 - (1.0 - x) ** 3


def ease_in_out(x: float) -> float:
    x = clamp01(x)
    return 3 * x * x - 2 * x * x * x


# Precomputed studio backgrounds (fast numpy generation)
def make_gradient_bg(top_rgb: tuple[int, int, int], bot_rgb: tuple[int, int, int], grid: bool = True) -> Image.Image:
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    c0 = np.array(top_rgb, dtype=np.float32)[None, None, :]
    c1 = np.array(bot_rgb, dtype=np.float32)[None, None, :]
    arr = (c0 * (1.0 - y) + c1 * y)
    arr = np.broadcast_to(arr, (H, W, 3)).copy()
    # Subtle radial glow near top center
    yy, xx = np.ogrid[:H, :W]
    dist2 = ((xx - W * 0.5) / (W * 0.55)) ** 2 + ((yy - H * 0.25) / (H * 0.65)) ** 2
    glow = np.exp(-dist2 * 1.8)[:, :, None] * 16.0
    arr = np.clip(arr + glow, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    if grid:
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        for gx in range(0, W, 80):
            dr.line([(gx, 0), (gx, H)], fill=(255, 255, 255, 9), width=1)
        for gy in range(0, H, 80):
            dr.line([(0, gy), (W, gy)], fill=(255, 255, 255, 9), width=1)
        img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
    return img


BG_DARK = make_gradient_bg((11, 17, 32), (17, 24, 39), grid=True)
BG_RED_DARK = make_gradient_bg((26, 12, 18), (13, 17, 28), grid=True)
BG_BLUE = make_gradient_bg((2, 132, 199), (29, 78, 216), grid=False)
BG_DEEP_BLUE = make_gradient_bg((12, 34, 74), (15, 23, 42), grid=True)


def draw_centered_text(draw: ImageDraw.ImageDraw, text: str, cx: float, y: float, fnt, fill):
    bb = draw.textbbox((0, 0), text, font=fnt)
    tw = bb[2] - bb[0]
    draw.text((cx - tw / 2, y), text, font=fnt, fill=fill)


def draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    label: str,
    value: str,
    accent: tuple[int, int, int] = (56, 189, 248),
    bg: tuple[int, int, int, int] = (20, 30, 50, 235),
    border: tuple[int, int, int, int] = (56, 189, 248, 120),
    val_size: int = 34,
    lbl_size: int = 17,
):
    draw.rounded_rectangle([x, y, x + w, y + h], radius=16, fill=bg, outline=border, width=2)
    draw.rounded_rectangle([x, y + 12, x + 6, y + h - 12], radius=3, fill=accent + (255,))
    draw.text((x + 22, y + 12), label.upper(), font=font("semibold", lbl_size), fill=(148, 163, 184, 255))
    draw.text((x + 22, y + 36), value, font=font("bold", val_size), fill=(255, 255, 255, 255))


def draw_top_header(
    draw: ImageDraw.ImageDraw,
    tag: str,
    title: str,
    subtitle: str = "",
    tag_color: tuple[int, int, int] = (56, 189, 248),
    light_bg: bool = False,
):
    # Tag badge
    f_tag = font("bold", 18)
    bb = draw.textbbox((0, 0), tag, font=f_tag)
    tw = bb[2] - bb[0]
    tx, ty = 72, 42
    if light_bg:
        draw.rounded_rectangle([tx, ty, tx + tw + 28, ty + 34], radius=17, fill=(10, 42, 92, 255), outline=(186, 230, 253, 255), width=1)
        draw.text((tx + 14, ty + 5), tag, font=f_tag, fill=(255, 255, 255, 255))
    else:
        dark_fill = (int(tag_color[0] * 0.16 + 12), int(tag_color[1] * 0.16 + 16), int(tag_color[2] * 0.16 + 26), 255)
        draw.rounded_rectangle([tx, ty, tx + tw + 28, ty + 34], radius=17, fill=dark_fill, outline=tag_color + (255,), width=2)
        draw.text((tx + 14, ty + 5), tag, font=f_tag, fill=tag_color + (255,))

    # Brand mark top-right
    draw.text((W - 255, 45), "OPTION", font=font("bold", 22), fill=(255, 255, 255, 210))
    draw.text((W - 167, 45), "EDGE", font=font("bold", 22), fill=(56, 189, 248, 255) if not light_bg else (224, 242, 254, 255))

    if title:
        draw.text((72, 88), title, font=font("bold", 44), fill=(255, 255, 255, 255))
    if subtitle:
        draw.text((72, 144), subtitle, font=font("regular", 22), fill=(186, 204, 224, 255) if not light_bg else (224, 242, 254, 235))


def make_figure_card(img_path: Path, max_w: int, max_h: int, pad: int = 22, bg_col=(255, 255, 255)) -> Image.Image:
    im = Image.open(img_path).convert("RGB")
    iw, ih = im.size
    scale = min((max_w - 2 * pad) / iw, (max_h - 2 * pad) / ih)
    nw, nh = int(iw * scale), int(ih * scale)
    im_r = im.resize((nw, nh), Image.Resampling.LANCZOS)
    cw, ch = nw + 2 * pad, nh + 2 * pad
    # Shadow + rounded card
    shadow_pad = 24
    card = Image.new("RGBA", (cw + 2 * shadow_pad, ch + 2 * shadow_pad), (0, 0, 0, 0))
    sh = Image.new("RGBA", card.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle(
        [shadow_pad, shadow_pad + 8, shadow_pad + cw, shadow_pad + ch + 8],
        radius=22, fill=(0, 0, 0, 125)
    )
    sh = sh.filter(ImageFilter.GaussianBlur(14))
    card = Image.alpha_composite(card, sh)
    dr = ImageDraw.Draw(card)
    dr.rounded_rectangle(
        [shadow_pad, shadow_pad, shadow_pad + cw, shadow_pad + ch],
        radius=20, fill=bg_col + (255,), outline=(226, 232, 240, 255), width=2
    )
    card.paste(im_r.convert("RGBA"), (shadow_pad + pad, shadow_pad + pad))
    return card


def make_laptop_mockup(screen_path: Path, screen_w: int = 1280, screen_h: int = 740) -> Image.Image:
    """Create a sleek MacBook Pro vector bezel with our real live Streamlit UI inside."""
    bezel = 22
    top_bezel = 28
    lid_w = screen_w + 2 * bezel
    lid_h = screen_h + top_bezel + bezel
    base_w = lid_w + 150
    base_h = 34
    pad = 40
    total_w = base_w + 2 * pad
    total_h = lid_h + base_h + 2 * pad

    canvas = Image.new("RGBA", (total_w, total_h), (0, 0, 0, 0))
    # Soft drop shadow
    sh = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle(
        [pad + 20, pad + lid_h + 10, total_w - pad - 20, pad + lid_h + base_h + 18],
        radius=16, fill=(0, 0, 0, 145)
    )
    sh = sh.filter(ImageFilter.GaussianBlur(16))
    canvas = Image.alpha_composite(canvas, sh)

    dr = ImageDraw.Draw(canvas)
    lid_x = (total_w - lid_w) // 2
    lid_y = pad
    # Outer metallic lid frame
    dr.rounded_rectangle(
        [lid_x - 3, lid_y - 3, lid_x + lid_w + 3, lid_y + lid_h + 3],
        radius=26, fill=(148, 163, 184, 255)
    )
    # Black glass screen bezel
    dr.rounded_rectangle(
        [lid_x, lid_y, lid_x + lid_w, lid_y + lid_h],
        radius=23, fill=(13, 17, 23, 255)
    )
    # Webcam dot
    cx = total_w // 2
    dr.ellipse([cx - 5, lid_y + 10, cx + 5, lid_y + 20], fill=(45, 55, 72, 255))

    # Paste screenshot crisply
    scr = Image.open(screen_path).convert("RGB").resize((screen_w, screen_h), Image.Resampling.LANCZOS)
    canvas.paste(scr.convert("RGBA"), (lid_x + bezel, lid_y + top_bezel))

    # Metallic aluminum base deck
    bx = pad
    by = lid_y + lid_h
    dr.rounded_rectangle([bx, by, bx + base_w, by + base_h - 10], radius=6, fill=(203, 213, 225, 255))
    dr.rounded_rectangle([bx + 12, by + base_h - 14, bx + base_w - 12, by + base_h], radius=12, fill=(148, 163, 184, 255))
    # Thumb notch
    dr.rounded_rectangle([cx - 95, by, cx + 95, by + 9], radius=4, fill=(100, 116, 139, 255))
    return canvas


def paste_centered_zoom(base: Image.Image, card: Image.Image, cx: int, cy: int, zoom: float = 1.0, alpha: float = 1.0) -> Image.Image:
    if alpha <= 0.01:
        return base
    cw, ch = card.size
    if abs(zoom - 1.0) > 0.002:
        nw, nh = int(cw * zoom), int(ch * zoom)
        c_use = card.resize((nw, nh), Image.Resampling.BILINEAR)
    else:
        c_use = card
    mask = c_use.getchannel("A")
    if alpha < 0.99:
        mask = mask.point(lambda v: int(v * alpha))
    x0 = int(cx - c_use.width / 2)
    y0 = int(cy - c_use.height / 2)
    base.paste(c_use, (x0, y0), mask)
    return base


def add_progress_bar(img_rgba: Image.Image, progress: float, blue_mode: bool = False) -> Image.Image:
    dr = ImageDraw.Draw(img_rgba)
    rail = (22, 92, 178, 255) if blue_mode else (30, 41, 59, 255)
    dr.rectangle([0, H - 5, W, H], fill=rail)
    fill_c = (255, 255, 255, 255) if blue_mode else (56, 189, 248, 255)
    dr.rectangle([0, H - 5, int(W * clamp01(progress)), H], fill=fill_c)
    return img_rgba


def main():
    t_start_wall = time.time()
    meta = json.loads(TIMINGS_JSON.read_text(encoding="utf-8"))
    total_sec = float(meta["total_sec"])
    scenes = {s["id"]: s for s in meta["scenes"]}
    total_frames = int(round(total_sec * FPS))
    print(f"Pre-loading high-res visual assets for {total_frames} frames ({total_sec:.2f}s @ {FPS} FPS)...")

    # Pre-render studio cards once
    card_fig0 = make_figure_card(FIG_DIR / "fig0_architecture.png", 1740, 740)
    card_fig1 = make_figure_card(FIG_DIR / "fig1_iv_smile_cross_index.png", 1620, 660)
    card_fig2 = make_figure_card(FIG_DIR / "fig2_walk_forward_leakage.png", 1640, 670)
    card_fig3 = make_figure_card(FIG_DIR / "fig3_modality_weights_and_shap.png", 1640, 670)
    card_fig4 = make_figure_card(FIG_DIR / "fig4_trend_and_ablation.png", 1640, 660)
    card_fig5 = make_figure_card(FIG_DIR / "fig5_equity_drawdown_crash.png", 1660, 680)
    card_fig6 = make_figure_card(FIG_DIR / "fig6_stress_plateau_heatmap.png", 1620, 660)
    card_fig7 = make_figure_card(FIG_DIR / "fig7_onnx_pareto_frontier.png", 1620, 660)

    # Cropped right panel of fig2 for Scene 1 Leakage Hook (cleanly past subplot a)
    f2_raw = Image.open(FIG_DIR / "fig2_walk_forward_leakage.png").convert("RGB")
    f2_right_path = ROOT / "video_assets" / "_tmp_leak_crop.png"
    f2_raw.crop((int(f2_raw.width * 0.542), 0, f2_raw.width, f2_raw.height)).save(f2_right_path)
    card_leak_crop = make_figure_card(f2_right_path, 860, 640)

    # Candlestick + ViT Attention cards
    card_candle = make_figure_card(ROOT / "charts" / "w30_plain" / "2026-11-25.png", 520, 520, pad=14, bg_col=(20, 28, 44))
    attn_src = ROOT / "results" / "vit_attention_samples" / "bullish_ce_2026-08-04.png"
    card_attn = make_figure_card(attn_src, 520, 520, pad=14, bg_col=(20, 28, 44))

    # Sleek MacBook Pro mockups with real NIFTY 50 & BANKNIFTY live screenshots
    laptop_nifty = make_laptop_mockup(SHOT_DIR / "shot_tab1_top.png", 1260, 730)
    laptop_bn = make_laptop_mockup(SHOT_DIR / "shot_banknifty_tab1.png", 1260, 730)

    # Scene renderers: each returns an RGBA 1920x1080 image given local time lt and scene duration dur
    def render_scene1(lt: float, dur: float) -> Image.Image:
        # 4 energetic kinetic beats mirroring the ViDEX problem opening
        if lt < 6.0:
            p = ease_out(lt / 0.8)
            frame = BG_DARK.copy().convert("RGBA")
            dr = ImageDraw.Draw(frame)
            draw_top_header(dr, "01 · THE MARKET CHALLENGE", "", tag_color=(248, 113, 113))
            y_off = int((1.0 - p) * 40)
            draw_centered_text(dr, "INDIA'S INDEX OPTIONS MARKET", W / 2, 260 + y_off, font("semibold", 28), (56, 189, 248, 255))
            draw_centered_text(dr, "NIFTY 50  &  BANKNIFTY", W / 2, 315 + y_off, font("bold", 92), (255, 255, 255, 255))
            draw_centered_text(dr, "The world's largest equity derivatives market by contract volume.", W / 2, 445 + y_off, font("regular", 32), (203, 213, 225, 255))
            p2 = ease_out((lt - 1.2) / 0.8)
            if p2 > 0.01:
                yy = int(580 + (1.0 - p2) * 35)
                draw_pill(dr, 210, yy, 460, 115, "Historical NSE Options", "3.61M+ Contract-Days", (56, 189, 248))
                draw_pill(dr, 730, yy, 460, 115, "Embedded Forward Signal", "IV Skew · Gamma · OI", (16, 185, 129))
                draw_pill(dr, 1250, yy, 460, 115, "Yet Standard AI Uses...", "Raw OHLC Charts Only", (239, 68, 68))
            return frame

        elif lt < 12.2:
            t_b = lt - 6.0
            frame = BG_RED_DARK.copy().convert("RGBA")
            dr = ImageDraw.Draw(frame)
            draw_top_header(dr, "01 · BLIND SPOTS IN UNIMODAL AI", "Raw Candlesticks Miss The Options Chain", "Price-only models cannot see institutional positioning inside the derivatives surface.", tag_color=(248, 113, 113))
            items = [
                ("Implied Volatility Skew", "Put-Call tail-risk pricing ignored", 0.3),
                ("Dealer Gamma Exposure", "Pinning & squeeze pressure unseen", 1.3),
                ("Put-Call Open Interest", "Hedging flow imbalances invisible", 2.3),
            ]
            for i, (ttl, desc, delay) in enumerate(items):
                p = ease_out((t_b - delay) / 0.65)
                if p <= 0.01:
                    continue
                bx = 120 + i * 575
                by = int(340 + (1.0 - p) * 55)
                dr.rounded_rectangle([bx, by, bx + 530, by + 350], radius=22, fill=(30, 20, 32, 235), outline=(239, 68, 68, 175), width=2)
                dr.rounded_rectangle([bx + 28, by + 28, bx + 150, by + 64], radius=18, fill=(58, 22, 32, 255), outline=(239, 68, 68, 255), width=2)
                dr.text((bx + 54, by + 34), "BLIND", font=font("bold", 19), fill=(252, 165, 165, 255))
                dr.text((bx + 28, by + 108), ttl, font=font("bold", 34), fill=(255, 255, 255, 255))
                dr.text((bx + 28, by + 168), desc, font=font("regular", 23), fill=(203, 213, 225, 255))
                dr.rounded_rectangle([bx + 28, by + 275, bx + 502, by + 283], radius=4, fill=(239, 68, 68, 190))
            return frame

        elif lt < 19.0:
            t_b = lt - 12.2
            frame = BG_RED_DARK.copy().convert("RGBA")
            frame = paste_centered_zoom(frame, card_leak_crop, 1410, 560, zoom=0.96 + 0.04 * ease_out(t_b / 6.8), alpha=ease_out(t_b / 0.6))
            dr = ImageDraw.Draw(frame)
            draw_top_header(dr, "01 · THE DATA-LEAKAGE TRAP", "Why Published 90%+ ViT Papers Collapse Live", "", tag_color=(248, 113, 113))
            p1 = ease_out(t_b / 0.6)
            dr.text((76, 250 + int((1 - p1) * 30)), "29 of 30", font=font("bold", 112), fill=(248, 113, 113, 255))
            dr.text((76, 385), "Identical candles leak across train & test", font=font("semibold", 34), fill=(255, 255, 255, 255))
            dr.text((76, 438), "when sliding windows are randomly shuffled.", font=font("regular", 28), fill=(203, 213, 225, 255))
            p2 = ease_out((t_b - 1.5) / 0.7)
            if p2 > 0.01:
                yy = int(555 + (1 - p2) * 35)
                draw_pill(dr, 76, yy, 780, 125, "Controlled Leakage Audit (Our Exact Features)", "+10.4 pp Mirage AUC Inflation", (239, 68, 68), bg=(45, 16, 24, 240), border=(239, 68, 68, 180), val_size=36)
                draw_pill(dr, 76, yy + 150, 780, 115, "Plus Overnight Global Look-Ahead", "US Markets Close After NSE 3:30 PM IST", (245, 158, 11), bg=(40, 26, 16, 240), border=(245, 158, 11, 160), val_size=30)
            return frame

        else:
            # Rapid ViDEX-style kinetic hits ("Mistakes / Delays / Frustration" energy!)
            t_b = lt - 19.0
            frame = BG_RED_DARK.copy().convert("RGBA")
            dr = ImageDraw.Draw(frame)
            hits = [
                (0.0, "Data Leakage.", "Mirage 90%+ accuracy that fails out-of-sample."),
                (1.9, "Theta Decay & Drawdowns.", "Naive daily flipping loses -25.67% after costs."),
                (3.9, "Heavy GPU-Bound Models.", "Unoptimized FP32 ViTs stall real-time edge scoring."),
            ]
            for idx, (st, big, sub) in enumerate(hits):
                if t_b >= st:
                    p = ease_out((t_b - st) / 0.45)
                    yy = 215 + idx * 235 + int((1 - p) * 28)
                    dr.rounded_rectangle([140, yy + 12, 154, yy + 148], radius=7, fill=(239, 68, 68, 255))
                    dr.text((190, yy), big, font=font("bold", 78), fill=(255, 255, 255, int(255 * p)))
                    dr.text((194, yy + 96), sub, font=font("regular", 32), fill=(248, 180, 180, int(240 * p)))
            return frame

    def render_scene2(lt: float, dur: float) -> Image.Image:
        # Exact ViDEX bright electric-blue brand reveal!
        frame = BG_BLUE.copy().convert("RGBA")
        dr = ImageDraw.Draw(frame)
        if lt < 2.2:
            p = ease_out(lt / 0.55)
            draw_centered_text(dr, "Is there a better way?", W / 2, 465 + int((1 - p) * 35), font("bold", 82), (255, 255, 255, int(255 * p)))
        elif lt < 3.9:
            p = ease_out((lt - 2.2) / 0.45)
            draw_centered_text(dr, "Introducing", W / 2, 465 + int((1 - p) * 30), font("semibold", 78), (224, 242, 254, int(255 * p)))
        else:
            t_b = lt - 3.9
            p = ease_out(t_b / 0.65)
            y0 = 235 + int((1 - p) * 40)
            # Clean geometric logo badge + wordmark
            draw_centered_text(dr, "OPTIONEDGE", W / 2, y0, font("bold", 132), (255, 255, 255, 255))
            # Animated underline bar
            uw = int(420 * ease_out((t_b - 0.15) / 0.6))
            if uw > 4:
                dr.rounded_rectangle([W // 2 - uw, y0 + 162, W // 2 + uw, y0 + 170], radius=4, fill=(186, 230, 253, 255))
            draw_centered_text(dr, "Zero-Leakage Multi-Modal Options Analytics & Edge AI", W / 2, y0 + 195, font("semibold", 38), (224, 242, 254, 255))
            draw_centered_text(dr, "ViT-Tiny + HOG  ·  Black-76 Microstructure  ·  Global Macro  ·  ONNX INT8", W / 2, y0 + 252, font("regular", 26), (186, 230, 253, 240))

            # 4 headline KPI pills slide up
            p2 = ease_out((t_b - 1.1) / 0.7)
            if p2 > 0.01:
                py = int(635 + (1 - p2) * 55)
                kpis = [
                    ("Weekly Trend Regime", "95.14% Acc", (56, 189, 248)),
                    ("Real NSE Spreads", "+55.83% Ret", (52, 211, 153)),
                    ("ONNX INT8 Edge", "6.11 MiB · 6.7ms", (192, 132, 252)),
                    ("Zero-Leakage Audit", "15 / 15 Passed", (251, 191, 36)),
                ]
                for i, (lbl, val, acc) in enumerate(kpis):
                    draw_pill(dr, 108 + i * 432, py, 405, 118, lbl, val, acc, bg=(10, 28, 68, 225), border=(186, 230, 253, 150), val_size=34)
        return frame

    def render_scene3(lt: float, dur: float) -> Image.Image:
        # Sleek MacBook Pro slide-up showcasing REAL NIFTY 50 -> BANKNIFTY live Streamlit terminal!
        frame = BG_DEEP_BLUE.copy().convert("RGBA")
        dr = ImageDraw.Draw(frame)
        p_in = ease_out(lt / 1.0)
        switch_t = dur * 0.52
        is_bn = lt >= switch_t
        blend = ease_in_out((lt - switch_t) / 0.55) if lt >= switch_t else 0.0

        draw_top_header(
            dr,
            "02 · LIVE DUAL-INDEX QUANT TERMINAL",
            "5-Tab Institutional Research Dashboard",
            "Live NIFTY 50 & BANKNIFTY Switcher  ·  Real-Time Yahoo Session (<10 ms)  ·  What-If Simulator",
            tag_color=(56, 189, 248),
        )

        # Slide laptop up smoothly
        cy = int(615 + (1.0 - p_in) * 240)
        zoom = 0.89 + 0.025 * ease_out(lt / dur)
        if blend <= 0.01:
            frame = paste_centered_zoom(frame, laptop_nifty, W // 2, cy, zoom=zoom)
        elif blend >= 0.99:
            frame = paste_centered_zoom(frame, laptop_bn, W // 2, cy, zoom=zoom)
        else:
            f1 = paste_centered_zoom(frame, laptop_nifty, W // 2, cy, zoom=zoom, alpha=1.0 - blend)
            frame = paste_centered_zoom(f1, laptop_bn, W // 2, cy, zoom=zoom, alpha=blend)

        dr = ImageDraw.Draw(frame)
        # Floating status pill top-right below header
        badge_txt = "ACTIVE VIEW: BANKNIFTY (FROZEN RULES)" if is_bn else "ACTIVE VIEW: NIFTY 50 (700 OOF DAYS)"
        badge_col = (16, 185, 129) if is_bn else (56, 189, 248)
        badge_bg = (14, 48, 46, 255) if is_bn else (16, 38, 68, 255)
        dr.rounded_rectangle([W - 530, 140, W - 72, 186], radius=23, fill=badge_bg, outline=badge_col + (255,), width=2)
        draw_centered_text(dr, badge_txt, W - 301, 151, font("bold", 19), (255, 255, 255, 255))
        return frame

    def render_scene4(lt: float, dur: float) -> Image.Image:
        # Beat 4a: Black-76 Put-Call Parity & Bisection -> Beat 4b: Bank Nifty Bug Fix + Fig 1 IV Smile
        frame = BG_DARK.copy().convert("RGBA")
        dr = ImageDraw.Draw(frame)
        split = dur * 0.44
        if lt < split:
            p = ease_out(lt / 0.7)
            draw_top_header(
                dr,
                "03 · BLACK-76 OPTIONS PRICING ENGINE",
                "Model-Free Forward Recovery & 64-Step Bisection IV",
                "Eliminates dividend-yield guesswork across 5 years of real NSE weekly & monthly options chains (2021–2026).",
                tag_color=(56, 189, 248),
            )
            # Formula hero card
            fy = int(235 + (1 - p) * 35)
            dr.rounded_rectangle([120, fy, W - 120, fy + 250], radius=22, fill=(18, 29, 52, 240), outline=(56, 189, 248, 160), width=2)
            draw_centered_text(dr, "PUT-CALL PARITY FORWARD RECOVERY (r = 6.5% RBI T-BILL)", W / 2, fy + 32, font("semibold", 22), (56, 189, 248, 255))
            draw_centered_text(dr, "F  =  median( K  +  e^(rT) · ( C(K) − P(K) ) )", W / 2, fy + 84, font("monob", 48), (255, 255, 255, 255))
            draw_centered_text(dr, "Vectorized 64-Step Bisection on [1e-4, 5.0]  →  Machine Precision (~10⁻¹²)  ·  Full Analytical Greeks", W / 2, fy + 175, font("regular", 25), (203, 213, 225, 255))

            p2 = ease_out((lt - 1.2) / 0.7)
            if p2 > 0.01:
                py = int(555 + (1 - p2) * 40)
                draw_pill(dr, 120, py, 530, 130, "NIFTY 50 Liquid Options", "2,078,348 Contract-Days", (56, 189, 248), val_size=36)
                draw_pill(dr, 695, py, 530, 130, "Forward Parity Agreement", "1.75 bp Median Error", (16, 185, 129), val_size=36)
                draw_pill(dr, 1270, py, 530, 130, "ATM 30d IV vs. India VIX", "r = 0.9728 Correlation", (168, 85, 247), val_size=36)

                draw_pill(dr, 120, py + 165, 1680, 118, "Strict Liquidity Filter (Zero Synthetic NSE Marks)", "contracts > 0   ·   OI > 0   ·   price ≥ ₹0.05   ·   fwd_source == 'parity'   ·   0.000% Post-Merge Nulls", (245, 158, 11), val_size=28)
            return frame
        else:
            tb = lt - split
            draw_top_header(
                dr,
                "03 · ENGINEERING DISCOVERY & CROSS-INDEX IV SMILE",
                "Repaired Upstream BANKNIFTY 0.0% Liquidity Bug",
                "Fixed hardcoded NIFTY spot join in virain/chain.py → restored 41.50% liquidity (637K rows) at 2.32 bp parity error.",
                tag_color=(16, 185, 129),
            )
            frame = paste_centered_zoom(frame, card_fig1, W // 2, 545, zoom=0.96 + 0.035 * ease_out(tb / (dur - split)), alpha=ease_out(tb / 0.5))
            dr = ImageDraw.Draw(frame)
            draw_pill(dr, 150, 910, 510, 108, "BANKNIFTY Liquidity Restored", "0.0%  →  41.50% Liquid", (16, 185, 129), val_size=32)
            draw_pill(dr, 705, 910, 510, 108, "Max Black-76 Re-Pricing Error", "2.09 × 10⁻¹¹", (56, 189, 248), val_size=32)
            draw_pill(dr, 1260, 910, 510, 108, "BANKNIFTY IV–VIX Correlation", "r = 0.9359 (SEBI-Stable)", (168, 85, 247), val_size=32)
            return frame

    def render_scene5(lt: float, dur: float) -> Image.Image:
        # 3 beats: Architecture -> 30-Bar Chart + ViT Attention -> Purged 5-Fold WF & Leakage Audit
        frame = BG_DARK.copy().convert("RGBA")
        dr = ImageDraw.Draw(frame)
        b1, b2 = dur * 0.34, dur * 0.64
        if lt < b1:
            draw_top_header(
                dr,
                "04 · END-TO-END SYSTEM ARCHITECTURE",
                "Four Strictly Causal Modalities, Zero Look-Ahead",
                "Price Technicals (17)  ·  Black-76 Options (18)  ·  shift(1) Global Macro (14)  ·  Frozen ViT-Tiny + HOG",
                tag_color=(56, 189, 248),
            )
            frame = paste_centered_zoom(frame, card_fig0, W // 2, 585, zoom=0.96 + 0.035 * ease_out(lt / b1), alpha=ease_out(lt / 0.5))
            return frame
        elif lt < b2:
            tb = lt - b1
            draw_top_header(
                dr,
                "04 · VISUAL CANDLESTICK BRANCH (ViT-TINY + HOG)",
                "30-Bar Plain OHLC Charts & On-Demand CLS Self-Attention",
                "Strictly causal [t-29..t] 224×224 RGB charts · Fold-fit PCA · Zero axis leakage",
                tag_color=(168, 85, 247),
            )
            p = ease_out(tb / 0.6)
            frame = paste_centered_zoom(frame, card_candle, 440, 550, zoom=0.98 + 0.03 * ease_out(tb / (b2 - b1)), alpha=p)
            frame = paste_centered_zoom(frame, card_attn, 1020, 550, zoom=0.98 + 0.03 * ease_out(tb / (b2 - b1)), alpha=ease_out((tb - 0.35) / 0.6))
            dr = ImageDraw.Draw(frame)
            draw_centered_text(dr, "Input: 30-Bar Plain Candlestick", 440, 845, font("semibold", 24), (203, 213, 225, 255))
            draw_centered_text(dr, "Live ViT-Tiny CLS Attention Heatmap", 1020, 845, font("semibold", 24), (192, 132, 252, 255))
            # Right info stack
            draw_pill(dr, 1345, 290, 500, 125, "Vision Backbone", "vit_tiny_patch16_224 (192d)", (168, 85, 247), val_size=28)
            draw_pill(dr, 1345, 445, 500, 125, "Local Edge Geometry", "Dalal-Triggs HOG (1,764d)", (56, 189, 248), val_size=28)
            draw_pill(dr, 1345, 600, 500, 125, "Global Macro Lag Rule", "Strict shift(1) on 6 Tickers", (16, 185, 129), val_size=28)
            draw_pill(dr, 1345, 755, 500, 125, "v4 Simplex Late Fusion", "4 Experts · 5/5 Folds > 0.50", (245, 158, 11), val_size=28)
            return frame
        else:
            tb = lt - b2
            draw_top_header(
                dr,
                "04 · PURGED WALK-FORWARD & LEAKAGE AUDIT",
                "700 Strictly Unseen Out-of-Sample Days (2024–2026)",
                "5 expanding chronological folds with strict 1d/5d purge gaps — vs. +10.4 pp mirage AUC under random shuffling.",
                tag_color=(56, 189, 248),
            )
            frame = paste_centered_zoom(frame, card_fig2, W // 2, 545, zoom=0.96 + 0.035 * ease_out(tb / (dur - b2)), alpha=ease_out(tb / 0.5))
            dr = ImageDraw.Draw(frame)
            draw_pill(dr, 140, 910, 520, 108, "v4 Late Fusion Calibration", "ECE Halved: 0.0857 → 0.0464", (16, 185, 129), val_size=30)
            draw_pill(dr, 700, 910, 520, 108, "Diebold-Mariano vs. v3", "p = 0.00077 *** (Brier)", (56, 189, 248), val_size=30)
            draw_pill(dr, 1260, 910, 520, 108, "Random-Split Mirage Exposed", "+10.4 pp Inflated AUC", (239, 68, 68), val_size=30)
            return frame

    def render_scene6(lt: float, dur: float) -> Image.Image:
        # Beat 6a: Weekly Trend ROC-AUC & Stat Tests (Fig 4) -> Beat 6b: Simplex Weights & TreeSHAP (Fig 3)
        frame = BG_DARK.copy().convert("RGBA")
        dr = ImageDraw.Draw(frame)
        split = dur * 0.50
        if lt < split:
            draw_top_header(
                dr,
                "05 · MULTI-TASK ACCURACY & STATISTICAL RIGOR",
                "95.14% Weekly Trend Regime Accuracy (0.9821 ROC-AUC)",
                "Beats persistence on accuracy, calibration, and turning-point reversal anticipation across both indices.",
                tag_color=(16, 185, 129),
            )
            frame = paste_centered_zoom(frame, card_fig4, W // 2, 540, zoom=0.96 + 0.035 * ease_out(lt / split), alpha=ease_out(lt / 0.5))
            dr = ImageDraw.Draw(frame)
            draw_pill(dr, 110, 905, 410, 110, "Exact McNemar Test", "p = 0.0043 **", (16, 185, 129), val_size=32)
            draw_pill(dr, 545, 905, 410, 110, "Diebold-Mariano (NW)", "p = 1.35e-06 ***", (56, 189, 248), val_size=32)
            draw_pill(dr, 980, 905, 410, 110, "Reversal Trigger F1", "0.5143 (vs. 0.00)", (168, 85, 247), val_size=32)
            draw_pill(dr, 1415, 905, 410, 110, "5d Breakout Swings", "55.92% Acc (397d)", (245, 158, 11), val_size=32)
            return frame
        else:
            tb = lt - split
            draw_top_header(
                dr,
                "05 · DUAL EXPLAINABILITY (EXACT TREESHAP + ViT)",
                "Black-76 Options Microstructure Drives Both Indices",
                "Exact native XGBoost TreeSHAP proves IV skew, PCR, and dealer gamma dominate Top-5 attributions.",
                tag_color=(56, 189, 248),
            )
            frame = paste_centered_zoom(frame, card_fig3, W // 2, 545, zoom=0.96 + 0.035 * ease_out(tb / (dur - split)), alpha=ease_out(tb / 0.5))
            dr = ImageDraw.Draw(frame)
            draw_pill(dr, 140, 910, 520, 108, "Exact Shapley Additivity", "Max Err = 1.45 × 10⁻⁷", (16, 185, 129), val_size=30)
            draw_pill(dr, 700, 910, 520, 108, "NIFTY 50 Top Drivers", "Gap · IV Skew · USDINR · PCR", (56, 189, 248), val_size=26)
            draw_pill(dr, 1260, 910, 520, 108, "BANKNIFTY Top-5 Drivers", "4 of 5 Are Black-76 Options!", (168, 85, 247), val_size=28)
            return frame

    def render_scene7(lt: float, dur: float) -> Image.Image:
        # 3 beats: Fig 5 Equity/DD -> Election & FII Crash Audit Spotlight -> Fig 6 30-Pt Stress Plateau
        frame = BG_DARK.copy().convert("RGBA")
        dr = ImageDraw.Draw(frame)
        b1, b2 = dur * 0.42, dur * 0.68
        if lt < b1:
            draw_top_header(
                dr,
                "06 · REAL NSE 15–35 DTE VERTICAL SPREADS",
                "+55.83% Out-of-Sample Return · 0.87 Sharpe · 1.13 Calmar",
                "Executed on actual 2024–2026 liquid NSE option chains (15 bps/side + 6.5% RBI T-Bill yield).",
                tag_color=(16, 185, 129),
            )
            frame = paste_centered_zoom(frame, card_fig5, W // 2, 545, zoom=0.96 + 0.035 * ease_out(lt / b1), alpha=ease_out(lt / 0.5))
            dr = ImageDraw.Draw(frame)
            draw_pill(dr, 110, 910, 410, 108, "Vol-Scaled Spreads", "+55.83% (+17.3% CAGR)", (16, 185, 129), val_size=29)
            draw_pill(dr, 545, 910, 410, 108, "Risk-Adjusted Alpha", "Sharpe 0.87 · Sortino 1.32", (56, 189, 248), val_size=28)
            draw_pill(dr, 980, 910, 410, 108, "Max Drawdown Cut", "-41.15%  →  -15.26%", (245, 158, 11), val_size=29)
            draw_pill(dr, 1415, 910, 410, 108, "vs. NIFTY Buy & Hold", "+17.42% · SR 0.49 · DD -15.8%", (148, 163, 184), val_size=24)
            return frame
        elif lt < b2:
            tb = lt - b1
            p = ease_out(tb / 0.65)
            draw_top_header(
                dr,
                "06 · CAUSAL CRASH PROTECTION IN REAL INDIAN SHOCKS",
                "VIX Volatility Targeting + (-10% / -5%) HWM Drawdown Throttle",
                "100% backward-looking risk scaling verified by mathematical future-perturbation causality proofs.",
                tag_color=(245, 158, 11),
            )
            # Two side-by-side real crash proof cards
            cy = int(245 + (1 - p) * 40)
            # Card 1: June 4 Election Shock
            dr.rounded_rectangle([95, cy, 935, cy + 585], radius=24, fill=(18, 30, 50, 245), outline=(245, 158, 11, 180), width=2)
            dr.text((135, cy + 32), "PROOF 1 · JUNE 4, 2024 INDIA ELECTION SHOCK", font=font("bold", 22), fill=(251, 191, 36, 255))
            dr.text((135, cy + 72), "NIFTY Trade #8 (May 16 → Jun 04)", font=font("bold", 38), fill=(255, 255, 255, 255))
            dr.text((135, cy + 132), "Spiking India VIX + causal drawdown throttle", font=font("regular", 25), fill=(203, 213, 225, 255))
            dr.text((135, cy + 166), "slashed exposure automatically before crash:", font=font("regular", 25), fill=(203, 213, 225, 255))
            draw_pill(dr, 135, cy + 235, 760, 125, "Dynamic Sleeve Allocation", "10.0% Flat   →   2.1% Throttled", (245, 158, 11), val_size=36)
            draw_pill(dr, 135, cy + 390, 760, 125, "Single-Trade Portfolio Loss", "-5.54%   →   Just -1.16% (-2.35% Win DD)", (16, 185, 129), val_size=32)

            # Card 2: Oct 2024 - Feb 2025 FII Correction
            dr.rounded_rectangle([985, cy, 1825, cy + 585], radius=24, fill=(16, 36, 42, 245), outline=(16, 185, 129, 180), width=2)
            dr.text((1025, cy + 32), "PROOF 2 · OCT 2024 – FEB 2025 FII CORRECTION", font=font("bold", 22), fill=(52, 211, 153, 255))
            dr.text((1025, cy + 72), "5-Month Equity Drawdown", font=font("bold", 38), fill=(255, 255, 255, 255))
            dr.text((1025, cy + 132), "Bear Put Vertical Spreads captured sustained", font=font("regular", 25), fill=(203, 213, 225, 255))
            dr.text((1025, cy + 166), "downside trends with half the drawdown:", font=font("regular", 25), fill=(203, 213, 225, 255))
            draw_pill(dr, 1025, cy + 235, 760, 125, "Vol-Scaled Real Spreads Return", "+44.17%  (vs. NIFTY -14.67%)", (16, 185, 129), val_size=34)
            draw_pill(dr, 1025, cy + 390, 760, 125, "Window Max Drawdown", "-7.05%  (vs. NIFTY -15.65%)", (56, 189, 248), val_size=34)

            draw_centered_text(dr, "Formula:  sleeve = clip(0.06 × 14 / VIX_t, 3%, 7.5%) × HWM_Throttle(DD ≤ -10% → 0.5×)", W / 2, 890, font("monob", 25), (148, 163, 184, 255))
            return frame
        else:
            tb = lt - b2
            draw_top_header(
                dr,
                "06 · 30-POINT PARAMETER STABILITY PLATEAU",
                "Zero Cherry-Picking Across Sleeves & Extreme Slippage",
                "5 Base Sleeves (4%–8%) × 3 One-Way Slippage Tiers (15, 25, 35 bps/side) — smooth, monotonic profitability.",
                tag_color=(16, 185, 129),
            )
            frame = paste_centered_zoom(frame, card_fig6, W // 2, 545, zoom=0.96 + 0.035 * ease_out(tb / (dur - b2)), alpha=ease_out(tb / 0.5))
            dr = ImageDraw.Draw(frame)
            draw_pill(dr, 140, 910, 520, 108, "Every NIFTY Grid Point", "+44.1% to +60.9% Return", (16, 185, 129), val_size=31)
            draw_pill(dr, 700, 910, 520, 108, "Sharpe / Calmar Range", "0.76–0.97 SR · 0.91–1.27 Calmar", (56, 189, 248), val_size=27)
            draw_pill(dr, 1260, 910, 520, 108, "Slippage Stress (35 bps)", "Strictly Monotonic Decay", (245, 158, 11), val_size=30)
            return frame

    def render_scene8(lt: float, dur: float) -> Image.Image:
        # Beat 8a: Cross-Index BANKNIFTY Generalization -> Beat 8b: ONNX INT8 & GTX 1650 Pareto (Fig 7)
        frame = BG_DARK.copy().convert("RGBA")
        dr = ImageDraw.Draw(frame)
        split = dur * 0.48
        if lt < split:
            p = ease_out(lt / 0.65)
            draw_top_header(
                dr,
                "07 · CROSS-INDEX GENERALIZATION (100% FROZEN RULES)",
                "NIFTY 50  vs.  BANKNIFTY Out-of-Sample Transfer",
                "Zero hyperparameter retuning: identical models, 700 OOF dates, DTE rules, and VIX drawdown throttle.",
                tag_color=(56, 189, 248),
            )
            cy = int(235 + (1 - p) * 35)
            # Left: What Transferred Strongly
            dr.rounded_rectangle([95, cy, 1120, cy + 630], radius=24, fill=(16, 34, 42, 245), outline=(16, 185, 129, 175), width=2)
            dr.text((135, cy + 32), "WHAT TRANSFERRED STRONGLY ON BANKNIFTY", font=font("bold", 24), fill=(52, 211, 153, 255))
            rows = [
                ("Weekly Trend Regime", "92.14% Acc · 0.9775 AUC · DM p=0.00048 ***", (16, 185, 129)),
                ("Trend-Shield v4", "+8.31% Ret · Cut Max DD by -7.53 pp", (56, 189, 248)),
                ("VIX Drawdown Throttle", "Slashed Max DD -39.91 pp (-59.7% → -19.8%)", (245, 158, 11)),
                ("Options SHAP & INT8", "4/5 Top Drivers = Options · 2.52× CPU (6.75 ms)", (168, 85, 247)),
            ]
            for i, (lbl, val, acc) in enumerate(rows):
                draw_pill(dr, 135, cy + 90 + i * 130, 945, 110, lbl, val, acc, val_size=28)

            # Right: Honest Out-of-Sample Limitation
            dr.rounded_rectangle([1165, cy, 1825, cy + 630], radius=24, fill=(32, 26, 40, 245), outline=(245, 158, 11, 165), width=2)
            dr.text((1205, cy + 32), "HONEST SCIENTIFIC FINDING", font=font("bold", 24), fill=(251, 191, 36, 255))
            dr.text((1205, cy + 88), "Zero Cherry-Picking", font=font("bold", 42), fill=(255, 255, 255, 255))
            lines = [
                "Unretuned 5-day short Bear Put",
                "spreads lost -5.49% during Bank",
                "Nifty's strong +31.95% rally.",
                "",
                "Key Takeaway:",
                "• Risk control, regime shielding,",
                "  options signal & ONNX generalize.",
                "• Directional spread triggers need",
                "  asset-specific volatility calibration.",
            ]
            for j, ln in enumerate(lines):
                col = (255, 255, 255, 255) if ln.startswith("Key") else (203, 213, 225, 255)
                f_ln = font("bold", 25) if ln.startswith("Key") else font("regular", 24)
                dr.text((1205, cy + 168 + j * 44), ln, font=f_ln, fill=col)
            return frame
        else:
            tb = lt - split
            draw_top_header(
                dr,
                "08 · ONNX DYNAMIC INT8 EDGE OPTIMIZATION",
                "3.47× Smaller (6.11 MiB) · 2.52× Faster CPU · Zero GPU",
                "Hardware Insight: GTX 1650 (Turing TU117) lacks FP16 Tensor Cores — ONNX INT8 beats GPU FP32 on CPU!",
                tag_color=(168, 85, 247),
            )
            frame = paste_centered_zoom(frame, card_fig7, W // 2, 545, zoom=0.96 + 0.035 * ease_out(tb / (dur - split)), alpha=ease_out(tb / 0.5))
            dr = ImageDraw.Draw(frame)
            draw_pill(dr, 140, 910, 520, 108, "Model Size Compression", "21.16 MiB  →  6.11 MiB (3.47×)", (168, 85, 247), val_size=30)
            draw_pill(dr, 700, 910, 520, 108, "Solo CPU Inference (B=1)", "6.75 ms (BANKN) · 12.55 ms (NIFTY)", (16, 185, 129), val_size=26)
            draw_pill(dr, 1260, 910, 520, 108, "Fold-5 OOF Fidelity", "F1 Improved: 0.6047 → 0.6441", (56, 189, 248), val_size=28)
            return frame

    def render_scene9(lt: float, dur: float) -> Image.Image:
        # Punchy ViDEX-style Electric Blue Closing Montage + VIT Pune Team Credits!
        frame = BG_BLUE.copy().convert("RGBA")
        dr = ImageDraw.Draw(frame)
        if lt < 1.7:
            p = ease_out(lt / 0.4)
            draw_centered_text(dr, "Zero Leakage.", W / 2, 460 + int((1 - p) * 30), font("bold", 104), (255, 255, 255, int(255 * p)))
        elif lt < 3.4:
            p = ease_out((lt - 1.7) / 0.4)
            draw_centered_text(dr, "Dual Explainability.", W / 2, 460 + int((1 - p) * 30), font("bold", 104), (255, 255, 255, int(255 * p)))
        elif lt < 5.3:
            p = ease_out((lt - 3.4) / 0.4)
            draw_centered_text(dr, "Institutional Risk Control.", W / 2, 460 + int((1 - p) * 30), font("bold", 96), (255, 255, 255, int(255 * p)))
        elif lt < 7.0:
            p = ease_out((lt - 5.3) / 0.4)
            draw_centered_text(dr, "6.11 MiB Edge Speed.", W / 2, 460 + int((1 - p) * 30), font("bold", 104), (255, 255, 255, int(255 * p)))
        else:
            tb = lt - 7.0
            p = ease_out(tb / 0.65)
            y0 = 195 + int((1 - p) * 35)
            draw_centered_text(dr, "OPTIONEDGE", W / 2, y0, font("bold", 136), (255, 255, 255, 255))
            uw = int(430 * ease_out((tb - 0.15) / 0.55))
            if uw > 4:
                dr.rounded_rectangle([W // 2 - uw, y0 + 165, W // 2 + uw, y0 + 173], radius=4, fill=(186, 230, 253, 255))
            draw_centered_text(dr, "Multi-Modal ViT + Black-76 Options Analytics with ONNX INT8", W / 2, y0 + 198, font("semibold", 34), (224, 242, 254, 255))

            # Verification pill
            dr.rounded_rectangle([W // 2 - 340, y0 + 270, W // 2 + 340, y0 + 324], radius=27, fill=(10, 28, 68, 210), outline=(186, 230, 253, 180), width=2)
            draw_centered_text(dr, "15 / 15 Automated Pytest Causality & Parity Audits Passed", W / 2, y0 + 283, font("bold", 22), (52, 211, 153, 255))

            # Credits card (VIT Pune)
            cy = y0 + 385
            dr.rounded_rectangle([240, cy, W - 240, cy + 235], radius=22, fill=(10, 24, 58, 210), outline=(186, 230, 253, 120), width=2)
            draw_centered_text(dr, "VISHWAKARMA INSTITUTE OF TECHNOLOGY, PUNE  ·  DEPT. OF AI & DS", W / 2, cy + 28, font("bold", 22), (125, 211, 252, 255))
            draw_centered_text(dr, "Faculty Guide:  Prof. Gopal Upadhye", W / 2, cy + 74, font("semibold", 28), (255, 255, 255, 255))
            draw_centered_text(dr, "Tanay Agrawal   ·   Mohit Agrawal   ·   Ayush Bagde   ·   Vibhav Bagade   ·   Shreyash Bhandare", W / 2, cy + 130, font("regular", 25), (226, 232, 240, 255))
            draw_centered_text(dr, "Academic Research Prototype — Not Financial Advice", W / 2, cy + 185, font("light", 19), (148, 163, 184, 255))
        return frame

    render_map = {
        "scene1_hook": render_scene1,
        "scene2_reveal": render_scene2,
        "scene3_terminal": render_scene3,
        "scene4_black76": render_scene4,
        "scene5_fusion": render_scene5,
        "scene6_explain_stats": render_scene6,
        "scene7_backtest": render_scene7,
        "scene8_cross_onnx": render_scene8,
        "scene9_finale": render_scene9,
    }
    ordered = meta["scenes"]

    # Launch ffmpeg pipe (H.264 1080p 30fps + AAC 192k + faststart)
    cmd = [
        FFMPEG, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(AUDIO_WAV),
        "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    # Save 6 keyframe PNGs along the way so we can visually verify every scene!
    preview_dir = ROOT / "video_assets" / "keyframes"
    preview_dir.mkdir(parents=True, exist_ok=True)
    keyframe_times = {
        "kf1_hook_leak.png": scenes["scene1_hook"]["start"] + 15.0,
        "kf2_brand_reveal.png": scenes["scene2_reveal"]["start"] + 6.5,
        "kf3_laptop_ui.png": scenes["scene3_terminal"]["start"] + 4.5,
        "kf4_black76_smile.png": scenes["scene4_black76"]["start"] + 15.0,
        "kf5_vit_attention.png": scenes["scene5_fusion"]["start"] + 14.0,
        "kf6_backtest_equity.png": scenes["scene7_backtest"]["start"] + 6.0,
        "kf7_onnx_pareto.png": scenes["scene8_cross_onnx"]["start"] + 22.0,
        "kf8_finale_credits.png": scenes["scene9_finale"]["start"] + 10.5,
    }
    saved_kfs: set[str] = set()

    fade_dur = 0.35
    try:
        for f_idx in range(total_frames):
            t_now = f_idx / FPS
            # Find active scene
            s_idx = len(ordered) - 1
            for i, sc in enumerate(ordered):
                if t_now < sc["end"]:
                    s_idx = i
                    break
            sc = ordered[s_idx]
            lt = max(0.0, t_now - sc["start"])
            frame = render_map[sc["id"]](lt, sc["duration"])

            # Smooth crossfade with previous scene at boundary
            if s_idx > 0 and lt < fade_dur:
                prev_sc = ordered[s_idx - 1]
                prev_frame = render_map[prev_sc["id"]](prev_sc["duration"], prev_sc["duration"])
                alpha = ease_in_out(lt / fade_dur)
                frame = Image.blend(prev_frame, frame, alpha)

            # Fade in from black at very start & fade out softly at very end
            if t_now < 0.45:
                blk = Image.new("RGBA", (W, H), (0, 0, 0, 255))
                frame = Image.blend(blk, frame, ease_out(t_now / 0.45))
            elif t_now > total_sec - 0.8:
                blk = Image.new("RGBA", (W, H), (0, 0, 0, 255))
                frame = Image.blend(frame, blk, ease_in_out((t_now - (total_sec - 0.8)) / 0.8))

            blue_mode = sc["id"] in ("scene2_reveal", "scene9_finale")
            frame = add_progress_bar(frame, t_now / total_sec, blue_mode=blue_mode)
            rgb = frame.convert("RGB")

            for kname, kt in keyframe_times.items():
                if kname not in saved_kfs and abs(t_now - kt) < (0.6 / FPS):
                    rgb.save(preview_dir / kname)
                    saved_kfs.add(kname)

            proc.stdin.write(rgb.tobytes())

            if (f_idx + 1) % 600 == 0 or f_idx == total_frames - 1:
                elapsed = time.time() - t_start_wall
                pct = 100.0 * (f_idx + 1) / total_frames
                print(f"Rendered {f_idx + 1}/{total_frames} frames ({pct:5.1f}%) in {elapsed:.1f}s")
    finally:
        if proc.stdin:
            proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg exited with code {rc}:\n{stderr_out[-1500:]}")

    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"SUCCESS: {OUT_MP4} ({size_mb:.2f} MiB, {total_sec:.2f}s, 1920x1080 @ 30 FPS)")


if __name__ == "__main__":
    main()
