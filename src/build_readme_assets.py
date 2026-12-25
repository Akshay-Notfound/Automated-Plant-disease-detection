"""Generate GitHub-native animated SVGs and Grad-CAM cross-fade GIF for README.md."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from src.config import MODELS_DIR, PROJECT_ROOT, SAMPLE_IMAGES_DIR, display_label
from src.data_prep import get_eval_transforms
from src.gradcam import GradCAM, overlay_heatmap
from src.models import build_model, get_target_layer
from src.recommendations import get_recommendation

ASSETS_DIR = PROJECT_ROOT / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def write_hero_banner_svg() -> Path:
    svg = """<svg width="1200" height="310" viewBox="0 0 1200 310" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1200" y2="310" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#052e2b">
        <animate attributeName="stop-color" values="#052e2b;#064e3b;#0c4a6e;#052e2b" dur="12s" repeatCount="indefinite"/>
      </stop>
      <stop offset="50%" stop-color="#0f766e">
        <animate attributeName="stop-color" values="#0f766e;#047857;#0369a1;#0f766e" dur="12s" repeatCount="indefinite"/>
      </stop>
      <stop offset="100%" stop-color="#0284c7">
        <animate attributeName="stop-color" values="#0284c7;#0d9488;#065f46;#0284c7" dur="12s" repeatCount="indefinite"/>
      </stop>
    </linearGradient>
    <linearGradient id="scanGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#34d399" stop-opacity="0"/>
      <stop offset="50%" stop-color="#6ee7b7" stop-opacity="0.85"/>
      <stop offset="100%" stop-color="#34d399" stop-opacity="0"/>
    </linearGradient>
    <radialGradient id="glow" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#34d399" stop-opacity="0.28"/>
      <stop offset="100%" stop-color="#34d399" stop-opacity="0"/>
    </radialGradient>
    <clipPath id="rounded">
      <rect width="1200" height="310" rx="20"/>
    </clipPath>
    <clipPath id="scanBox">
      <rect x="920" y="55" width="200" height="200" rx="24"/>
    </clipPath>
    <style>
      .title { font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; font-size: 56px; font-weight: 800; fill: #ffffff; letter-spacing: -1px; }
      .sub { font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; font-size: 20px; font-weight: 500; fill: #d1fae5; }
      .tag { font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; font-size: 13px; font-weight: 700; fill: #ecfdf5; letter-spacing: 0.8px; }
      .mono { font-family: 'Consolas', 'Courier New', monospace; font-size: 12px; fill: #a7f3d0; }
      @keyframes floatSlow {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
      }
      @keyframes fadeInUp {
        0% { opacity: 0; transform: translateY(14px); }
        100% { opacity: 1; transform: translateY(0); }
      }
      .t1 { animation: fadeInUp 0.9s ease-out both; }
      .t2 { animation: fadeInUp 1.1s ease-out 0.15s both; }
      .t3 { animation: fadeInUp 1.2s ease-out 0.3s both; }
      .leafFloat { animation: floatSlow 5s ease-in-out infinite; }
    </style>
  </defs>

  <g clip-path="url(#rounded)">
    <rect width="1200" height="310" fill="url(#bgGrad)"/>

    <!-- Subtle grid overlay -->
    <g stroke="#ffffff" stroke-opacity="0.06" stroke-width="1">
      <line x1="0" y1="62" x2="1200" y2="62"/>
      <line x1="0" y1="124" x2="1200" y2="124"/>
      <line x1="0" y1="186" x2="1200" y2="186"/>
      <line x1="0" y1="248" x2="1200" y2="248"/>
      <line x1="150" y1="0" x2="150" y2="310"/>
      <line x1="300" y1="0" x2="300" y2="310"/>
      <line x1="450" y1="0" x2="450" y2="310"/>
      <line x1="600" y1="0" x2="600" y2="310"/>
      <line x1="750" y1="0" x2="750" y2="310"/>
      <line x1="900" y1="0" x2="900" y2="310"/>
      <line x1="1050" y1="0" x2="1050" y2="310"/>
    </g>

    <!-- Ambient glowing orbs -->
    <circle cx="1020" cy="155" r="190" fill="url(#glow)"/>
    <circle cx="110" cy="40" r="160" fill="url(#glow)" opacity="0.5"/>

    <!-- Floating particles -->
    <circle cx="720" cy="60" r="3" fill="#6ee7b7" opacity="0.7">
      <animate attributeName="cy" values="60;42;60" dur="4s" repeatCount="indefinite"/>
    </circle>
    <circle cx="810" cy="240" r="4" fill="#7dd3fc" opacity="0.6">
      <animate attributeName="cy" values="240;218;240" dur="5.5s" repeatCount="indefinite"/>
    </circle>
    <circle cx="880" cy="95" r="2.5" fill="#a7f3d0" opacity="0.8">
      <animate attributeName="cy" values="95;112;95" dur="4.8s" repeatCount="indefinite"/>
    </circle>

    <!-- Left Content -->
    <g class="t1">
      <rect x="64" y="48" width="298" height="30" rx="15" fill="#ffffff" fill-opacity="0.14" stroke="#6ee7b7" stroke-opacity="0.55"/>
      <circle cx="82" cy="63" r="5" fill="#4ade80">
        <animate attributeName="opacity" values="1;0.35;1" dur="1.8s" repeatCount="indefinite"/>
      </circle>
      <text x="96" y="68" class="tag">LIVE AI  •  96.26% TEST ACCURACY</text>
    </g>

    <text x="64" y="148" class="title t1">LeafGuard AI</text>
    <text x="64" y="188" class="sub t2">Automated Plant Disease Detection using Deep Learning</text>
    <text x="64" y="216" class="sub t2" opacity="0.85">EfficientNet-B0  •  Grad-CAM Explainability  •  Streamlit Cloud App</text>

    <g class="t3">
      <rect x="64" y="242" width="142" height="28" rx="8" fill="#064e3b" fill-opacity="0.7" stroke="#34d399" stroke-opacity="0.45"/>
      <text x="80" y="261" class="mono">38 Disease Classes</text>

      <rect x="218" y="242" width="124" height="28" rx="8" fill="#064e3b" fill-opacity="0.7" stroke="#34d399" stroke-opacity="0.45"/>
      <text x="235" y="261" class="mono">14 Crop Species</text>

      <rect x="354" y="242" width="138" height="28" rx="8" fill="#064e3b" fill-opacity="0.7" stroke="#34d399" stroke-opacity="0.45"/>
      <text x="371" y="261" class="mono">54,305 Leaf Imgs</text>

      <rect x="504" y="242" width="132" height="28" rx="8" fill="#064e3b" fill-opacity="0.7" stroke="#34d399" stroke-opacity="0.45"/>
      <text x="520" y="261" class="mono">79.2 ms Latency</text>
    </g>

    <!-- Right AI Leaf Scanner Visual -->
    <g class="leafFloat">
      <rect x="920" y="55" width="200" height="200" rx="24" fill="#022c22" fill-opacity="0.58" stroke="#6ee7b7" stroke-opacity="0.45" stroke-width="1.5"/>

      <!-- Corner reticle brackets -->
      <path d="M940 90 L940 75 L955 75" stroke="#34d399" stroke-width="3" stroke-linecap="round"/>
      <path d="M1085 75 L1100 75 L1100 90" stroke="#34d399" stroke-width="3" stroke-linecap="round"/>
      <path d="M940 220 L940 235 L955 235" stroke="#34d399" stroke-width="3" stroke-linecap="round"/>
      <path d="M1085 235 L1100 235 L1100 220" stroke="#34d399" stroke-width="3" stroke-linecap="round"/>

      <!-- Stylized Leaf + Veins -->
      <path d="M1020 92 C1068 106 1080 156 1044 198 C1027 215 1012 216 998 200 C962 162 974 108 1020 92 Z" fill="#10b981" fill-opacity="0.82" stroke="#a7f3d0" stroke-width="2"/>
      <path d="M1020 104 L1020 218" stroke="#ecfdf5" stroke-width="2.2" stroke-linecap="round"/>
      <path d="M1020 132 L1046 122 M1020 156 L1052 146 M1020 180 L1044 174 M1020 138 L994 126 M1020 162 L988 152 M1020 184 L996 176" stroke="#d1fae5" stroke-width="1.6" stroke-linecap="round" opacity="0.85"/>

      <!-- Simulated Grad-CAM Lesion Hotspot -->
      <circle cx="1040" cy="158" r="18" fill="#ef4444" fill-opacity="0.55">
        <animate attributeName="r" values="14;22;14" dur="2.6s" repeatCount="indefinite"/>
        <animate attributeName="fill-opacity" values="0.35;0.7;0.35" dur="2.6s" repeatCount="indefinite"/>
      </circle>
      <circle cx="1040" cy="158" r="8" fill="#fde047" fill-opacity="0.85"/>

      <!-- Animated Horizontal Scan Bar -->
      <g clip-path="url(#scanBox)">
        <rect x="920" y="55" width="200" height="36" fill="url(#scanGrad)">
          <animate attributeName="y" values="40;235;40" dur="3.4s" repeatCount="indefinite"/>
        </rect>
      </g>
    </g>

    <!-- Bottom accent line -->
    <rect x="0" y="304" width="1200" height="6" fill="#34d399" fill-opacity="0.85"/>
  </g>
</svg>
"""
    out = ASSETS_DIR / "hero_banner.svg"
    out.write_text(svg, encoding="utf-8")
    return out


def write_pipeline_svg() -> Path:
    svg = """<svg width="1180" height="175" viewBox="0 0 1180 175" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <style>
      .cardTitle { font-family: 'Segoe UI', system-ui, sans-serif; font-size: 15px; font-weight: 700; fill: #f8fafc; }
      .cardSub { font-family: 'Segoe UI', system-ui, sans-serif; font-size: 12px; fill: #cbd5e1; }
      .stepNum { font-family: 'Consolas', monospace; font-size: 11px; font-weight: 700; fill: #34d399; }
    </style>
    <linearGradient id="cardBg" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#0f172a"/>
      <stop offset="100%" stop-color="#1e293b"/>
    </linearGradient>
    <filter id="dotGlow" x="-100%" y="-100%" width="300%" height="300%">
      <feGaussianBlur stdDeviation="3" result="blur"/>
      <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
    </filter>
  </defs>

  <rect width="1180" height="175" rx="16" fill="#0b1120" stroke="#1e293b" stroke-width="1.5"/>

  <!-- Connectors -->
  <line x1="205" y1="88" x2="255" y2="88" stroke="#334155" stroke-width="3" stroke-dasharray="6 4"/>
  <line x1="440" y1="88" x2="490" y2="88" stroke="#334155" stroke-width="3" stroke-dasharray="6 4"/>
  <line x1="675" y1="88" x2="725" y2="88" stroke="#334155" stroke-width="3" stroke-dasharray="6 4"/>
  <line x1="910" y1="88" x2="960" y2="88" stroke="#334155" stroke-width="3" stroke-dasharray="6 4"/>

  <!-- Traveling glowing signal dots -->
  <circle r="5" cy="88" fill="#34d399" filter="url(#dotGlow)">
    <animate attributeName="cx" values="205;255" dur="1.4s" repeatCount="indefinite"/>
  </circle>
  <circle r="5" cy="88" fill="#38bdf8" filter="url(#dotGlow)">
    <animate attributeName="cx" values="440;490" dur="1.4s" begin="0.35s" repeatCount="indefinite"/>
  </circle>
  <circle r="5" cy="88" fill="#a78bfa" filter="url(#dotGlow)">
    <animate attributeName="cx" values="675;725" dur="1.4s" begin="0.7s" repeatCount="indefinite"/>
  </circle>
  <circle r="5" cy="88" fill="#fb923c" filter="url(#dotGlow)">
    <animate attributeName="cx" values="910;960" dur="1.4s" begin="1.05s" repeatCount="indefinite"/>
  </circle>

  <!-- Step 1 -->
  <g transform="translate(20, 28)">
    <rect width="185" height="120" rx="14" fill="url(#cardBg)" stroke="#10b981" stroke-opacity="0.6" stroke-width="1.5"/>
    <text x="16" y="28" class="stepNum">STEP 01</text>
    <text x="16" y="58" class="cardTitle">Leaf Image Input</text>
    <text x="16" y="80" class="cardSub">JPG / PNG upload or</text>
    <text x="16" y="98" class="cardSub">12 built-in demo leaves</text>
  </g>

  <!-- Step 2 -->
  <g transform="translate(255, 28)">
    <rect width="185" height="120" rx="14" fill="url(#cardBg)" stroke="#0ea5e9" stroke-opacity="0.6" stroke-width="1.5"/>
    <text x="16" y="28" class="stepNum" style="fill:#38bdf8">STEP 02</text>
    <text x="16" y="58" class="cardTitle">Preprocessing</text>
    <text x="16" y="80" class="cardSub">Resize 224x224, scale,</text>
    <text x="16" y="98" class="cardSub">ImageNet norm &amp; aug</text>
  </g>

  <!-- Step 3 -->
  <g transform="translate(490, 28)">
    <rect width="185" height="120" rx="14" fill="url(#cardBg)" stroke="#8b5cf6" stroke-opacity="0.7" stroke-width="1.8"/>
    <text x="16" y="28" class="stepNum" style="fill:#c4b5fd">STEP 03</text>
    <text x="16" y="58" class="cardTitle">EfficientNet-B0</text>
    <text x="16" y="80" class="cardSub">Transfer learning (38 cls)</text>
    <text x="16" y="98" class="cardSub">96.26% acc • 15.76 MB</text>
  </g>

  <!-- Step 4 -->
  <g transform="translate(725, 28)">
    <rect width="185" height="120" rx="14" fill="url(#cardBg)" stroke="#f97316" stroke-opacity="0.6" stroke-width="1.5"/>
    <text x="16" y="28" class="stepNum" style="fill:#fdba74">STEP 04</text>
    <text x="16" y="58" class="cardTitle">Grad-CAM XAI</text>
    <text x="16" y="80" class="cardSub">Real-time attention map</text>
    <text x="16" y="98" class="cardSub">highlighting lesions</text>
  </g>

  <!-- Step 5 -->
  <g transform="translate(960, 28)">
    <rect width="198" height="120" rx="14" fill="url(#cardBg)" stroke="#22c55e" stroke-opacity="0.7" stroke-width="1.5"/>
    <text x="16" y="28" class="stepNum" style="fill:#86efac">STEP 05</text>
    <text x="16" y="58" class="cardTitle">Actionable Advice</text>
    <text x="16" y="80" class="cardSub">Severity, pathogen &amp;</text>
    <text x="16" y="98" class="cardSub">treatment for all 38 cls</text>
  </g>
</svg>
"""
    out = ASSETS_DIR / "pipeline.svg"
    out.write_text(svg, encoding="utf-8")
    return out


def write_kpi_cards_svg() -> Path:
    svg = """<svg width="1180" height="150" viewBox="0 0 1180 150" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <style>
      .lbl { font-family: 'Segoe UI', system-ui, sans-serif; font-size: 12px; font-weight: 700; fill: #94a3b8; letter-spacing: 0.9px; }
      .val { font-family: 'Segoe UI', system-ui, sans-serif; font-size: 34px; font-weight: 800; fill: #f8fafc; }
      .note { font-family: 'Segoe UI', system-ui, sans-serif; font-size: 12px; fill: #cbd5e1; }
    </style>
  </defs>

  <!-- Card 1 -->
  <g transform="translate(0, 8)">
    <rect width="278" height="134" rx="16" fill="#0f172a" stroke="#10b981" stroke-opacity="0.55" stroke-width="1.5"/>
    <text x="22" y="34" class="lbl">HELD-OUT ACCURACY</text>
    <text x="22" y="78" class="val" style="fill:#34d399">96.26%</text>
    <text x="22" y="100" class="note">+36.7 pp vs. Scratch CNN</text>
    <rect x="22" y="112" width="234" height="8" rx="4" fill="#1e293b"/>
    <rect x="22" y="112" width="0" height="8" rx="4" fill="#10b981">
      <animate attributeName="width" from="0" to="225" dur="1.3s" fill="freeze"/>
    </rect>
  </g>

  <!-- Card 2 -->
  <g transform="translate(300, 8)">
    <rect width="278" height="134" rx="16" fill="#0f172a" stroke="#0ea5e9" stroke-opacity="0.55" stroke-width="1.5"/>
    <text x="22" y="34" class="lbl">MACRO F1-SCORE</text>
    <text x="22" y="78" class="val" style="fill:#38bdf8">96.22%</text>
    <text x="22" y="100" class="note">Balanced across all 38 classes</text>
    <rect x="22" y="112" width="234" height="8" rx="4" fill="#1e293b"/>
    <rect x="22" y="112" width="0" height="8" rx="4" fill="#0ea5e9">
      <animate attributeName="width" from="0" to="225" dur="1.3s" begin="0.15s" fill="freeze"/>
    </rect>
  </g>

  <!-- Card 3 -->
  <g transform="translate(600, 8)">
    <rect width="278" height="134" rx="16" fill="#0f172a" stroke="#8b5cf6" stroke-opacity="0.55" stroke-width="1.5"/>
    <text x="22" y="34" class="lbl">PLANTVILLAGE DATASET</text>
    <text x="22" y="78" class="val" style="fill:#c4b5fd">54,305</text>
    <text x="22" y="100" class="note">14 crops • 38 classes • 2,945 test</text>
    <rect x="22" y="112" width="234" height="8" rx="4" fill="#1e293b"/>
    <rect x="22" y="112" width="0" height="8" rx="4" fill="#8b5cf6">
      <animate attributeName="width" from="0" to="234" dur="1.3s" begin="0.3s" fill="freeze"/>
    </rect>
  </g>

  <!-- Card 4 -->
  <g transform="translate(900, 8)">
    <rect width="278" height="134" rx="16" fill="#0f172a" stroke="#f97316" stroke-opacity="0.55" stroke-width="1.5"/>
    <text x="22" y="34" class="lbl">CPU LATENCY / SIZE</text>
    <text x="22" y="78" class="val" style="fill:#fb923c">79.2 ms</text>
    <text x="22" y="100" class="note">Compact 15.76 MB checkpoint</text>
    <rect x="22" y="112" width="234" height="8" rx="4" fill="#1e293b"/>
    <rect x="22" y="112" width="0" height="8" rx="4" fill="#f97316">
      <animate attributeName="width" from="0" to="204" dur="1.3s" begin="0.45s" fill="freeze"/>
    </rect>
  </g>
</svg>
"""
    out = ASSETS_DIR / "kpi_cards.svg"
    out.write_text(svg, encoding="utf-8")
    return out


def write_footer_wave_svg() -> Path:
    svg = """<svg width="1200" height="110" viewBox="0 0 1200 110" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="waveGrad" x1="0" y1="0" x2="1200" y2="0" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#052e2b"/>
      <stop offset="50%" stop-color="#0f766e"/>
      <stop offset="100%" stop-color="#0284c7"/>
    </linearGradient>
  </defs>
  <path fill="url(#waveGrad)" fill-opacity="0.45">
    <animate attributeName="d" dur="8s" repeatCount="indefinite"
      values="M0,45 C300,95 600,5 900,55 C1050,80 1150,40 1200,45 L1200,110 L0,110 Z;
              M0,60 C320,10 640,90 940,35 C1080,12 1150,65 1200,55 L1200,110 L0,110 Z;
              M0,45 C300,95 600,5 900,55 C1050,80 1150,40 1200,45 L1200,110 L0,110 Z"/>
  </path>
  <path fill="url(#waveGrad)" fill-opacity="0.92">
    <animate attributeName="d" dur="6s" repeatCount="indefinite"
      values="M0,62 C260,25 580,98 880,48 C1040,22 1140,68 1200,62 L1200,110 L0,110 Z;
              M0,50 C280,92 600,22 900,72 C1060,96 1140,42 1200,50 L1200,110 L0,110 Z;
              M0,62 C260,25 580,98 880,48 C1040,22 1140,68 1200,62 L1200,110 L0,110 Z"/>
  </path>
  <text x="600" y="92" text-anchor="middle" font-family="Segoe UI, system-ui, sans-serif" font-size="13" font-weight="600" fill="#ecfdf5">
    LeafGuard AI  •  Built with PyTorch, EfficientNet-B0, Grad-CAM &amp; Streamlit
  </text>
</svg>
"""
    out = ASSETS_DIR / "footer_wave.svg"
    out.write_text(svg, encoding="utf-8")
    return out


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def build_gradcam_transition_gif() -> Path:
    """Create a smooth cross-fade animated GIF showing real Leaf -> Heatmap -> Overlay transitions."""
    ckpt = torch.load(MODELS_DIR / "best_model.pt", map_location="cpu", weights_only=True)
    model = build_model(ckpt["arch"], num_classes=ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tf = get_eval_transforms(ckpt["image_size"])
    cam_engine = GradCAM(model, get_target_layer(model, ckpt["arch"]))

    samples = [
        ("potato_late_blight.jpg", "Potato Late Blight"),
        ("tomato_late_blight.jpg", "Tomato Late Blight"),
        ("corn_northern_blight.jpg", "Corn Northern Leaf Blight"),
        ("grape_black_rot.jpg", "Grape Black Rot"),
        ("apple_cedar_rust.jpg", "Apple Cedar Apple Rust"),
    ]

    W, H = 900, 390
    IMG_SZ = 290
    font_title = load_font(26, bold=True)
    font_sub = load_font(16, bold=False)
    font_badge = load_font(14, bold=True)
    font_small = load_font(13, bold=False)

    def make_card(img_pil: Image.Image, stage_label: str, raw_label: str, conf: float, latency_ms: float) -> Image.Image:
        canvas = Image.new("RGB", (W, H), (11, 17, 32))
        draw = ImageDraw.Draw(canvas)

        # Card border & subtle header bar
        draw.rounded_rectangle((10, 10, W - 10, H - 10), radius=18, fill=(15, 23, 42), outline=(30, 41, 59), width=2)
        draw.rounded_rectangle((36, 48, 36 + IMG_SZ, 48 + IMG_SZ), radius=14, outline=(52, 211, 153), width=3)

        # Paste leaf / heatmap / overlay
        leaf_resized = img_pil.resize((IMG_SZ - 6, IMG_SZ - 6), Image.Resampling.LANCZOS)
        canvas.paste(leaf_resized, (39, 51))

        # Stage pill under image
        draw.rounded_rectangle((86, 348, 276, 372), radius=12, fill=(6, 78, 59))
        draw.text((181, 360), stage_label, font=font_badge, fill=(209, 250, 229), anchor="mm")

        # Right side info panel
        x0 = 365
        draw.rounded_rectangle((x0, 48, x0 + 235, 76), radius=12, fill=(6, 95, 70))
        draw.text((x0 + 14, 62), "EFFICIENTNET-B0  •  LIVE", font=font_badge, fill=(236, 253, 245), anchor="lm")

        disp = display_label(raw_label)
        draw.text((x0, 96), disp, font=font_title, fill=(248, 250, 252))

        rec = get_recommendation(raw_label)
        sev = rec["severity"]
        sev_color = (239, 68, 68) if "Critical" in sev else (249, 115, 22) if "High" in sev else (234, 179, 8)
        draw.text((x0, 140), f"Confidence: {conf*100:.1f}%   |   Latency: {latency_ms:.0f} ms   |   Severity: {sev}", font=font_sub, fill=sev_color)

        # Confidence bar
        bar_w = 480
        draw.rounded_rectangle((x0, 172, x0 + bar_w, 188), radius=8, fill=(30, 41, 59))
        fill_w = max(12, int(bar_w * min(conf, 1.0)))
        draw.rounded_rectangle((x0, 172, x0 + fill_w, 188), radius=8, fill=(16, 185, 129))

        # Pathogen + wrapped action
        draw.text((x0, 212), f"Cause: {rec['pathogen']}", font=font_badge, fill=(125, 211, 252))

        words = ("Action: " + rec["action"]).split()
        lines, cur = [], ""
        for w in words:
            trial = (cur + " " + w).strip()
            if len(trial) <= 58:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        y = 242
        for line in lines[:4]:
            draw.text((x0, y), line, font=font_sub, fill=(203, 213, 225))
            y += 24

        draw.text((x0, 355), "LeafGuard AI  •  PlantVillage Held-Out Test Demo", font=font_small, fill=(100, 116, 139))
        return canvas

    frames: list[Image.Image] = []
    durations: list[int] = []

    for filename, _ in samples:
        p = SAMPLE_IMAGES_DIR / filename
        if not p.exists():
            continue
        img = Image.open(p).convert("RGB")
        x = tf(img).unsqueeze(0)
        t0 = time.perf_counter()
        cam, pred_idx, pred_prob, _ = cam_engine.generate(x)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        heatmap_pil, overlay_pil = overlay_heatmap(img, cam, alpha=0.48)
        raw_label = ckpt["class_names"][pred_idx]

        card_orig = make_card(img, "1/3  ORIGINAL LEAF", raw_label, pred_prob, latency_ms)
        card_heat = make_card(heatmap_pil, "2/3  GRAD-CAM HEATMAP", raw_label, pred_prob, latency_ms)
        card_over = make_card(overlay_pil, "3/3  LESION OVERLAY", raw_label, pred_prob, latency_ms)

        # Hold original -> smooth fade -> hold heatmap -> smooth fade -> hold overlay
        frames.append(card_orig)
        durations.append(950)
        for alpha in (0.33, 0.67):
            frames.append(Image.blend(card_orig, card_heat, alpha))
            durations.append(90)
        frames.append(card_heat)
        durations.append(850)
        for alpha in (0.33, 0.67):
            frames.append(Image.blend(card_heat, card_over, alpha))
            durations.append(90)
        frames.append(card_over)
        durations.append(1350)

    cam_engine.remove_hooks()

    out = ASSETS_DIR / "gradcam_transition.gif"
    palette_frames = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for f in frames]
    palette_frames[0].save(
        out,
        save_all=True,
        append_images=palette_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Saved animated GIF -> {out} ({out.stat().st_size/1024:.1f} KB, {len(frames)} frames)")
    return out


def main() -> None:
    print("Generated:", write_hero_banner_svg())
    print("Generated:", write_pipeline_svg())
    print("Generated:", write_kpi_cards_svg())
    print("Generated:", write_footer_wave_svg())
    print("Generated:", build_gradcam_transition_gif())


if __name__ == "__main__":
    main()
