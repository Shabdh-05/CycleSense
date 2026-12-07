"""Generate the 8-slide 16:9 CycleSense Executive Project Presentation (Stage 6).

Run from the CycleSense project root:
    python scripts/create_presentation.py

Outputs strictly:
    reports/CycleSense_Project_Presentation.pptx

All file paths are resolved relative to the CycleSense project root so the script
is fully portable and reproducible. Transient viewport crops of tall full-page
browser screenshots are created inside a temporary directory and cleaned up
automatically after saving the presentation. No existing datasets, models,
notebooks, dashboard code, visualizations, or prior reports are modified.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# Portable paths resolved relative to the CycleSense project root
ROOT = Path(__file__).resolve().parent.parent
VIZ_DIR = ROOT / "visualizations"
SHOT_DIR = VIZ_DIR / "dashboard_screenshots"
OUT_PPTX = ROOT / "reports" / "CycleSense_Project_Presentation.pptx"

REQUIRED_ASSETS = [
    VIZ_DIR / "hourly_demand.png",
    VIZ_DIR / "temperature_demand.png",
    VIZ_DIR / "stat_customer_segments_workingday.png",
    VIZ_DIR / "stat_seasonal_posthoc.png",
    VIZ_DIR / "model_comparison.png",
    VIZ_DIR / "actual_vs_predicted.png",
    SHOT_DIR / "01_executive_overview.png",
    SHOT_DIR / "02_demand_analytics.png",
    SHOT_DIR / "05_demand_prediction.png",
    SHOT_DIR / "06_model_performance.png",
]

# CycleSense Brand Palette
C_DARK_TEAL  = RGBColor(0x0A, 0x34, 0x40)
C_PRIMARY    = RGBColor(0x0F, 0x4C, 0x5C)
C_SECONDARY  = RGBColor(0x2A, 0x6F, 0x97)
C_MINT       = RGBColor(0x24, 0x82, 0x77)
C_AMBER      = RGBColor(0xC2, 0x6A, 0x0A)
C_CORAL      = RGBColor(0xB8, 0x4A, 0x27)
C_BG         = RGBColor(0xF8, 0xFA, 0xFC)
C_SURFACE    = RGBColor(0xEE, 0xF3, 0xF6)
C_WHITE      = RGBColor(0xFF, 0xFF, 0xFF)
C_BORDER     = RGBColor(0xCB, 0xD5, 0xE1)
C_INK        = RGBColor(0x0F, 0x17, 0x2A)
C_MUTED      = RGBColor(0x47, 0x55, 0x69)
C_LIGHT_TXT  = RGBColor(0xD8, 0xE8, 0xEE)
C_SOFT_AMBER = RGBColor(0xFE, 0xF7, 0xE6)
C_SOFT_TEAL  = RGBColor(0xE9, 0xF4, 0xF6)
C_GREEN      = RGBColor(0x15, 0x80, 0x3D)

FONT = "Segoe UI"
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def verify_source_assets() -> None:
    """Ensure all required CycleSense visualizations and dashboard screenshots exist."""
    missing = [str(p.relative_to(ROOT)) for p in REQUIRED_ASSETS if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required CycleSense visualization assets:\n  - "
            + "\n  - ".join(missing)
        )


def prepare_dashboard_crops(crop_dir: Path) -> dict[str, Path]:
    """Create crisp widescreen viewport crops of real full-page browser screenshots for slide legibility."""
    specs = {
        "exec": (SHOT_DIR / "01_executive_overview.png", (0, 0, 1440, 1020)),
        "anal": (SHOT_DIR / "02_demand_analytics.png", (0, 0, 1440, 1020)),
        "pred": (SHOT_DIR / "05_demand_prediction.png", (245, 390, 1430, 1175)),
        "perf": (SHOT_DIR / "06_model_performance.png", (245, 40, 1430, 880)),
    }
    out: dict[str, Path] = {}
    for key, (src, box) in specs.items():
        with Image.open(src) as img:
            w, h = img.size
            crop_box = (box[0], box[1], min(box[2], w), min(box[3], h))
            dst = crop_dir / f"crop_{key}.png"
            img.crop(crop_box).save(dst, format="PNG")
            out[key] = dst
    return out


def set_slide_bg(slide: Any, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor,
    line_color: RGBColor | None = None,
    line_pt: float = 0.75,
    rounded: bool = False,
) -> Any:
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if line_color is not None:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    if rounded:
        try:
            shp.adjustments[0] = 0.06
        except Exception:
            pass
    return shp


def add_textbox(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    font_size: float = 12,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = C_INK,
    align: Any = PP_ALIGN.LEFT,
    valign: Any = MSO_ANCHOR.TOP,
    margin_lr: float = 0.06,
    margin_tb: float = 0.04,
) -> Any:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin_lr)
    tf.margin_right = Inches(margin_lr)
    tf.margin_top = Inches(margin_tb)
    tf.margin_bottom = Inches(margin_tb)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = text
        r.font.name = FONT
        r.font.size = Pt(font_size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tb


def add_bullets(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    font_size: float = 11.0,
    space_after: float = 5.5,
    lead_color: RGBColor = C_PRIMARY,
    body_color: RGBColor = C_INK,
) -> Any:
    """Add crisp bold-lead bullet paragraphs cleanly inside a bounding box."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15
        r_dot = p.add_run()
        r_dot.text = "▸ "
        r_dot.font.name = FONT
        r_dot.font.size = Pt(font_size)
        r_dot.font.bold = True
        r_dot.font.color.rgb = lead_color

        if lead:
            r_lead = p.add_run()
            r_lead.text = lead + " "
            r_lead.font.name = FONT
            r_lead.font.size = Pt(font_size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = C_INK

        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = FONT
        r_body.font.size = Pt(font_size)
        r_body.font.color.rgb = body_color
    return tb


def add_picture_fit(
    slide: Any,
    img_path: Path,
    box_left: float,
    box_top: float,
    box_w: float,
    box_h: float,
    pad: float = 0.06,
    frame: bool = True,
    caption: str | None = None,
) -> Any:
    """Embed image preserving exact native aspect ratio centered within box."""
    if frame:
        add_rect(slide, box_left, box_top, box_w, box_h, C_WHITE, line_color=C_BORDER, line_pt=0.8, rounded=True)

    cap_h = 0.24 if caption else 0.0
    avail_w = max(box_w - 2 * pad, 0.2)
    avail_h = max(box_h - 2 * pad - cap_h, 0.2)

    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    if avail_w / avail_h > ratio:
        draw_h = avail_h
        draw_w = draw_h * ratio
    else:
        draw_w = avail_w
        draw_h = draw_w / ratio

    x = box_left + (box_w - draw_w) / 2.0
    y = box_top + pad + (avail_h - draw_h) / 2.0
    pic = slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(draw_w), height=Inches(draw_h))

    if caption:
        add_textbox(
            slide,
            box_left + 0.08,
            box_top + box_h - cap_h - 0.02,
            box_w - 0.16,
            cap_h,
            text=caption,
            font_size=8.8,
            italic=True,
            color=C_MUTED,
            align=PP_ALIGN.CENTER,
            valign=MSO_ANCHOR.MIDDLE,
            margin_lr=0.02,
            margin_tb=0.0,
        )
    return pic


def add_header_and_footer(
    slide: Any,
    slide_num: int,
    kicker: str,
    title: str,
    subtitle: str,
    footer_extra: str = "UCI Bike Sharing Dataset (2011–2012) · DOI: 10.24432/C5W894",
) -> None:
    set_slide_bg(slide, C_BG)
    # Top slim deep-teal accent bar
    add_rect(slide, 0.0, 0.0, 13.333, 0.08, C_PRIMARY)
    # Header white strip
    add_rect(slide, 0.0, 0.08, 13.333, 1.02, C_WHITE, line_color=C_BORDER, line_pt=0.5)
    # Vertical teal accent stripe beside title
    add_rect(slide, 0.45, 0.20, 0.07, 0.76, C_PRIMARY)
    add_textbox(slide, 0.62, 0.14, 9.5, 0.22, kicker.upper(), font_size=8.5, bold=True, color=C_SECONDARY, margin_tb=0)
    add_textbox(slide, 0.62, 0.34, 11.5, 0.42, title, font_size=21.5, bold=True, color=C_INK, margin_tb=0)
    add_textbox(slide, 0.62, 0.76, 12.1, 0.28, subtitle, font_size=10.5, color=C_MUTED, margin_tb=0)

    # Bottom footer bar
    add_rect(slide, 0.0, 7.16, 13.333, 0.34, C_SURFACE, line_color=C_BORDER, line_pt=0.5)
    add_textbox(
        slide, 0.45, 7.20, 8.8, 0.26,
        f"CycleSense — Bike-Sharing Demand Analysis & Forecasting   |   {footer_extra}",
        font_size=8.5, color=C_MUTED, margin_tb=0, valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(
        slide, 11.6, 7.20, 1.3, 0.26,
        f"Slide {slide_num} / 8",
        font_size=8.5, bold=True, color=C_PRIMARY, align=PP_ALIGN.RIGHT, margin_tb=0, valign=MSO_ANCHOR.MIDDLE,
    )


def add_kpi_card(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    label: str,
    value: str,
    sub: str,
    accent: RGBColor = C_PRIMARY,
    sub_color: RGBColor = C_MUTED,
) -> None:
    add_rect(slide, left, top, width, height, C_WHITE, line_color=C_BORDER, line_pt=0.8, rounded=True)
    add_rect(slide, left, top, width, 0.06, accent)
    add_textbox(slide, left + 0.12, top + 0.10, width - 0.24, 0.24, label, font_size=9.2, bold=True, color=C_MUTED, margin_lr=0, margin_tb=0)
    add_textbox(slide, left + 0.12, top + 0.34, width - 0.24, 0.40, value, font_size=20.0, bold=True, color=C_INK, margin_lr=0, margin_tb=0)
    add_textbox(slide, left + 0.12, top + 0.74, width - 0.24, 0.24, sub, font_size=8.8, bold=(sub_color == C_GREEN), color=sub_color, margin_lr=0, margin_tb=0)


def style_table(table: Any, col_widths: list[float], font_size: float = 9.0, header_bg: RGBColor = C_PRIMARY) -> None:
    for idx, w in enumerate(col_widths):
        table.columns[idx].width = Inches(w)
    for r_idx, row in enumerate(table.rows):
        for c_idx, cell in enumerate(row.cells):
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = header_bg
            elif r_idx % 2 == 1:
                cell.fill.fore_color.rgb = C_WHITE
            else:
                cell.fill.fore_color.rgb = C_SURFACE
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
                for run in p.runs:
                    run.font.name = FONT
                    run.font.size = Pt(font_size)
                    if r_idx == 0:
                        run.font.bold = True
                        run.font.color.rgb = C_WHITE
                    else:
                        run.font.color.rgb = C_INK


# ---------------------------------------------------------------------------
# SLIDE 1 — Title & Project Introduction
# ---------------------------------------------------------------------------
def build_slide_1(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_DARK_TEAL)

    # Geometric mobility backdrop accents (right side)
    add_rect(slide, 8.15, 0.0, 5.183, 7.5, C_PRIMARY)
    add_rect(slide, 8.15, 0.0, 0.08, 7.5, C_AMBER)

    # Stylized Bicycle / Mobility Vector Motif on right panel (crisp rings & frame lines)
    def add_ring(cx: float, cy: float, r: float, color: RGBColor, line_pt: float = 3.0) -> None:
        o = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - r), Inches(cy - r), Inches(2 * r), Inches(2 * r))
        o.fill.background()
        o.line.color.rgb = color
        o.line.width = Pt(line_pt)

    # Subtle orbital route rings
    add_ring(10.75, 2.75, 2.05, RGBColor(0x1C, 0x62, 0x75), 1.2)
    add_ring(10.75, 2.75, 1.55, RGBColor(0x23, 0x74, 0x89), 1.0)

    # Stylized bicycle wheels
    w1x, w1y = 9.75, 3.25
    w2x, w2y = 11.75, 3.25
    add_ring(w1x, w1y, 0.62, C_WHITE, 3.5)
    add_ring(w1x, w1y, 0.14, C_AMBER, 2.5)
    add_ring(w2x, w2y, 0.62, C_WHITE, 3.5)
    add_ring(w2x, w2y, 0.14, C_AMBER, 2.5)

    # Clean geometric bicycle frame using rotated thin bars
    def add_bar(x1: float, y1: float, x2: float, y2: float, color: RGBColor, thickness: float = 0.055) -> None:
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        angle = math.degrees(math.atan2(dy, dx))
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(cx - length / 2.0),
            Inches(cy - thickness / 2.0),
            Inches(length),
            Inches(thickness),
        )
        bar.rotation = angle
        bar.fill.solid()
        bar.fill.fore_color.rgb = color
        bar.line.fill.background()

    bb_x, bb_y = 10.65, 3.25   # bottom bracket
    st_x, st_y = 10.35, 2.28   # seat post top
    ht_x, ht_y = 11.38, 2.28   # head tube top
    add_bar(w1x, w1y, bb_x, bb_y, C_LIGHT_TXT, 0.05)    # chainstay
    add_bar(w1x, w1y, st_x, st_y, C_LIGHT_TXT, 0.05)    # seatstay
    add_bar(bb_x, bb_y, st_x, st_y, C_WHITE, 0.06)      # seat tube
    add_bar(st_x, st_y, ht_x, ht_y, C_WHITE, 0.06)      # top tube
    add_bar(bb_x, bb_y, ht_x, ht_y, C_WHITE, 0.06)      # down tube
    add_bar(ht_x, ht_y, w2x, w2y, C_AMBER, 0.06)        # front fork
    add_bar(st_x - 0.16, st_y - 0.06, st_x + 0.18, st_y - 0.06, C_AMBER, 0.065)  # saddle
    add_bar(ht_x - 0.05, ht_y - 0.12, ht_x + 0.24, ht_y - 0.12, C_AMBER, 0.06)   # handlebar

    # Demand wave badge below bike graphic
    add_textbox(
        slide, 8.55, 4.18, 4.4, 0.35,
        "SYSTEM-WIDE DEMAND ANALYTICS & FORECASTING",
        font_size=9.5, bold=True, color=C_LIGHT_TXT, align=PP_ALIGN.CENTER,
    )

    # 3 crisp metric cards on right panel
    stat_cards = [
        ("3.29M", "Total Rentals\n(2011–2012)"),
        ("17,379", "Observed Hours\n(731 Days)"),
        ("0.8940", "Holdout R²\n(GBR-OHE)"),
    ]
    for i, (num, lbl) in enumerate(stat_cards):
        cx = 8.52 + i * 1.52
        add_rect(slide, cx, 4.68, 1.40, 1.38, C_DARK_TEAL, line_color=RGBColor(0x2E, 0x7A, 0x8C), line_pt=1.0, rounded=True)
        add_textbox(slide, cx + 0.05, 4.82, 1.30, 0.42, num, font_size=19.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, margin_lr=0)
        add_textbox(slide, cx + 0.05, 5.30, 1.30, 0.62, lbl, font_size=9.0, color=C_LIGHT_TXT, align=PP_ALIGN.CENTER, margin_lr=0)

    # Left Hero Content
    add_rect(slide, 0.70, 0.85, 3.65, 0.34, C_PRIMARY, line_color=C_SECONDARY, line_pt=1.0, rounded=True)
    add_textbox(slide, 0.76, 0.88, 3.55, 0.28, "END-TO-END DATA SCIENCE & ML SOLUTION", font_size=9.0, bold=True, color=C_LIGHT_TXT, valign=MSO_ANCHOR.MIDDLE)

    add_textbox(slide, 0.66, 1.42, 7.1, 0.95, "CycleSense", font_size=46.0, bold=True, color=C_WHITE, margin_tb=0)
    add_textbox(slide, 0.70, 2.38, 7.0, 0.55, "Bike-Sharing Demand Analysis & Forecasting", font_size=22.0, bold=False, color=C_LIGHT_TXT, margin_tb=0)
    add_rect(slide, 0.70, 3.05, 1.85, 0.06, C_AMBER)

    add_textbox(
        slide, 0.66, 3.30, 7.0, 1.15,
        "An end-to-end urban mobility analytics and machine learning system that audits historical "
        "Washington, D.C. Capital Bikeshare records, validates behavioral and seasonal hypotheses, "
        "forecasts system-wide hourly rentals, and delivers interactive decision support.",
        font_size=13.0, color=C_WHITE,
    )

    # Technology pills
    add_textbox(slide, 0.70, 4.62, 6.8, 0.26, "CORE TECHNOLOGY STACK", font_size=8.8, bold=True, color=C_LIGHT_TXT, margin_tb=0)
    techs = ["Python", "Pandas", "Scikit-learn", "Plotly", "Streamlit"]
    tx = 0.70
    for t in techs:
        tw = 1.15 if len(t) <= 6 else 1.38
        add_rect(slide, tx, 4.96, tw, 0.38, C_PRIMARY, line_color=RGBColor(0x4A, 0x8F, 0xA3), line_pt=0.8, rounded=True)
        add_textbox(slide, tx, 4.98, tw, 0.34, t, font_size=10.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin_lr=0, margin_tb=0)
        tx += tw + 0.14

    # Attribution & License footer on Slide 1
    add_rect(slide, 0.70, 6.20, 7.05, 0.72, RGBColor(0x07, 0x26, 0x30), line_color=RGBColor(0x1E, 0x57, 0x66), line_pt=0.8, rounded=True)
    add_textbox(
        slide, 0.84, 6.24, 6.8, 0.64,
        "Data Source: Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository.\n"
        "DOI: https://doi.org/10.24432/C5W894   |   Dataset License: CC BY 4.0 (separate from project source code license).",
        font_size=9.2, color=C_LIGHT_TXT, valign=MSO_ANCHOR.MIDDLE, margin_lr=0, margin_tb=0,
    )


# ---------------------------------------------------------------------------
# SLIDE 2 — Business Problem & Objectives
# ---------------------------------------------------------------------------
def build_slide_2(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, 2,
        "Problem Framing & Scope",
        "Business Problem and Project Objectives",
        "Anticipating wide temporal and meteorological swings in system-wide bike-sharing demand.",
    )

    # Left column: Why Predicting Demand Matters (4 clean cards)
    add_textbox(slide, 0.50, 1.24, 6.1, 0.30, "Operational Challenge: Why Hourly Demand Forecasting Matters", font_size=13.0, bold=True, color=C_PRIMARY)

    challenges = [
        (
            "Extreme Intraday Volatility",
            "Hourly demand swings from 1 rental/hr overnight (04:00 avg: 6.4/hr) to 977 rentals/hr during peak evening commutes (17:00 avg: 461.5/hr).",
            C_PRIMARY,
        ),
        (
            "Shifting Weekday vs. Weekend Regimes",
            "Working days spike sharply at 08:00 and 17:00–18:00, whereas weekends and holidays shift to a broad 11:00–17:00 midday leisure plateau.",
            C_SECONDARY,
        ),
        (
            "Strong Seasonal & Weather Sensitivity",
            "Summer averages 2.17× Winter daily volume, while Light Rain/Snow coincides with a 45.5% hourly drop — yet commuters still ride through wet weather.",
            C_AMBER,
        ),
        (
            "Anticipating High & Low Demand Windows",
            "Operators must prepare system-wide fleet readiness ahead of rush-hour and summer peaks while scheduling servicing during overnight and winter troughs.",
            C_MINT,
        ),
    ]
    for i, (heading, desc, col) in enumerate(challenges):
        y = 1.62 + i * 1.28
        add_rect(slide, 0.50, y, 6.20, 1.12, C_WHITE, line_color=C_BORDER, line_pt=0.8, rounded=True)
        add_rect(slide, 0.50, y, 0.09, 1.12, col)
        add_textbox(slide, 0.72, y + 0.10, 5.82, 0.28, heading, font_size=11.8, bold=True, color=C_INK, margin_lr=0, margin_tb=0)
        add_textbox(slide, 0.72, y + 0.40, 5.82, 0.64, desc, font_size=10.2, color=C_MUTED, margin_lr=0, margin_tb=0)

    # Right column: Objectives Card + Explicit Scope Boundary Callout
    add_textbox(slide, 6.95, 1.24, 5.9, 0.30, "Core Project Objectives", font_size=13.0, bold=True, color=C_PRIMARY)
    add_rect(slide, 6.95, 1.62, 5.90, 3.22, C_WHITE, line_color=C_BORDER, line_pt=0.8, rounded=True)
    add_bullets(
        slide, 7.12, 1.74, 5.56, 2.98,
        [
            ("1. Non-Destructive Data Engineering:", "Audit raw UCI hourly and daily files, preserve anomalies transparently, and validate with 9 automated checks."),
            ("2. Exploratory Pattern Discovery:", "Quantify adoption growth, temporal cycles, customer-segment behavior, and meteorological relationships."),
            ("3. Formal Statistical Testing:", "Verify day-type, segment, and seasonal differences with non-parametric rank tests and effect sizes."),
            ("4. Leak-Free Hourly Forecasting:", "Benchmark regression models chronologically on total hourly demand (cnt) without target leakage."),
            ("5. Interactive Decision Support:", "Deliver an eight-page Streamlit dashboard for exploration, scenario forecasting, and diagnostics."),
        ],
        font_size=10.4, space_after=7.0,
    )

    # Explicit System-Wide vs Station-Level Scope Guardrail
    add_rect(slide, 6.95, 5.02, 5.90, 1.88, C_SOFT_TEAL, line_color=C_PRIMARY, line_pt=1.2, rounded=True)
    add_rect(slide, 6.95, 5.02, 5.90, 0.08, C_PRIMARY)
    add_textbox(slide, 7.14, 5.16, 5.52, 0.28, "EXPLICIT ANALYTICAL SCOPE BOUNDARY", font_size=10.5, bold=True, color=C_PRIMARY, margin_lr=0, margin_tb=0)
    add_bullets(
        slide, 7.12, 5.46, 5.56, 1.38,
        [
            ("System-Wide Aggregates Only:", "UCI data records city-wide Washington, D.C. hourly totals — zero station IDs, dock counts, or GPS routes."),
            ("No Station-Level Claims:", "CycleSense does not forecast individual station demand, dock stockouts, or real-time rebalancing routes."),
            ("Historical Calibration:", "Trained on 2011–2012 logs; supports historical analysis and scenario planning, not live deployment."),
        ],
        font_size=9.8, space_after=4.5, lead_color=C_SECONDARY,
    )


# ---------------------------------------------------------------------------
# SLIDE 3 — Dataset & Data Engineering
# ---------------------------------------------------------------------------
def build_slide_3(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, 3,
        "Data Foundation & Quality Governance",
        "Dataset and Non-Destructive Data Engineering",
        "Preserving raw UCI Bike Sharing integrity while enriching, flagging anomalies, and validating all records.",
        footer_extra="UCI Bike Sharing Dataset · doi:10.24432/C5W894 · CC BY 4.0 data license (separate from project code)",
    )

    # Top 4 KPI cards
    kpis = [
        ("Hourly Observations", "17,379", "17 raw → 30 cleaned cols", C_PRIMARY),
        ("Daily Observations", "731", "365 (2011) + 366 (leap 2012)", C_SECONDARY),
        ("Total Verified Trips", "3,292,679", "cnt = casual + registered (0 errs)", C_MINT),
        ("Automated QA Suite", "9 / 9 PASS", "src/validate_data.py (0 NaNs/dups)", C_AMBER),
    ]
    for i, (lbl, val, sub, col) in enumerate(kpis):
        add_kpi_card(slide, 0.48 + i * 3.12, 1.24, 2.98, 1.04, lbl, val, sub, accent=col)

    # Center: 5-Stage Data Pipeline Visual
    add_textbox(slide, 0.48, 2.40, 12.3, 0.28, "Reproducible Five-Stage Data Engineering Pipeline (src/preprocessing.py → src/validate_data.py)", font_size=11.8, bold=True, color=C_PRIMARY)

    stages = [
        ("1. Raw Audit", "data/raw/hour.csv\ndata/raw/day.csv\nStrictly read-only"),
        ("2. Chronological\nTimestamp", "dteday + hr →\nmonotonic timestamp\n(0 duplicates)"),
        ("3. Decoding &\nUCI Scaling", "Season 1–4 fixed;\nTemp = t*47−8 °C\nFeels = a*66−16 °C"),
        ("4. Non-Destructive\nQuality Flags", "Zero-hum, zero-wind,\nrare weathersit=4,\n75 gap boundaries"),
        ("5. ML Feature\nEngineering", "BikeFeatureEngineer:\nsin/cos cycles + flags\n(no casual/registered)"),
    ]
    sx = 0.48
    for idx, (st_title, st_body) in enumerate(stages):
        w_box = 2.24
        add_rect(slide, sx, 2.74, w_box, 1.48, C_WHITE, line_color=C_PRIMARY, line_pt=1.0, rounded=True)
        add_rect(slide, sx, 2.74, w_box, 0.44, C_PRIMARY if idx < 4 else C_SECONDARY)
        add_textbox(slide, sx + 0.06, 2.76, w_box - 0.12, 0.40, st_title, font_size=9.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin_lr=0, margin_tb=0)
        add_textbox(slide, sx + 0.08, 3.24, w_box - 0.16, 0.92, st_body, font_size=9.3, color=C_INK, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin_lr=0, margin_tb=0)
        if idx < len(stages) - 1:
            arr = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(sx + w_box + 0.05), Inches(3.34), Inches(0.22), Inches(0.26))
            arr.fill.solid()
            arr.fill.fore_color.rgb = C_AMBER
            arr.line.fill.background()
        sx += w_box + 0.32

    # Bottom Left: Preserved Weather Anomalies & Domain Fixes
    add_rect(slide, 0.48, 4.44, 6.08, 2.52, C_WHITE, line_color=C_BORDER, line_pt=0.8, rounded=True)
    add_rect(slide, 0.48, 4.44, 0.08, 2.52, C_SECONDARY)
    add_textbox(slide, 0.68, 4.54, 5.72, 0.28, "Audited Anomalies Preserved via Explicit Quality Flags", font_size=11.5, bold=True, color=C_PRIMARY, margin_lr=0, margin_tb=0)
    add_bullets(
        slide, 0.68, 4.86, 5.72, 2.02,
        [
            ("Zero-Humidity Dropout (2011-03-10):", "All 22 observed hours report 0% humidity during Light Rain/Snow (flag_zero_humidity); preserved without silent deletion."),
            ("Zero-Windspeed Clustering:", "2,180 hourly rows (12.54%) record 0.0 windspeed (flag_zero_windspeed); retained transparently."),
            ("Severe Weather Sparsity (weathersit = 4):", "Only 3 hourly records (0.017%) and 0 daily records exist (flag_rare_weather); handled with unknown-safe encoding."),
            ("UCI Archive Typo Corrected:", "Verified season 1–4 empirically as Winter, Spring, Summer, Fall and standardized UCI catalog temperature bounds."),
        ],
        font_size=9.7, space_after=5.0,
    )

    # Bottom Right: Why 165 Missing Hours Were NOT Filled With Zeros
    add_rect(slide, 6.78, 4.44, 6.07, 2.52, C_SOFT_AMBER, line_color=C_AMBER, line_pt=1.0, rounded=True)
    add_rect(slide, 6.78, 4.44, 0.08, 2.52, C_AMBER)
    add_textbox(slide, 6.98, 4.54, 5.72, 0.28, "Why 165 Missing Hours Were NOT Artificially Filled With Zeros", font_size=11.5, bold=True, color=C_AMBER, margin_lr=0, margin_tb=0)
    add_bullets(
        slide, 6.98, 4.86, 5.72, 2.02,
        [
            ("Observed Coverage:", "165 of 17,544 expected slots (0.94%) are absent across 76 dates (75 gap boundaries flagged via flag_preceded_by_gap)."),
            ("Two Different Causes:", "59.4% occur overnight (02:00–05:00), while multi-hour outages reflect extreme storms — including 36 consecutive hours during Hurricane Sandy (2012-10-29–30)."),
            ("No Synthetic Fabrication:", "Inserting cnt = 0 would conflate routine overnight lulls with storm shutdowns and force fabricating missing weather readings."),
            ("Downstream Protection:", "Preserving true timestamps prevents row-shift lag errors and keeps averages strictly grounded in observed intervals."),
        ],
        font_size=9.7, space_after=5.0, lead_color=C_AMBER,
    )


# ---------------------------------------------------------------------------
# SLIDE 4 — Exploratory Data Analysis
# ---------------------------------------------------------------------------
def build_slide_4(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, 4,
        "Exploratory Data Analysis",
        "Discovering Temporal, Segment, and Weather Demand Patterns",
        "Key empirical insights across 3,292,679 historical rentals (2011–2012; correlations reflect observed association, not causation).",
    )

    # Top compact highlight bar (4 pills)
    pills = [
        ("+64.88% YoY Growth", "1.24M (2011) → 2.05M (2012)", C_PRIMARY),
        ("81.17% Registered", "vs. 18.83% Casual rider share", C_SECONDARY),
        ("2.17× Summer / Winter", "5,644 vs. 2,604 avg rentals/day", C_MINT),
        ("-45.5% in Light Rain", "111.6 vs. 204.9/hr (Clear)", C_CORAL),
    ]
    for i, (head, sub, col) in enumerate(pills):
        px = 0.48 + i * 3.12
        add_rect(slide, px, 1.20, 2.98, 0.72, C_WHITE, line_color=C_BORDER, line_pt=0.75, rounded=True)
        add_rect(slide, px, 1.20, 0.08, 0.72, col)
        add_textbox(slide, px + 0.16, 1.24, 2.74, 0.30, head, font_size=12.5, bold=True, color=col, margin_lr=0, margin_tb=0)
        add_textbox(slide, px + 0.16, 1.56, 2.74, 0.28, sub, font_size=9.0, color=C_MUTED, margin_lr=0, margin_tb=0)

    # Main Top Chart: hourly_demand.png (wide 3066x1066 aspect = 2.88)
    add_picture_fit(
        slide,
        VIZ_DIR / "hourly_demand.png",
        0.48, 2.04, 12.37, 2.48,
        pad=0.05,
        caption="Working days peak sharply at 08:00 (477.0/hr) and 17:00–18:00 (525.3 & 492.2/hr); non-working days peak at 13:00 (372.7/hr) across an 11:00–17:00 plateau.",
    )

    # Bottom Left Chart: temperature_demand.png (3066x1067 aspect = 2.87)
    add_picture_fit(
        slide,
        VIZ_DIR / "temperature_demand.png",
        0.48, 4.64, 7.65, 2.38,
        pad=0.05,
        caption="Ambient temperature correlates positively with rentals (hourly r = +0.405; daily r = +0.628; 57.2/hr < 0 °C → 326.3/hr > 30 °C).",
    )

    # Bottom Right Synthesis Card: Segments, Seasons & Weather Caveats
    add_rect(slide, 8.28, 4.64, 4.57, 2.38, C_WHITE, line_color=C_BORDER, line_pt=0.8, rounded=True)
    add_rect(slide, 8.28, 4.64, 4.57, 0.06, C_PRIMARY)
    add_textbox(slide, 8.42, 4.74, 4.30, 0.26, "Key Segment, Seasonal & Weather Findings", font_size=11.0, bold=True, color=C_PRIMARY, margin_lr=0, margin_tb=0)
    add_bullets(
        slide, 8.40, 5.02, 4.32, 1.94,
        [
            ("Registered Commuters:", "1.34× higher on working days (3,978 vs. 2,959/day) and generate 85.6% of wet-weather rides."),
            ("Casual Leisure Riders:", "2.26× higher on weekends/holidays and surge 3.52× from Winter to Summer."),
            ("Peak Months & Extremes:", "June (5,772/day) & Sep (5,767/day) lead; busiest day 2012-09-15 (8,714), lowest 2012-10-29 (22, Hurricane Sandy)."),
            ("Humidity & Cat. 4:", "Humidity r = -0.323 hourly; Category 4 has only n = 3 hours (unreliable standalone)."),
        ],
        font_size=9.1, space_after=3.5,
    )


# ---------------------------------------------------------------------------
# SLIDE 5 — Statistical Analysis
# ---------------------------------------------------------------------------
def build_slide_5(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, 5,
        "Hypothesis Testing & Practical Significance",
        "Statistical Analysis: Day-Type & Seasonal Differences",
        "Non-parametric rank tests (α = 0.05) with Cliff's δ and η²_H effect sizes — separating statistical from practical significance.",
    )

    # Left Column: Methodology Box + Compact Results Table + Plain-Language Interpretation
    add_rect(slide, 0.48, 1.24, 6.22, 0.86, C_SOFT_TEAL, line_color=C_PRIMARY, line_pt=0.8, rounded=True)
    add_textbox(
        slide, 0.62, 1.30, 5.96, 0.74,
        "Why Non-Parametric Tests? Shapiro–Wilk rejected normality across all daily targets (p ≤ 4.6×10⁻⁷; casual skew = +1.27). "
        "Mann–Whitney U and Kruskal–Wallis H are distribution-free and robust to storm outliers. "
        "Strong serial autocorrelation (lag-1 r = 0.849) makes effect sizes essential; statistical significance does NOT imply causation.",
        font_size=9.1, color=C_INK, margin_lr=0, margin_tb=0,
    )

    # Results Table
    rows, cols = 6, 5
    tbl_shp = slide.shapes.add_table(rows, cols, Inches(0.48), Inches(2.22), Inches(6.22), Inches(2.22))
    tbl = tbl_shp.table
    headers = ["Daily Test (N = 731)", "Statistic", "p-value", "Effect Size", "Decision"]
    data = [
        ["Total cnt (Work vs. Non)", "U = 61,893", "0.1186", "δ = +0.072 (Negl.)", "Fail to Reject H₀"],
        ["Registered (Work vs. Non)", "U = 79,685", "1.41×10⁻¹⁶", "δ = +0.380 (Med.)", "Reject H₀"],
        ["Casual (Work vs. Non)", "U = 28,004", "3.79×10⁻²⁹", "δ = -0.515 (Large)", "Reject H₀"],
        ["4 Seasons (Omnibus cnt)", "H = 250.93", "4.11×10⁻⁵⁴", "η²_H = 0.341 (Large)", "Reject H₀"],
        ["Spring vs. Fall (Holm)", "U = 18,060", "0.0908", "δ = +0.103 (Negl.)", "Not Significant"],
    ]
    for c_i, h in enumerate(headers):
        tbl.cell(0, c_i).text = h
    for r_i, row_vals in enumerate(data, start=1):
        for c_i, v in enumerate(row_vals):
            tbl.cell(r_i, c_i).text = v
    style_table(tbl, [1.85, 0.96, 0.95, 1.38, 1.08], font_size=8.6)

    # Practical Interpretation Card
    add_rect(slide, 0.48, 4.58, 6.22, 2.42, C_WHITE, line_color=C_BORDER, line_pt=0.8, rounded=True)
    add_rect(slide, 0.48, 4.58, 0.08, 2.42, C_AMBER)
    add_textbox(slide, 0.68, 4.66, 5.88, 0.28, "Practical Interpretation in Simple Language", font_size=11.5, bold=True, color=C_PRIMARY, margin_lr=0, margin_tb=0)
    add_bullets(
        slide, 0.68, 4.96, 5.88, 1.96,
        [
            ("Aggregate Parity Hides Opposite Shifts:", "Total daily demand looks similar on weekdays and weekends only because registered commuters add +1,019/day on workdays while casual riders add +765/day on weekends/holidays."),
            ("Three-Tier Seasonal Structure:", "5 of 6 seasonal pairs differ after Holm correction: Summer peaks, Spring & Fall form one statistically comparable shoulder tier, and Winter drops dramatically (|δ| = 0.67–0.85)."),
            ("p-Values Alone Can Mislead:", "Supplementary hourly cnt (N = 17,379) gives p = 0.0056 despite a tiny negligible effect (δ = +0.026)."),
        ],
        font_size=9.5, space_after=4.5, lead_color=C_AMBER,
    )

    # Right Column: 2 actual statistical charts stacked cleanly (preserving exact aspect ratio)
    add_picture_fit(
        slide,
        VIZ_DIR / "stat_customer_segments_workingday.png",
        6.88, 1.24, 5.97, 2.82,
        pad=0.05,
        caption="Registered riders surge Mon–Fri (δ = +0.380); Casual riders surge Sat–Sun/holidays (δ = -0.515).",
    )
    add_picture_fit(
        slide,
        VIZ_DIR / "stat_seasonal_posthoc.png",
        6.88, 4.18, 5.97, 2.82,
        pad=0.05,
        caption="Seasonal distributions & Holm-adjusted Cliff's δ matrix (5 of 6 pairs significant; Spring ≈ Fall).",
    )


# ---------------------------------------------------------------------------
# SLIDE 6 — Machine Learning & Model Evaluation
# ---------------------------------------------------------------------------
def build_slide_6(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, 6,
        "Supervised Regression & Chronological Validation",
        "Machine Learning and Model Evaluation",
        "Selected production model: Gradient Boosting Regressor with One-Hot Encoding (models/bike_model.joblib).",
    )

    # Top 4 KPI Cards (Production Holdout vs Baseline + 5-Fold CV)
    add_kpi_card(slide, 0.48, 1.22, 2.98, 1.04, "Holdout Test MAE", "47.58", "↓ -49.8% vs. 94.78 baseline", accent=C_PRIMARY, sub_color=C_GREEN)
    add_kpi_card(slide, 3.60, 1.22, 2.98, 1.04, "Holdout Test RMSE", "70.87", "↓ -48.8% vs. 138.53 baseline", accent=C_PRIMARY, sub_color=C_GREEN)
    add_kpi_card(slide, 6.72, 1.22, 2.98, 1.04, "Holdout Test R²", "0.8940", "vs. 0.5950 baseline (+0.299)", accent=C_MINT, sub_color=C_GREEN)
    add_kpi_card(slide, 9.84, 1.22, 3.01, 1.04, "5-Fold TimeSeriesSplit CV", "74.11 ± 11.73", "CV RMSE | CV R²: 0.768 ± 0.119", accent=C_SECONDARY, sub_color=C_MUTED)

    # Left Column: Methodology & Leakage Prevention + 4-Model Comparison Table
    add_rect(slide, 0.48, 2.38, 5.90, 2.08, C_WHITE, line_color=C_BORDER, line_pt=0.8, rounded=True)
    add_rect(slide, 0.48, 2.38, 0.08, 2.08, C_PRIMARY)
    add_textbox(slide, 0.66, 2.46, 5.56, 0.26, "Methodology, Chronological Split & Leakage Prevention", font_size=11.2, bold=True, color=C_PRIMARY, margin_lr=0, margin_tb=0)
    add_bullets(
        slide, 0.66, 2.74, 5.56, 1.66,
        [
            ("Target & Inputs:", "Forecasts hourly cnt from 12 calendar & weather predictors; casual, registered, instant, and raw timestamps strictly excluded."),
            ("Chronological Holdout (2012-09-01):", "Train: 14,491 hrs (Jan 2011–Aug 2012); Holdout: 2,888 future hrs (Sep–Dec 2012) — zero random shuffling."),
            ("Leak-Free Pipeline:", "Stateless BikeFeatureEngineer (cyclical sin/cos + commute/weekend flags) + One-Hot Encoding fitted strictly on training folds."),
            ("Why GBR (OHE) Won:", "Lowest holdout & CV error, tighter generalization than Random Forest (Train R² 0.967 → Test 0.894 vs. 0.987 → 0.879)."),
        ],
        font_size=9.3, space_after=3.5,
    )

    # Compact 4-Model Table (Holdout + Separate 5-Fold TS-CV)
    tbl_shp = slide.shapes.add_table(5, 6, Inches(0.48), Inches(4.58), Inches(5.90), Inches(2.42))
    tbl = tbl_shp.table
    headers = ["Model", "Test MAE", "Test RMSE", "Test R²", "CV RMSE", "CV R²"]
    rows_data = [
        ["Baseline (hr × wd)", "94.78", "138.53", "0.5950", "120.22 ± 39.0", "0.470"],
        ["Linear Regression", "88.30", "119.10", "0.7006", "104.26 ± 15.8", "0.589"],
        ["Random Forest (OHE)", "50.48", "75.72", "0.8790", "80.64 ± 17.9", "0.730"],
        ["Gradient Boosting (OHE)", "47.58", "70.87", "0.8940", "74.11 ± 11.7", "0.768"],
    ]
    for c_i, h in enumerate(headers):
        tbl.cell(0, c_i).text = h
    for r_i, rv in enumerate(rows_data, start=1):
        for c_i, v in enumerate(rv):
            tbl.cell(r_i, c_i).text = v
    style_table(tbl, [1.82, 0.72, 0.80, 0.72, 1.14, 0.70], font_size=8.5)
    # Highlight winning row subtly
    for c_i in range(6):
        cell = tbl.cell(4, c_i)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_SOFT_TEAL
        for p in cell.text_frame.paragraphs:
            for r in p.runs:
                r.font.bold = True
                r.font.color.rgb = C_PRIMARY

    # Right Column: Actual model_comparison.png + actual_vs_predicted.png
    add_picture_fit(
        slide,
        VIZ_DIR / "model_comparison.png",
        6.54, 2.38, 6.31, 2.24,
        pad=0.05,
        caption="Holdout RMSE and 5-fold expanding-window TimeSeriesSplit CV benchmarks across all four core models.",
    )
    add_picture_fit(
        slide,
        VIZ_DIR / "actual_vs_predicted.png",
        6.54, 4.74, 6.31, 2.26,
        pad=0.05,
        caption="Holdout Actual vs. Predicted scatter (R² = 0.8940) and 10-day forecast overlay (Sep 10–19, 2012).",
    )


# ---------------------------------------------------------------------------
# SLIDE 7 — CycleSense Interactive Dashboard
# ---------------------------------------------------------------------------
def build_slide_7(prs: Presentation, crops: dict[str, Path]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, 7,
        "Interactive Web Application (Streamlit + Plotly)",
        "CycleSense Interactive Dashboard",
        "Eight-page browser-verified SaaS analytics application powered by cleaned datasets and models/bike_model.joblib.",
    )

    # Left Panel: All 8 Pages + Key Practical Capabilities
    add_rect(slide, 0.48, 1.24, 4.35, 3.68, C_WHITE, line_color=C_BORDER, line_pt=0.8, rounded=True)
    add_rect(slide, 0.48, 1.24, 4.35, 0.38, C_PRIMARY)
    add_textbox(slide, 0.60, 1.27, 4.10, 0.32, "Eight Interactive Dashboard Pages (app.py)", font_size=10.8, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE, margin_lr=0, margin_tb=0)

    pages_desc = [
        ("1. Executive Overview:", "Live KPIs, trends & top 5 busiest/quietest days."),
        ("2. Demand Analytics:", "7 filters with Complete-Day vs. Filtered-Hour mode."),
        ("3. Customer Insights:", "Registered vs. casual temporal & seasonal splits."),
        ("4. Weather Impact:", "Temp/hum/wind scatters, anomaly & Cat. 4 caveats."),
        ("5. Demand Prediction:", "12 inputs, consistency warnings & What-If charts."),
        ("6. Model Performance:", "Holdout/CV benchmarks, residuals & error analysis."),
        ("7. Business Recommendations:", "5 Finding → Evidence → Action → Benefit cards."),
        ("8. About Project:", "Methodology, UCI citation, license & roadmap."),
    ]
    add_bullets(slide, 0.58, 1.70, 4.15, 3.16, pages_desc, font_size=9.1, space_after=4.5)

    # Bottom Left: Engineering & QA Highlights Card
    add_rect(slide, 0.48, 5.04, 4.35, 1.96, C_SOFT_TEAL, line_color=C_PRIMARY, line_pt=0.9, rounded=True)
    add_textbox(slide, 0.62, 5.12, 4.08, 0.26, "Practical Functionality & QA Verified", font_size=10.6, bold=True, color=C_PRIMARY, margin_lr=0, margin_tb=0)
    add_bullets(
        slide, 0.60, 5.40, 4.12, 1.54,
        [
            ("Aggregation Safeguard:", "Prevents partial filtered days from appearing as complete daily totals (7/7 unit + UI tests)."),
            ("Prediction & What-If:", "Live weather & ±3/±6 °C sensitivity bars + explicit 2011–2012 historical scope notice."),
            ("Live Browser QA:", "Audited in Chrome at 1440×900, 1280×800 & 820×1024 (0 overflow, ~4× faster caching)."),
        ],
        font_size=8.9, space_after=4.0, lead_color=C_SECONDARY,
    )

    # Right Showcase: 2x2 grid of 4 real live Chrome screenshots from visualizations/dashboard_screenshots/
    add_picture_fit(
        slide,
        crops["exec"],
        5.00, 1.24, 3.85, 2.82,
        pad=0.05,
        caption="Page 1: Executive Overview (01_executive_overview.png)",
    )
    add_picture_fit(
        slide,
        crops["anal"],
        9.00, 1.24, 3.85, 2.82,
        pad=0.05,
        caption="Page 2: Demand Analytics (02_demand_analytics.png)",
    )
    add_picture_fit(
        slide,
        crops["pred"],
        5.00, 4.18, 3.85, 2.82,
        pad=0.05,
        caption="Page 5: Demand Prediction (05_demand_prediction.png)",
    )
    add_picture_fit(
        slide,
        crops["perf"],
        9.00, 4.18, 3.85, 2.82,
        pad=0.05,
        caption="Page 6: Model Performance (06_model_performance.png)",
    )


# ---------------------------------------------------------------------------
# SLIDE 8 — Conclusions, Recommendations & Future Scope
# ---------------------------------------------------------------------------
def build_slide_8(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, 8,
        "Business Impact, Limitations & Roadmap",
        "Conclusions, Recommendations and Future Scope",
        "Translating verified 2011–2012 system-wide insights into planning actions while maintaining transparent scope guardrails.",
        footer_extra="UCI Bike Sharing Dataset · doi:10.24432/C5W894 · CC BY 4.0 data license (separate from project code)",
    )

    # Column 1: System-Wide Business Recommendations
    add_rect(slide, 0.48, 1.24, 4.00, 4.48, C_WHITE, line_color=C_BORDER, line_pt=0.8, rounded=True)
    add_rect(slide, 0.48, 1.24, 4.00, 0.38, C_PRIMARY)
    add_textbox(slide, 0.60, 1.27, 3.76, 0.32, "System-Wide Operational Planning", font_size=10.8, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE, margin_lr=0, margin_tb=0)
    add_bullets(
        slide, 0.58, 1.70, 3.80, 3.92,
        [
            ("Weekday Commute Readiness:", "Front-load active fleet before 07:00 & 16:00 Mon–Fri; run routine servicing in 01:00–05:00 trough (6.4/hr at 04:00)."),
            ("Weekend Leisure Shifts:", "Re-time weekend readiness to 10:00–17:00 midday plateau (4 of 5 busiest days were mild Saturdays)."),
            ("Seasonal Scaling:", "Ramp capacity May–Oct (>5,199/day), align Spring & Fall as a shared shoulder tier, and schedule overhauls Dec–Feb."),
            ("Segment Strategy:", "Protect weekday & light-rain reliability for registered members (81.2%); target weekend casual-to-member conversions."),
            ("Hourly Forecasting Value:", "Cut baseline RMSE by 48.8% to support weather- and calendar-aware next-day staffing preparation."),
        ],
        font_size=9.2, space_after=5.5,
    )

    # Column 2: Key Limitations + Experimental Lag Model Disclosure
    add_rect(slide, 4.66, 1.24, 4.00, 2.28, C_WHITE, line_color=C_BORDER, line_pt=0.8, rounded=True)
    add_rect(slide, 4.66, 1.24, 4.00, 0.36, C_SECONDARY)
    add_textbox(slide, 4.78, 1.26, 3.76, 0.32, "Key Project Limitations", font_size=10.6, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE, margin_lr=0, margin_tb=0)
    add_bullets(
        slide, 4.76, 1.66, 3.80, 1.80,
        [
            ("Historical Scope (2011–2012):", "Not calibrated for present-day demand or real-time feeds without retraining."),
            ("No Station-Level Data:", "City-wide aggregates only; cannot forecast dock stockouts or routing."),
            ("Residual Drift & Unmarked Events:", "+23.2/hr holdout growth bias; largest misses on holiday eves & Hurricane Sandy; Cat. 4 n = 3."),
        ],
        font_size=9.1, space_after=4.5, lead_color=C_SECONDARY,
    )

    # Careful Experimental Lag-Feature Model Callout (Amber Border)
    add_rect(slide, 4.66, 3.64, 4.00, 2.08, C_SOFT_AMBER, line_color=C_AMBER, line_pt=1.1, rounded=True)
    add_rect(slide, 4.66, 3.64, 0.08, 2.08, C_AMBER)
    add_textbox(slide, 4.82, 3.72, 3.74, 0.26, "Stage 5.1 Experimental Lag-Feature Finding", font_size=10.2, bold=True, color=C_AMBER, margin_lr=0, margin_tb=0)
    add_bullets(
        slide, 4.80, 3.98, 3.76, 1.68,
        [
            ("Rolling 1h-Ahead Result:", "Achieved holdout RMSE 45.07 & R² 0.9571 using strictly causal historical cnt lags (t−1h to t−168h)."),
            ("Experimental Only:", "Requires observed historical rentals; NOT the stateless production model powering the current dashboard."),
            ("Holdout Disclosure:", "Multiple experimental candidates were compared on Sep–Dec 2012, so it is not an untouched blind test set."),
        ],
        font_size=8.7, space_after=3.5, lead_color=C_AMBER,
    )

    # Column 3: Future Improvements
    add_rect(slide, 8.84, 1.24, 4.01, 4.48, C_WHITE, line_color=C_BORDER, line_pt=0.8, rounded=True)
    add_rect(slide, 8.84, 1.24, 4.01, 0.38, C_MINT)
    add_textbox(slide, 8.96, 1.27, 3.77, 0.32, "Future Enhancements (Not Yet Implemented)", font_size=10.5, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE, margin_lr=0, margin_tb=0)
    add_bullets(
        slide, 8.94, 1.70, 3.81, 3.92,
        [
            ("Station-Level & GBFS Feeds:", "Ingest dock-level trip logs and station coordinates to enable spatial demand and dock-availability forecasting."),
            ("Dedicated Rolling Forecast Mode:", "Package lag inference into src/rolling_prediction.py with 7-day history input and hour-conditional gap fallback."),
            ("Calendar & Storm Enrichment:", "Add non-federal holiday eves (Christmas Eve, Black Friday) and NWS severe-weather advisories."),
            ("Uncertainty Intervals:", "Add quantile gradient boosting or conformal prediction bands to quantify peak-hour uncertainty."),
            ("Automated Retraining & Drift:", "Schedule periodic retraining and drift monitoring on contemporary ridership streams."),
        ],
        font_size=9.2, space_after=5.5, lead_color=C_MINT,
    )

    # Bottom Strong Conclusion Banner
    add_rect(slide, 0.48, 5.88, 12.37, 1.12, C_DARK_TEAL, line_color=C_PRIMARY, line_pt=1.0, rounded=True)
    add_rect(slide, 0.48, 5.88, 0.10, 1.12, C_AMBER)
    add_textbox(slide, 0.72, 5.96, 1.85, 0.28, "CONCLUSION", font_size=9.5, bold=True, color=C_AMBER, margin_lr=0, margin_tb=0)
    add_textbox(
        slide, 0.72, 6.22, 11.95, 0.70,
        "CycleSense delivers a complete, reproducible data science workflow — uniting non-destructive data engineering (9/9 QA), "
        "non-parametric statistical proof of segment divergence and seasonality, leak-free chronological Gradient Boosting (MAE 47.58, RMSE 70.87, R² 0.8940), "
        "and a browser-verified eight-page Streamlit dashboard ready for portfolio review and future operational expansion.",
        font_size=10.5, color=C_WHITE, margin_lr=0, margin_tb=0,
    )


def main() -> None:
    verify_source_assets()
    with tempfile.TemporaryDirectory(prefix="cyclesense_slide_crops_") as tmp_dir:
        crops = prepare_dashboard_crops(Path(tmp_dir))
        prs = Presentation()
        prs.slide_width = SLIDE_W
        prs.slide_height = SLIDE_H

        build_slide_1(prs)
        build_slide_2(prs)
        build_slide_3(prs)
        build_slide_4(prs)
        build_slide_5(prs)
        build_slide_6(prs)
        build_slide_7(prs, crops)
        build_slide_8(prs)

        OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
        prs.save(str(OUT_PPTX))
        print(
            f"Created presentation: {OUT_PPTX.relative_to(ROOT)} "
            f"({OUT_PPTX.stat().st_size:,} bytes, {len(prs.slides)} slides)"
        )


if __name__ == "__main__":
    main()
