#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Assemble B3 figure contact sheets for quick review."""
import argparse, os
from PIL import Image, ImageDraw, ImageFont


def fit(im, box):
    im = im.convert("RGB")
    im.thumbnail(box, Image.LANCZOS)
    return im


def sheet(items, out, cols=2, cell=(1200, 850), title=None):
    font = ImageFont.truetype(r"C:/Windows/Fonts/msyh.ttc", 30) if os.path.exists(r"C:/Windows/Fonts/msyh.ttc") else ImageFont.load_default()
    rows = int((len(items) + cols - 1) / cols)
    W = cols * cell[0]
    H = rows * (cell[1] + 46) + (60 if title else 0)
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    y0 = 0
    if title:
        draw.text((20, 15), title, fill="black", font=font)
        y0 = 60
    for i, (label, path) in enumerate(items):
        r, c = divmod(i, cols)
        x = c * cell[0]; y = y0 + r * (cell[1] + 46)
        im = fit(Image.open(path), (cell[0] - 20, cell[1] - 20))
        canvas.paste(im, (x + (cell[0] - im.width)//2, y + 4))
        draw.text((x + 10, y + cell[1] - 20), label, fill="#333333", font=font)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    canvas.save(out, quality=95)
    print("[saved]", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thermocline-year", type=int, default=2023)
    ap.add_argument("--field-year", type=int, default=2023)
    ap.add_argument("--outdir", default=os.path.join("outputs", "B3", "fig"))
    args = ap.parse_args()
    ty = args.thermocline_year; fy = args.field_year
    tdir = os.path.join("data", "B3", str(ty), "fig")
    fdir = os.path.join("outputs", "B3", str(fy), "exp_15", "fig_fields")
    sheet([
        ("raw vs smooth", os.path.join(tdir, "thermocline_compare_raw_smooth.png")),
        ("monthly smooth", os.path.join(tdir, "thermocline_monthly_smooth_panels.png")),
        ("3D surface", os.path.join(tdir, "thermocline_surface_3d.png")),
        ("visual alternatives", os.path.join(tdir, "thermocline_visual_styles.png")),
    ], os.path.join(args.outdir, "thermocline_contact_sheet.png"), title=f"B3 thermocline figures ({ty})")
    sheet([
        ("filled contour + quiver", os.path.join(fdir, "field_A_filled_contour_quiver.png")),
        ("streamplot", os.path.join(fdir, "field_B_streamplot.png")),
        ("components + error", os.path.join(fdir, "field_C_components_and_error.png")),
        ("error alternatives", os.path.join(fdir, "field_D_error_alternatives.png")),
        ("3D speed", os.path.join(fdir, "field_E_speed_surface_3d.png")),
        ("visual alternatives", os.path.join(fdir, "field_F_visual_styles.png")),
    ], os.path.join(args.outdir, "field_contact_sheet.png"), cols=2, title=f"B3 velocity field alternatives ({fy})")


if __name__ == "__main__":
    main()
