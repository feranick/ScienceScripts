#!/usr/bin/env python3
"""Zero-dependency generator for the standalone XRD, Raman, and FTIR HTML plotters.

Assembles `src/web/template.html`, `src/web/common.css`, `src/web/common.js`,
optional `src/web/spectroscopy.js`, and the technique-specific JS (`xrd.js`,
`raman.js`, `ftir.js`) into three self-contained single-file HTML plotters:
  - src/XRD/xrd_plotter.html
  - src/Raman/raman_plotter.html
  - src/FTIR/ftir_plotter.html

Usage:
    python src/web/build_html.py           # regenerate all 3 HTML files
    python src/web/build_html.py --check   # exit non-zero if any HTML file is stale
"""

import argparse
from pathlib import Path
import sys

WEB_DIR = Path(__file__).resolve().parent
SRC_DIR = WEB_DIR.parent


def _indent(text: str, spaces: int = 8) -> str:
    pad = " " * spaces
    return "\n".join((pad + ln) if ln else "" for ln in text.rstrip("\n").splitlines())


def _adjust_panel_html(offset_val: str, offset_step: str) -> str:
    return (
        '\n        <div style="border: 1px solid #e9ecef; border-radius: 6px; padding: 10px; display: flex; flex-direction: column; gap: 6px;">\n'
        '            <label style="font-weight: bold; font-size: 0.88rem; color:#495057;">🎚️ Interactive Adjust (mouse wheel)</label>\n'
        '            <select id="adjust-target" style="width: 100%; padding: 6px; border: 1px solid #ced4da; border-radius: 6px; font-size: 0.82rem;"></select>\n'
        '            <div style="display: flex; gap: 4px;">\n'
        '                <button id="btn-adjust-offset" class="btn-crop" style="flex: 1;" onclick="setAdjustMode(\'offset\')">➕ Offset</button>\n'
        '                <button id="btn-adjust-scale" class="btn-crop" style="flex: 1;" onclick="setAdjustMode(\'scale\')">✖ Scale</button>\n'
        '            </div>\n'
        '            <div style="display: flex; align-items: center; gap: 4px; font-size: 0.8rem; color: #495057;">\n'
        '                <span>Δ+</span>\n'
        f'                <input type="number" id="offset-step" value="{offset_val}" step="{offset_step}" style="width: 62px; padding: 6px; border: 1px solid #ced4da; border-radius: 6px;">\n'
        '                <span style="margin-left: 6px;">×%</span>\n'
        '                <input type="number" id="scale-step" value="5" step="1" min="0.1" style="width: 52px; padding: 6px; border: 1px solid #ced4da; border-radius: 6px;">\n'
        '            </div>\n'
        '            <div style="display: flex; gap: 4px;">\n'
        '                <button class="btn-crop" style="flex: 1; font-size: 1.05rem;" onclick="adjustStep(-1)">➖ Down</button>\n'
        '                <button class="btn-crop" style="flex: 1; font-size: 1.05rem;" onclick="adjustStep(1)">Up ➕</button>\n'
        '            </div>\n'
        '            <div style="font-size: 0.78rem; color: #6c757d;">Pick a target and mode, then use ➖ / ➕ (or two-finger scroll over the plot).</div>\n'
        '        </div>\n'
    )


def _sdbs_panel_html(spec_phrase: str) -> str:
    return (
        '                <div style="border-top: 1px dashed #e9ecef; padding-top: 6px;">\n'
        '                    <div style="font-size: 0.78rem; color: #495057; font-weight: bold; margin-bottom: 4px;">🔗 SDBS (organic compounds)</div>\n'
        f'                    <p class="info-text" style="margin: 0 0 4px;">Opens SDBS in a new tab; download {spec_phrase} there and load the .jdx. SDBS does not permit automated downloads.</p>\n'
        '                    <button class="btn-crop" style="font-size: 0.78rem; padding: 6px;" onclick="sdbsLookup()">🔗 Look up in SDBS</button>\n'
        '                    <div id="sdbs-status" style="font-size: 0.75rem; color: #6c757d; margin-top: 4px;"></div>\n'
        '                </div>\n'
    )


TARGETS = [
    {
        "name": "xrd",
        "out": SRC_DIR / "XRD" / "xrd_plotter.html",
        "js_parts": ["xrd.js", "common.js"],
        "tokens": {
            "PAGE_TITLE": "Web XRD Pattern Visualizer & Peak Fitting Tool",
            "SIDEBAR_TITLE": "🔬 XRD Data Analyzer",
            "SIDEBAR_INTRO": "Load data tracks, isolate regions of interest, and trigger peak optimization routines.",
            "FILE_INPUT_ID": "xrd-files",
            "SUPPORTED_EXTS": ".csv, .xrdml",
            "BG_SUB_BTN": "✨ Subtract Background",
            "SHIFT_HANDLER": "applyTwoThetaShift()",
            "SHIFT_BTN": "📐 Shift 2θ",
            "SHIFT_STEP": "0.05",
            "AXIS_UNIT": "°",
            "NORM_DEFAULT": "0.3",
            "NORM_STEP": "0.1",
            "NORM_MIN": "0.01",
            "ADJUST_PANEL": "",
            "PEAK_WORD": "reflection",
            "STATUS_INIT": "Active profiles loaded: 0",
            "DB_QUERY_PLACEHOLDER": "name or formula (e.g. Quartz, TiO2)",
            "MATCH_TOL_DEFAULT": "0.2",
            "MATCH_TOL_STEP": "0.05",
            "MATCH_TOL_MIN": "0.01",
            "MATCH_TOL_TITLE": "deg 2θ",
            "SDBS_PANEL": "",
            "LAYERS_LABEL": "📋 Plotted Canvas Layers:",
            "NO_LAYERS_TEXT": "No Scans Loaded",
            "MATCH_MODAL_TITLE": "🌐 Reference Databases — Search &amp; Match",
            "CURSOR_INIT": "Cursor Position: 2θ = --",
            "RESULTS_TITLE": "📊 Optimized Peak Profile Coefficients Matrix",
            "TH_DATASET": "Dataset / Sample",
            "TH_CENTER": "Center Position (2θ)",
            "TH_AMP": "Amplitude Peak Max (counts)",
            "TH_FWHM": "FWHM Line Width",
            "PEAK_DETECT_MAX": "60",
            "PEAK_DETECT_PROM": "0.02",
            "PEAK_DETECT_DIST": "2",
        },
    },
    {
        "name": "raman",
        "out": SRC_DIR / "Raman" / "raman_plotter.html",
        "js_parts": ["raman.js", "spectroscopy.js", "common.js"],
        "tokens": {
            "PAGE_TITLE": "Web Raman Spectra Visualizer & Peak Fitting Tool",
            "SIDEBAR_TITLE": "🔬 Raman Spectra Analyzer",
            "SIDEBAR_INTRO": "Load spectra (HORIBA LabSpec .h5, .xml, JCAMP-DX, or two-column text), isolate regions of interest, and fit bands.",
            "FILE_INPUT_ID": "raman-files",
            "SUPPORTED_EXTS": ".h5, .hdf5, .xml, .jdx, .dx, .txt, .csv, .dat, .asc",
            "BG_SUB_BTN": "✨ Subtract Baseline",
            "SHIFT_HANDLER": "applyShift()",
            "SHIFT_BTN": "📐 Shift Raman shift",
            "SHIFT_STEP": "0.5",
            "AXIS_UNIT": "cm⁻¹",
            "NORM_DEFAULT": "10",
            "NORM_STEP": "1",
            "NORM_MIN": "0.1",
            "ADJUST_PANEL": _adjust_panel_html("100", "10"),
            "PEAK_WORD": "band",
            "STATUS_INIT": "Active spectra loaded: 0",
            "DB_QUERY_PLACEHOLDER": "name, formula or ID",
            "MATCH_TOL_DEFAULT": "12",
            "MATCH_TOL_STEP": "1",
            "MATCH_TOL_MIN": "1",
            "MATCH_TOL_TITLE": "cm⁻¹",
            "SDBS_PANEL": _sdbs_panel_html("a Raman spectrum"),
            "LAYERS_LABEL": "📋 Plotted Spectra Layers:",
            "NO_LAYERS_TEXT": "No Spectra Loaded",
            "MATCH_MODAL_TITLE": "🔬 Reference Databases — Search &amp; Match",
            "CURSOR_INIT": "Cursor Position: Raman shift = --",
            "RESULTS_TITLE": "📊 Peak Fit Results",
            "TH_DATASET": "Dataset / Spectrum",
            "TH_CENTER": "Center (cm⁻¹)",
            "TH_AMP": "Amplitude (counts)",
            "TH_FWHM": "FWHM (cm⁻¹)",
            "PEAK_DETECT_MAX": "40",
            "PEAK_DETECT_PROM": "0.04",
            "PEAK_DETECT_DIST": "3",
        },
    },
    {
        "name": "ftir",
        "out": SRC_DIR / "FTIR" / "ftir_plotter.html",
        "js_parts": ["ftir.js", "spectroscopy.js", "common.js"],
        "tokens": {
            "PAGE_TITLE": "Web FTIR Spectra Visualizer & Peak Fitting Tool",
            "SIDEBAR_TITLE": "🔬 FTIR Spectra Analyzer",
            "SIDEBAR_INTRO": "Load FTIR spectra (JCAMP-DX .jdx or two-column text), isolate regions of interest, and fit bands.",
            "FILE_INPUT_ID": "ftir-files",
            "SUPPORTED_EXTS": ".jdx, .dx, .csv, .txt, .dat, .asc",
            "BG_SUB_BTN": "✨ Subtract Baseline",
            "SHIFT_HANDLER": "applyShift()",
            "SHIFT_BTN": "📐 Shift Wavenumber",
            "SHIFT_STEP": "0.5",
            "AXIS_UNIT": "cm⁻¹",
            "NORM_DEFAULT": "10",
            "NORM_STEP": "1",
            "NORM_MIN": "0.1",
            "ADJUST_PANEL": _adjust_panel_html("0.1", "0.05"),
            "PEAK_WORD": "band",
            "STATUS_INIT": "Active spectra loaded: 0",
            "DB_QUERY_PLACEHOLDER": "name, formula or collection",
            "MATCH_TOL_DEFAULT": "12",
            "MATCH_TOL_STEP": "1",
            "MATCH_TOL_MIN": "1",
            "MATCH_TOL_TITLE": "cm⁻¹",
            "SDBS_PANEL": _sdbs_panel_html("an FT-IR spectrum"),
            "LAYERS_LABEL": "📋 Plotted Spectra Layers:",
            "NO_LAYERS_TEXT": "No Spectra Loaded",
            "MATCH_MODAL_TITLE": "🔬 Reference Databases — Search &amp; Match",
            "CURSOR_INIT": "Cursor Position: Wavenumber = --",
            "RESULTS_TITLE": "📊 Peak Fit Results",
            "TH_DATASET": "Dataset / Spectrum",
            "TH_CENTER": "Center (cm⁻¹)",
            "TH_AMP": "Amplitude (abs.)",
            "TH_FWHM": "FWHM (cm⁻¹)",
            "PEAK_DETECT_MAX": "40",
            "PEAK_DETECT_PROM": "0.04",
            "PEAK_DETECT_DIST": "3",
        },
    },
]


def render_target(target: dict) -> str:
    template = (WEB_DIR / "template.html").read_text(encoding="utf-8")
    css = (WEB_DIR / "common.css").read_text(encoding="utf-8")
    js_chunks = [(WEB_DIR / fn).read_text(encoding="utf-8") for fn in target["js_parts"]]
    combined_js = "\n\n".join(c.rstrip("\n") for c in js_chunks)
    for k in ("PEAK_DETECT_MAX", "PEAK_DETECT_PROM", "PEAK_DETECT_DIST"):
        combined_js = combined_js.replace("{{" + k + "}}", target["tokens"][k])

    html = template.replace("{{COMMON_CSS}}", _indent(css, 8))
    html = html.replace("{{COMBINED_JS}}", _indent(combined_js, 8))
    for k, v in target["tokens"].items():
        html = html.replace("{{" + k + "}}", v)
    if "{{" in html:
        import re
        leftover = re.findall(r"\{\{[A-Z0-9_]+\}\}", html)
        if leftover:
            raise ValueError(f"Unreplaced template placeholders in {target['name']}: {leftover}")
    return html


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build standalone HTML plotters from src/web/.")
    ap.add_argument("--check", action="store_true",
                    help="Verify existing HTML files match generated output without writing.")
    args = ap.parse_args(argv)

    stale = []
    for target in TARGETS:
        rendered = render_target(target)
        out_path: Path = target["out"]
        if args.check:
            current = out_path.read_text(encoding="utf-8") if out_path.exists() else ""
            if current != rendered:
                stale.append(str(out_path))
                print(f"STALE: {out_path}", file=sys.stderr)
            else:
                print(f"OK: {out_path} ({len(rendered.splitlines())} lines)")
        else:
            out_path.write_text(rendered, encoding="utf-8")
            print(f"Built {out_path} ({len(rendered.splitlines())} lines)")

    return 1 if stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
