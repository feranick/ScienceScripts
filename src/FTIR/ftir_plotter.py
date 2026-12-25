import os
import re
import sys
import threading
import json
import urllib.parse
import urllib.request
import webbrowser
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np

# Embed Matplotlib into Tkinter
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from scipy.optimize import curve_fit

try:
    from sciencescripts._math import (
        detect_reference_peaks,
        gaussian_profile,
        multi_gaussian_composite,
        peak_id_summary,
        peak_index_at,
        peak_index_build,
        peak_index_narrow,
        peak_index_rank,
        peak_match_candidates,
        peak_match_exclusive,
        peak_match_score,
        snip_background,
        synthesize_spectral_profile,
    )
    from sciencescripts._jcamp import (
        _asdf_expand,
        _asdf_tokenize,
        parse_jcamp_dx,
        parse_two_column_text as _parse_two_column_text,
    )
    from sciencescripts._h5lib import (
        H5_AVAILABLE,
        atomic_write_text,
        decode_attr as _decode,
        entry_readable,
        flat_entries,
        flat_is_flat,
        flat_string_col,
        load_generic_library,
        load_rruff_library,
        rruff_url,
        sniff_library_kind,
    )
    from sciencescripts._base_gui import BaseSpectroscopyPlotterGUI
except ImportError:
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from sciencescripts._math import (
        detect_reference_peaks,
        gaussian_profile,
        multi_gaussian_composite,
        peak_id_summary,
        peak_index_at,
        peak_index_build,
        peak_index_narrow,
        peak_index_rank,
        peak_match_candidates,
        peak_match_exclusive,
        peak_match_score,
        snip_background,
        synthesize_spectral_profile,
    )
    from sciencescripts._jcamp import (
        _asdf_expand,
        _asdf_tokenize,
        parse_jcamp_dx,
        parse_two_column_text as _parse_two_column_text,
    )
    from sciencescripts._h5lib import (
        H5_AVAILABLE,
        atomic_write_text,
        decode_attr as _decode,
        entry_readable,
        flat_entries,
        flat_is_flat,
        flat_string_col,
        load_generic_library,
        load_rruff_library,
        rruff_url,
        sniff_library_kind,
    )
    from sciencescripts._base_gui import BaseSpectroscopyPlotterGUI

if H5_AVAILABLE:
    import h5py

# ==========================================
# GLOBAL CONFIGURATIONS & CONSTANTS
# ==========================================
VERSION_TAG = "ftir-v2026.07.29.2"

# RRUFF reference database (open FTIR spectra of minerals).
# Data are distributed as per-quality zip archives of two-column .txt files.
RRUFF_BASE_URL = "https://www.rruff.net/zipped_data_files/infrared/"
RRUFF_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".ftir_plotter_rruff")

# Open Specy (https://openspecy.org, CC-BY) -- polymers, microplastics,
# pigments and organics. Its infrared holdings (FLOPP, FLOPP-e, Primpke,
# Cabernard) are if anything larger than its Raman ones. Used offline only,
# via .h5 libraries baked by build_openspecy_library.py --only ftir; the same
# files load in the browser build, which cannot fetch anything cross-origin.
OPENSPECY_URL = "https://openspecy.org"

# NIST Chemistry WebBook, SRD 69 -- ~16k IR spectra served as JCAMP-DX.
# Online only, on demand, cached locally: the data *compilation* is
# copyrighted by the U.S. Secretary of Commerce, so this app fetches
# individual spectra for your own use and never bakes a redistributable
# library out of them. NIST explicitly welcomes deep links to species pages.
NIST_BASE_URL = "https://webbook.nist.gov/cgi/cbook.cgi"
NIST_SPECIES_URL = NIST_BASE_URL + "?ID={sid}&Units=SI"
NIST_JCAMP_URL = NIST_BASE_URL + "?JCAMP={sid}&Index={index}&Type=IR"
NIST_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".ftir_plotter_nist")
NIST_UA = ("Mozilla/5.0 (compatible; FTIR-Plotter/1.0; "
           "+https://webbook.nist.gov/chemistry/)")

# SDBS -- Spectral Database for Organic Compounds (AIST, Japan), ~34k
# compounds including FT-IR. Deliberately NOT automated: SDBS prohibits
# automated retrieval and rate-limits access, so the app only opens the
# search page and lets the user download by hand. The resulting JCAMP-DX
# file imports through the normal file open dialog.
SDBS_SEARCH_URL = "https://sdbs.db.aist.go.jp/sdbs/cgi-bin/cre_index.cgi"


# ---- Peak identification on hover: per-app display settings ----------------
PEAKID_UNIT = "cm⁻¹"
PEAKID_AXIS = "Wavenumber"
PEAKID_WORD = "band"
PEAKID_FMT = ".0f"
PEAKID_DEF_TOL = 12.0
PEAKID_SNAP_MIN = 4.0
PEAKID_NAME_CAP = 200          # above this, show counts but no names
PEAKID_TOP_SHOW = 6
PEAKID_MAX_POSITIONS = 40_000_000


# ==========================================
# PARSING ENGINE CORE LOGIC
# ==========================================


def load_raman_data(file_path):
    """
    Parses an FTIR spectrum file and returns a list of spectra, each as a dict
    {'x': wavenumber array, 'y': absorbance array, 'label': str}.

    Supported:
      * .jdx / .dx / .jcm  -> JCAMP-DX (e.g. Thermo Nicolet export)
      * .txt / .csv / .dat / .asc -> two-column (Wavenumber, Absorbance),
                         including RRUFF reference files with '##' headers
    """
    ext = os.path.splitext(file_path)[1].lower()
    filename = os.path.basename(file_path)
    base_id = os.path.splitext(filename)[0]

    if ext in ('.jdx', '.dx', '.jcm'):
        return _load_jcamp(file_path, base_id)
    elif ext in ('.txt', '.csv', '.dat', '.asc'):
        return _load_two_column(file_path, base_id)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")


def _load_jcamp(file_path, base_id):
    """Loads a JCAMP-DX spectrum from disk (instrument export, NIST, SDBS, ROD).
    Returns [{'x': wavenumber, 'y': absorbance, 'label': str}]."""
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()
    x, y, header = parse_jcamp_dx(text)
    label = (header.get('TITLE') or '').strip() or base_id
    dtype = (header.get('DATA TYPE') or '').strip().upper()
    if dtype and 'INFRARED' not in dtype and 'IR' not in dtype:
        label = f"{label} [{dtype.title()}]"
    return [{'x': x, 'y': y, 'label': label}]


def _load_two_column(file_path, base_id):
    """Parses a two-column (Wavenumber, Absorbance) text file.

    Handles plain FTIR .txt exports and RRUFF reference files, whose
    metadata lines start with '##' (e.g. ##NAMES=Quartz, ##RRUFFID=R040031).
    """
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()
    x, y, label = _parse_two_column_text(text, base_id)
    if len(x) == 0:
        raise ValueError("Could not parse two numeric columns (Wavenumber, Intensity).")
    return [{'x': x, 'y': y, 'label': label}]


# ==========================================
# RRUFF REFERENCE DATABASE (download / cache / search)
# ==========================================

def load_rruff_h5_library(path):
    """Reads a consolidated RRUFF library .h5 (built by build_rruff_ir_library.py)."""
    return load_rruff_library(path, include_quality=True)


# ==========================================
# BAKED REFERENCE LIBRARIES (.h5)
# ==========================================

def load_speclib_h5(path):
    """Reads a baked reference library .h5 (build_openspecy_library.py, ROD/COD, or flat)."""
    return load_generic_library(
        path,
        default_source='Library',
        id_attrs=('rruff_id', 'rod_id', 'id'),
        extra_fields=(
            ('collection', 'collection'),
            ('spectrum_type', 'spectrum_type'),
        ),
    )


# ==========================================
# NIST CHEMISTRY WEBBOOK (online, on demand)
# ==========================================

def _nist_http_get(url, timeout=45, retries=2, binary=False):
    last = None
    for _ in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": NIST_UA})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            return raw if binary else raw.decode("utf-8", errors="replace")
        except Exception as e:                     # noqa: BLE001 - retry anything
            last = e
    raise last


def nist_species_url(sid):
    return NIST_SPECIES_URL.format(sid=sid)


def nist_search(query, field="auto", limit=100, timeout=45):
    """Searches the WebBook for species that have IR spectra.

    `field` is 'name', 'formula', 'cas', 'id', or 'auto'. A search that matches
    exactly one species redirects straight to its page, so we handle both the
    hit-list and single-species cases.

    Returns [{'name', 'id', 'formula', 'url'}]. Note these are *species*, not
    spectra -- a species commonly has several IR spectra (phases, instruments,
    resolutions), enumerated separately by nist_species_spectra().
    """
    q = str(query or "").strip()
    if not q:
        return []
    if field == "auto":
        if re.fullmatch(r"C?\d{2,7}-?\d{0,2}-?\d?", q) and any(c.isdigit() for c in q):
            field = "cas" if "-" in q else "id"
        elif re.fullmatch(r"[A-Z][A-Za-z0-9]*", q) and any(c.isdigit() for c in q):
            field = "formula"
        else:
            field = "name"

    if field == "id":
        sid = q if q.upper().startswith("C") else "C" + q
        params = {"ID": sid, "Units": "SI", "Mask": "80"}
    elif field == "cas":
        params = {"ID": "C" + re.sub(r"\D", "", q), "Units": "SI", "Mask": "80"}
    elif field == "formula":
        params = {"Formula": q, "NoIon": "on", "Units": "SI", "cIR": "on"}
    else:
        params = {"Name": q, "Units": "SI", "cIR": "on"}

    html = _nist_http_get(f"{NIST_BASE_URL}?{urllib.parse.urlencode(params)}",
                          timeout=timeout)
    return _nist_parse_search(html, limit=limit)


def _nist_parse_search(html, limit=100):
    """Pulls species out of a WebBook search response.

    Deliberately regex-based rather than a DOM parse: the WebBook markup is
    stable, simple, and this keeps the app dependency-free.
    """
    hits, seen = [], set()

    # Single-species page: <h1 id="Top">Name</h1> plus an ID in the links.
    m_title = re.search(r'<h1[^>]*id="Top"[^>]*>(.*?)</h1>', html, re.S | re.I)
    m_id = re.search(r'[?&](?:ID|Struct|Str2File)=(C\d+)', html)
    if m_title and m_id and 'Search Results' not in m_title.group(1):
        name = _strip_tags(m_title.group(1))
        formula = ""
        mf = re.search(r'Formula</a>[^:]*:</strong>\s*([^<\s]+)', html, re.I)
        if mf:
            formula = _strip_tags(mf.group(1))
        if name:
            return [{'name': name, 'id': m_id.group(1), 'formula': formula,
                     'url': nist_species_url(m_id.group(1))}]

    # Hit list: <a href="/cgi/cbook.cgi?ID=C71432&...">Name</a>
    for m in re.finditer(r'href="[^"]*[?&]ID=(C\d+)[^"]*"[^>]*>(.*?)</a>', html, re.S | re.I):
        sid, name = m.group(1), _strip_tags(m.group(2))
        if not name or sid in seen or len(name) > 120:
            continue
        seen.add(sid)
        hits.append({'name': name, 'id': sid, 'formula': '',
                     'url': nist_species_url(sid)})
        if len(hits) >= limit:
            break
    return hits


def _strip_tags(s):
    s = re.sub(r'<[^>]+>', '', s or '')
    s = (s.replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>')
          .replace('&quot;', '"').replace('&#39;', "'").replace('&nbsp;', ' '))
    return " ".join(s.split())


def nist_species_spectra(sid, timeout=45):
    """Lists the IR spectra available for one species.

    Returns [{'index', 'description'}] -- the description carries phase,
    instrument and resolution, which is what distinguishes the (often many)
    spectra of a single compound.
    """
    html = _nist_http_get(nist_species_url(sid) + "&Mask=80", timeout=timeout)
    out, seen = [], set()
    for m in re.finditer(
            r'href="[^"]*Type=IR-SPEC&(?:amp;)?Index=(\d+)[^"]*"[^>]*>(.*?)</a>',
            html, re.S | re.I):
        idx = int(m.group(1))
        if idx in seen:
            continue
        seen.add(idx)
        out.append({'index': idx, 'description': _strip_tags(m.group(2))})
    if not out:
        out = [{'index': 0, 'description': 'IR spectrum'}]
    return sorted(out, key=lambda d: d['index'])


def nist_fetch_ir(sid, index=0, timeout=45, use_cache=True):
    """Downloads (and caches) one NIST IR spectrum. Returns (x, y, header).

    Cached under ~/.ftir_plotter_nist/ so repeat use costs nothing and NIST
    isn't hit twice for the same spectrum.
    """
    os.makedirs(NIST_CACHE_DIR, exist_ok=True)
    path = os.path.join(NIST_CACHE_DIR, f"{sid}_{index}.jdx")
    text = None
    if use_cache and os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    if text is None:
        text = _nist_http_get(NIST_JCAMP_URL.format(sid=sid, index=index),
                              timeout=timeout)
        if "##" not in text:
            raise ValueError(f"NIST returned no JCAMP data for {sid} index {index}")
        try:
            atomic_write_text(path, text)
        except Exception:
            pass
    x, y, header = parse_jcamp_dx(text)
    yunits = (header.get("YUNITS") or "").upper()
    if "TRANSMIT" in yunits:
        # Convert transmittance (0..1 or 0..100%) to absorbance so bands point upward
        scale = 100.0 if (y.size and float(np.nanmax(y)) > 2.0) else 1.0
        t = np.clip(y / scale, 1e-4, 1.0)
        y = -np.log10(t)
    return x, y, header


# ==========================================
# GUI & EMBEDDED PLOTTING INTERFACE
# ==========================================

class FTIRPlotterGUI(BaseSpectroscopyPlotterGUI):
    PEAKID_UNIT = PEAKID_UNIT
    PEAKID_AXIS = PEAKID_AXIS
    PEAKID_WORD = PEAKID_WORD
    PEAKID_FMT = PEAKID_FMT
    PEAKID_DEF_TOL = PEAKID_DEF_TOL
    PEAKID_SNAP_MIN = PEAKID_SNAP_MIN
    PEAKID_NAME_CAP = PEAKID_NAME_CAP
    PEAKID_TOP_SHOW = PEAKID_TOP_SHOW
    PEAKID_MAX_POSITIONS = PEAKID_MAX_POSITIONS
    PEAKID_DETECT_DIST = 3
    DB_TOL_UNIT = "cm⁻¹"
    DB_COUNT_NOUN = "spectra"
    DB_SKIP_KINDS = ("online",)
    DEFAULT_OFFSET_STEP = 0.1

    def __init__(self, root):
        self.root = root
        self.root.title("FTIR Spectra Analysis Toolkit")
        self.root.geometry("1240x900")
        self.root.minsize(1000, 640)

        style = ttk.Style()
        style.theme_use('clam')

        # In-memory session state
        self.active_datasets = {}
        self.peak_guesses = []
        # Peak identification on hover: index, narrowed base and caches. Built
        # lazily on first use so a session that never enables it pays nothing.
        self._peakid_index = None
        self._peakid_sig = ''
        self._peakid_base = None
        self._peakid_base_sig = ''
        self._peakid_peak_cache = {}
        self._peakid_annot = None
        self._peakid_last = None
        self.guess_lines_artists = []
        self.fitted_curves_artists = []
        self.target_checkbox_vars = {}
        self.history_stack = []

        self.fitting_mode_active = False
        self.normalization_mode_active = False
        self.cursor_line = None

        # Interactive wheel-adjust (offset / scale)
        self.adjust_mode = None          # None | 'offset' | 'scale'
        self.adjust_armed = False        # one history snapshot per wheel session
        self.line_map = {}               # dataset key -> Line2D (for fast updates)
        self._adjust_key_by_label = {}

        # --- Left Sidebar Panel Layout (scrollable so nothing is ever clipped) ---
        sidebar_container = ttk.Frame(root)
        sidebar_container.pack(side="left", fill="y", padx=5, pady=5)
        sidebar_canvas = tk.Canvas(sidebar_container, borderwidth=0, highlightthickness=0, width=300)
        sidebar_vscroll = ttk.Scrollbar(sidebar_container, orient="vertical", command=sidebar_canvas.yview)
        sidebar_canvas.configure(yscrollcommand=sidebar_vscroll.set)
        sidebar_vscroll.pack(side="right", fill="y")
        sidebar_canvas.pack(side="left", fill="both", expand=True)

        sidebar_frame = ttk.Frame(sidebar_canvas, padding=12)
        sidebar_window = sidebar_canvas.create_window((0, 0), window=sidebar_frame, anchor="nw")
        sidebar_frame.bind("<Configure>", lambda e: sidebar_canvas.configure(scrollregion=sidebar_canvas.bbox("all")))
        sidebar_canvas.bind("<Configure>", lambda e: sidebar_canvas.itemconfig(sidebar_window, width=e.width))

        def _sidebar_wheel(event):
            if event.num == 5 or event.delta < 0:
                sidebar_canvas.yview_scroll(1, "units")
            elif event.num == 4 or event.delta > 0:
                sidebar_canvas.yview_scroll(-1, "units")

        # Only capture the wheel while the pointer is over the sidebar, so it
        # doesn't interfere with the plot's own wheel-adjust behaviour.
        sidebar_canvas.bind("<Enter>", lambda e: (
            sidebar_canvas.bind_all("<MouseWheel>", _sidebar_wheel),
            sidebar_canvas.bind_all("<Button-4>", _sidebar_wheel),
            sidebar_canvas.bind_all("<Button-5>", _sidebar_wheel)))
        sidebar_canvas.bind("<Leave>", lambda e: (
            sidebar_canvas.unbind_all("<MouseWheel>"),
            sidebar_canvas.unbind_all("<Button-4>"),
            sidebar_canvas.unbind_all("<Button-5>")))

        ttk.Label(sidebar_frame, text="🔬 FTIR Spectra Analyzer", font=("Helvetica", 12, "bold")).pack(side="top", anchor="w", pady=(0, 10))

        ttk.Button(sidebar_frame, text="📁 Select File(s)", command=self.select_and_plot_files).pack(side="top", fill="x", pady=3)
        ttk.Button(sidebar_frame, text="✂️ Crop to View", command=self.crop_to_current_view).pack(side="top", fill="x", pady=3)
        ttk.Button(sidebar_frame, text="✨ Subtract Baseline", command=self.subtract_background_profile).pack(side="top", fill="x", pady=3)
        ttk.Button(sidebar_frame, text="🧪 Subtract Reference Scan", command=self.open_blank_subtraction_dialog).pack(side="top", fill="x", pady=3)

        # Savitzky-Golay smoothing row
        smooth_row = ttk.Frame(sidebar_frame)
        smooth_row.pack(side="top", fill="x", pady=3)
        ttk.Button(smooth_row, text="🍃 Smooth Noise", command=self.smooth_active_profiles).pack(side="left", fill="x", expand=True)
        ttk.Label(smooth_row, text="Win:", font=("Helvetica", 9)).pack(side="left", padx=(4, 1))
        self.ent_smooth_win = ttk.Entry(smooth_row, width=4)
        self.ent_smooth_win.insert(0, "11")
        self.ent_smooth_win.pack(side="left", padx=1)

        # Wavenumber (x) calibration shift row
        shift_row = ttk.Frame(sidebar_frame)
        shift_row.pack(side="top", fill="x", pady=3)
        ttk.Button(shift_row, text="📐 Shift Wavenumber", command=self.apply_shift).pack(side="left", fill="x", expand=True)
        ttk.Label(shift_row, text="Δ:", font=("Helvetica", 9)).pack(side="left", padx=(4, 1))
        self.ent_shift_val = ttk.Entry(shift_row, width=5)
        self.ent_shift_val.insert(0, "0.0")
        self.ent_shift_val.pack(side="left", padx=1)
        ttk.Label(shift_row, text="cm⁻¹", font=("Helvetica", 9)).pack(side="left", padx=(1, 2))

        # Normalization row
        norm_row = ttk.Frame(sidebar_frame)
        norm_row.pack(side="top", fill="x", pady=3)
        self.btn_normalize_toggle = ttk.Button(norm_row, text="⚖️ Normalize to Peak", command=self.toggle_normalization_mode)
        self.btn_normalize_toggle.pack(side="left", fill="x", expand=True)
        ttk.Label(norm_row, text="±", font=("Helvetica", 10)).pack(side="left", padx=(5, 1))
        self.ent_norm_span = ttk.Entry(norm_row, width=5)
        self.ent_norm_span.insert(0, "10")
        self.ent_norm_span.pack(side="left", padx=1)
        ttk.Label(norm_row, text="cm⁻¹", font=("Helvetica", 10)).pack(side="left", padx=(1, 2))

        # Interactive wheel-adjust panel (add / multiply)
        adjust_frame = ttk.LabelFrame(sidebar_frame, text=" 🎚️ Interactive Adjust (mouse wheel) ", padding=(8, 6))
        adjust_frame.pack(side="top", fill="x", pady=4)
        t_row = ttk.Frame(adjust_frame)
        t_row.pack(fill="x")
        ttk.Label(t_row, text="Target:", font=("Helvetica", 8, "bold")).pack(side="left")
        self.combo_adjust_target = ttk.Combobox(t_row, state="readonly", width=16, values=[])
        self.combo_adjust_target.pack(side="left", fill="x", expand=True, padx=(3, 0))
        m_row = ttk.Frame(adjust_frame)
        m_row.pack(fill="x", pady=(4, 0))
        self.btn_adjust_offset = ttk.Button(m_row, text="➕ Offset", command=lambda: self.set_adjust_mode('offset'))
        self.btn_adjust_offset.pack(side="left", fill="x", expand=True)
        self.btn_adjust_scale = ttk.Button(m_row, text="✖ Scale", command=lambda: self.set_adjust_mode('scale'))
        self.btn_adjust_scale.pack(side="left", fill="x", expand=True, padx=(4, 0))
        s_row = ttk.Frame(adjust_frame)
        s_row.pack(fill="x", pady=(4, 0))
        ttk.Label(s_row, text="Δ+:", font=("Helvetica", 8)).pack(side="left")
        self.ent_offset_step = ttk.Entry(s_row, width=7)
        self.ent_offset_step.insert(0, "0.1")
        self.ent_offset_step.pack(side="left", padx=(1, 8))
        ttk.Label(s_row, text="×%:", font=("Helvetica", 8)).pack(side="left")
        self.ent_scale_step = ttk.Entry(s_row, width=5)
        self.ent_scale_step.insert(0, "5")
        self.ent_scale_step.pack(side="left", padx=1)
        # Step buttons: click to nudge (no scroll wheel required, e.g. on a MacBook)
        step_btn_row = ttk.Frame(adjust_frame)
        step_btn_row.pack(fill="x", pady=(4, 0))
        ttk.Button(step_btn_row, text="➖ Down", command=lambda: self.adjust_step_button(-1)).pack(side="left", fill="x", expand=True)
        ttk.Button(step_btn_row, text="Up ➕", command=lambda: self.adjust_step_button(1)).pack(side="left", fill="x", expand=True, padx=(4, 0))
        ttk.Label(adjust_frame, text="Pick a target and mode, then use ➖ / ➕ (or scroll the wheel / two-finger scroll over the plot).",
                  font=("Helvetica", 8), foreground="#555555", wraplength=250).pack(anchor="w", pady=(3, 0))

        self.btn_fit_toggle = ttk.Button(sidebar_frame, text="🎯 Peak Selection: OFF", command=self.toggle_fitting_mode)
        self.btn_fit_toggle.pack(side="top", fill="x", pady=3)

        self.btn_run_fit = ttk.Button(sidebar_frame, text="⚡ Fit", command=self.run_peak_optimization, state="disabled")
        self.btn_run_fit.pack(side="top", fill="x", pady=3)

        ttk.Button(sidebar_frame, text="📥 Export to CSV", command=self.export_active_data_to_csv).pack(side="top", fill="x", pady=3)
        ttk.Button(sidebar_frame, text="🗑️ Clear Canvas", command=self.clear_canvas).pack(side="top", fill="x", pady=3)
        self.btn_undo = ttk.Button(sidebar_frame, text="↩️ Undo Last Action", command=self.undo_last_action, state="disabled")
        self.btn_undo.pack(side="top", fill="x", pady=3)

        ttk.Separator(sidebar_frame, orient="horizontal").pack(side="top", fill="x", pady=10)

        # Status badge
        self.status_var = tk.StringVar(value="Active spectra loaded: 0")
        lbl_status = ttk.Label(sidebar_frame, textvariable=self.status_var, font=("Helvetica", 9, "bold"), background="#cff4fc", foreground="#055160", relief="solid", borderwidth=1, padding=6, anchor="center")
        lbl_status.pack(side="top", fill="x", pady=2)

        # --- RRUFF Reference Database Panel ---
        # --- Unified Reference Databases panel -------------------------------
        # One search box over every enabled source: the RRUFF infrared folder /
        # dataset / .h5 library, any number of baked .h5 libraries (Open Specy
        # and friends), and NIST WebBook when its online mode is on. Results
        # merge into one list with a source tag, and Match ranks across all
        # enabled offline sources in a single pass.
        panel_db = ttk.LabelFrame(sidebar_frame, text=" 🔬 Reference Databases ", padding=(8, 6))
        panel_db.pack(side="top", fill="x", pady=5)

        db_search_row = ttk.Frame(panel_db)
        db_search_row.pack(fill="x", pady=(0, 3))
        self.ent_db_query = ttk.Entry(db_search_row)
        self.ent_db_query.pack(side="left", fill="x", expand=True)
        self.ent_db_query.bind("<Return>", lambda e: self.db_run_search())
        ttk.Button(db_search_row, text="🔍", width=3, command=self.db_run_search).pack(side="right", padx=(3, 0))

        self.db_sources_frame = ttk.Frame(panel_db)
        self.db_sources_frame.pack(fill="x", pady=(0, 3))

        self.db_results_list = tk.Listbox(panel_db, height=5, exportselection=False)
        self.db_results_list.pack(fill="x", pady=(0, 3))
        self.db_results_list.bind("<Double-1>", lambda e: self.db_overlay_selected())

        db_act = ttk.Frame(panel_db)
        db_act.pack(fill="x", pady=(0, 2))
        ttk.Button(db_act, text="➕ Overlay", command=self.db_overlay_selected).pack(side="left", fill="x", expand=True)
        self.btn_db_match = ttk.Button(db_act, text="🎯 Match", command=self.db_match_by_peaks)
        self.btn_db_match.pack(side="left", fill="x", expand=True, padx=(4, 4))
        self.ent_db_match_tol = ttk.Entry(db_act, width=5, justify="center")
        self.ent_db_match_tol.insert(0, "12")
        self.ent_db_match_tol.pack(side="left")

        db_mode = ttk.Frame(panel_db)
        db_mode.pack(fill="x", pady=(0, 2))
        self.db_exclusive_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(db_mode, text="Exclusive", variable=self.db_exclusive_var).pack(side="left")
        ttk.Label(db_mode, text="noise floor", font=("Helvetica", 8)).pack(side="left", padx=(8, 2))
        self.ent_db_floor = ttk.Entry(db_mode, width=4, justify="center")
        self.ent_db_floor.insert(0, "5")
        self.ent_db_floor.pack(side="left")
        ttk.Label(db_mode, text="%", font=("Helvetica", 8)).pack(side="left")

        db_ident = ttk.Frame(panel_db)
        db_ident.pack(fill="x", pady=(0, 2))
        self.peakid_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(db_ident, text="🔎 Identify on hover", variable=self.peakid_var,
                        command=self.peakid_toggle).pack(side="left")
        self.peakid_note = tk.StringVar(value="")
        ttk.Label(panel_db, textvariable=self.peakid_note, font=("Helvetica", 7),
                  foreground="#6c757d", wraplength=210, justify="left").pack(fill="x")

        self.db_status_var = tk.StringVar(value="Add a library under Manage sources, then search.")
        ttk.Label(panel_db, textvariable=self.db_status_var, font=("Helvetica", 8),
                  foreground="#555555", wraplength=250).pack(anchor="w")

        db_toggle_row = ttk.Frame(panel_db)
        db_toggle_row.pack(fill="x", pady=(4, 0))
        ttk.Label(db_toggle_row, text="Manage sources", font=("Helvetica", 8),
                  foreground="#6c757d").pack(side="left")
        self.btn_db_manage = ttk.Button(db_toggle_row, text="▾", width=3, command=self.db_toggle_manage)
        self.btn_db_manage.pack(side="right")

        self.db_manage_frame = ttk.Frame(panel_db)
        self._db_manage_open = False
        mf = self.db_manage_frame

        ttk.Button(mf, text="📚 Add .h5 librar(ies)…", command=self.db_add_libraries).pack(fill="x", pady=2)

        ttk.Separator(mf, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(mf, text="NIST WebBook (online)", font=("Helvetica", 8, "bold")).pack(anchor="w")
        nist_mode_row = ttk.Frame(mf)
        nist_mode_row.pack(fill="x", pady=2)
        self.nist_mode_var = tk.StringVar(value="off")
        ttk.Radiobutton(nist_mode_row, text="Off", value="off", variable=self.nist_mode_var,
                        command=self.db_refresh).pack(side="left")
        ttk.Radiobutton(nist_mode_row, text="Include in search", value="online",
                        variable=self.nist_mode_var, command=self.db_refresh).pack(side="left", padx=(6, 0))
        nist_field_row = ttk.Frame(mf)
        nist_field_row.pack(fill="x", pady=2)
        ttk.Label(nist_field_row, text="as", font=("Helvetica", 8)).pack(side="left")
        self.combo_nist_field = ttk.Combobox(nist_field_row, state="readonly", width=8,
                                             values=("auto", "name", "formula", "cas", "id"))
        self.combo_nist_field.current(0)
        self.combo_nist_field.pack(side="left", padx=(3, 0))
        ttk.Label(nist_field_row, text="max:", font=("Helvetica", 8)).pack(side="left", padx=(8, 0))
        self.ent_nist_cap = ttk.Entry(nist_field_row, width=5)
        self.ent_nist_cap.insert(0, "25")
        self.ent_nist_cap.pack(side="left", padx=(3, 0))
        self.btn_nist_online_match = ttk.Button(
            mf, text="🎯 Match NIST Search Hits",
            command=self.nist_match_by_peaks)
        self.btn_nist_online_match.pack(fill="x", pady=2)

        ttk.Separator(mf, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(mf, text="SDBS (organic compounds)", font=("Helvetica", 8, "bold")).pack(anchor="w")
        ttk.Label(mf, text="Opens SDBS in your browser; download an FT-IR spectrum there, "
                           "then load the .jdx normally. SDBS does not permit automated downloads.",
                  font=("Helvetica", 8), foreground="#555555", wraplength=240).pack(anchor="w")
        ttk.Button(mf, text="🔗 Look up in SDBS", command=self.sdbs_lookup).pack(fill="x", pady=2)

        # Aliases so the retained per-source code keeps working against the
        # shared widgets of the unified panel.
        self.ent_rruff_query = self.ent_db_query
        self.ent_lib_query = self.ent_db_query
        self.ent_nist_query = self.ent_db_query
        self.ent_sdbs_query = self.ent_db_query
        self.ent_lib_match_tol = self.ent_db_match_tol
        self.ent_match_tol = self.ent_db_match_tol
        self.rruff_status_var = self.db_status_var
        self.lib_status_var = self.db_status_var
        self.nist_status_var = self.db_status_var
        self.btn_rruff_match = self.btn_db_match
        self.btn_nist_match = self.btn_nist_online_match
        self.rruff_results_list = self.db_results_list
        self.lib_results_list = self.db_results_list
        self.nist_results_list = self.db_results_list
        self.rruff_search_hits = []
        self.lib_search_hits = []
        self.nist_hits = []
        self.db_hits = []
        self.db_disabled = set()
        self.spec_libs = []
        self.lib_frame = self.db_sources_frame
        self.lib_cfg_path = os.path.join(os.path.expanduser("~"), ".ftir_plotter_libraries.json")
        self._nist_scan_cancel = False
        self.rruff_lib = None
        self._lib_load_config()
        self.db_refresh()
        # --- Active Layers Control Panel ---
        self.panel_fit_targets = ttk.LabelFrame(sidebar_frame, text=" 📋 Plotted Spectra Layers ", padding=(8, 6))
        self.panel_fit_targets.pack(side="top", fill="x", pady=8, expand=True)
        self.lbl_no_targets = ttk.Label(self.panel_fit_targets, text="No Spectra Loaded", font=("Helvetica", 9, "italic"), foreground="#888888")
        self.lbl_no_targets.pack(side="top", anchor="w", padx=4)

        lbl_version = ttk.Label(sidebar_frame, text=VERSION_TAG, font=("Helvetica", 8), foreground="#888888")
        lbl_version.pack(side="bottom", pady=2)

        # --- Main Viewport ---
        self.main_container = ttk.PanedWindow(root, orient="vertical")
        self.main_container.pack(side="right", fill="both", expand=True, padx=10, pady=5)

        self.plot_frame = ttk.Frame(self.main_container, padding=5, relief="groove")
        self.main_container.add(self.plot_frame, weight=3)

        self.fig = Figure(figsize=(6, 4), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.configure_axis_labels()

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill="both", expand=True)

        self.toolbar = NavigationToolbar2Tk(self.canvas, self.plot_frame)
        self.toolbar.update()
        self.toolbar.pack(side="top", fill="x")

        self.cursor_var = tk.StringVar(value="Cursor Position: Wavenumber = --")
        ttk.Label(self.plot_frame, textvariable=self.cursor_var, font=("Consolas", 10, "bold"), background="#e9ecef", relief="solid", borderwidth=1, padding=5).pack(side="bottom", fill="x", pady=(4, 0))

        # --- Bottom Results Dashboard ---
        self.table_frame = ttk.LabelFrame(self.main_container, text=" 📊 Peak Fit Results ", padding=5)
        self.main_container.add(self.table_frame, weight=1)

        self.result_table = ttk.Treeview(self.table_frame, columns=("Dataset", "Peak", "Center", "Amplitude", "FWHM"), show="headings", height=5)
        self.result_table.heading("Dataset", text="Dataset / Spectrum")
        self.result_table.heading("Peak", text="Peak Index")
        self.result_table.heading("Center", text="Center (cm⁻¹)")
        self.result_table.heading("Amplitude", text="Amplitude (abs.)")
        self.result_table.heading("FWHM", text="FWHM (cm⁻¹)")

        self.result_table.column("Dataset", width=160, anchor="w")
        self.result_table.column("Peak", width=110, anchor="center")
        self.result_table.column("Center", width=130, anchor="center")
        self.result_table.column("Amplitude", width=130, anchor="center")
        self.result_table.column("FWHM", width=130, anchor="center")
        self.result_table.pack(fill="both", expand=True)

        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        self.canvas.mpl_connect('button_press_event', self.on_canvas_click)
        self.canvas.mpl_connect('scroll_event', self.on_scroll)

    def configure_axis_labels(self):
        self.ax.set_xlabel(r"Wavenumber (cm$^{-1}$)", fontsize=10, fontweight='bold')
        self.ax.set_ylabel("Absorbance", fontsize=10, fontweight='bold')
        self.ax.set_title("FTIR Spectra", fontsize=11, fontweight='bold', pad=8)
        self.ax.grid(True, linestyle="--", alpha=0.5)

    def save_to_history(self):
        if len(self.history_stack) >= 25:
            self.history_stack.pop(0)
        tree_cache = []
        for row in self.result_table.get_children():
            tree_cache.append(self.result_table.item(row)['values'])
        snapshot = {
            'active_datasets': {k: {
                'angles': np.copy(v['angles']),
                'intensities': np.copy(v['intensities']),
                'label': v['label'],
                'rruff_name': v.get('rruff_name'),
                'rruff_id': v.get('rruff_id'),
                'rruff_url': v.get('rruff_url')
            } for k, v in self.active_datasets.items()},
            'peak_guesses': list(self.peak_guesses),
            'table_data': tree_cache
        }
        self.history_stack.append(snapshot)
        self.btn_undo.config(state="normal")

    def undo_last_action(self):
        if not self.history_stack:
            return
        snapshot = self.history_stack.pop()
        for line in self.fitted_curves_artists:
            try: line.remove()
            except Exception: pass
        for line in self.guess_lines_artists:
            try: line.remove()
            except Exception: pass
        self.fitted_curves_artists = []
        self.guess_lines_artists = []
        self.active_datasets = snapshot['active_datasets']
        self.peak_guesses = snapshot['peak_guesses']
        for row in self.result_table.get_children():
            self.result_table.delete(row)
        for values in snapshot['table_data']:
            self.result_table.insert("", "end", values=values)
        self.replot_and_refresh_canvas()
        if not self.history_stack:
            self.btn_undo.config(state="disabled")

    def refresh_checkbox_targets_panel(self):
        for child in self.panel_fit_targets.winfo_children():
            child.destroy()
        if not self.active_datasets:
            self.lbl_no_targets = ttk.Label(self.panel_fit_targets, text="No Spectra Loaded", font=("Helvetica", 9, "italic"), foreground="#888888")
            self.lbl_no_targets.pack(side="top", anchor="w", padx=4)
            return
        for key, data in list(self.active_datasets.items()):
            row_frame = ttk.Frame(self.panel_fit_targets)
            row_frame.pack(side="top", fill="x", pady=2, expand=True)
            # Packed before the label for the same reason as the source rows: Tk
            # allocates in pack order, so a long dataset name left this button a
            # sliver. "✕" also renders in the default font, where "❌" often does not.
            btn_del = ttk.Button(row_frame, text="✕", width=3,
                                 command=lambda k=key: self.remove_specific_dataset(k))
            btn_del.pack(side="right", anchor="e", padx=(4, 0))
            if not key.startswith("__fit_") and not key.startswith("__ref_"):
                if key not in self.target_checkbox_vars:
                    self.target_checkbox_vars[key] = tk.BooleanVar(value=True)
                cb = ttk.Checkbutton(row_frame, text=data['label'],
                                     variable=self.target_checkbox_vars[key],
                                     command=self.redraw_plot)
                cb.pack(side="left", anchor="w")
            else:
                url = rruff_url(data.get('rruff_name'), data.get('rruff_id'), data.get('rruff_url')) if key.startswith("__ref_") else None
                if url:
                    lbl = ttk.Label(row_frame, text=data['label'], font=("Helvetica", 9, "underline"),
                                    foreground="#0d6efd", cursor="hand2")
                    lbl.bind("<Button-1>", lambda e, u=url: webbrowser.open_new_tab(u))
                else:
                    lbl = ttk.Label(row_frame, text=data['label'], font=("Helvetica", 9, "italic"), foreground="#555555")
                lbl.pack(side="left", anchor="w", padx=4)

    def remove_specific_dataset(self, key_to_remove):
        self.save_to_history()
        if key_to_remove in self.active_datasets:
            del self.active_datasets[key_to_remove]
        for k in list(self.active_datasets.keys()):
            if k.startswith("__fit_") and k.endswith(f"_{key_to_remove}"):
                del self.active_datasets[k]
        self.replot_and_refresh_canvas()

    def on_mouse_move(self, event):
        if event.inaxes == self.ax and self.active_datasets:
            x = event.xdata
            self.cursor_var.set(f"Cursor Position: Wavenumber = {x:.2f} cm⁻¹")
            self.peakid_hover(x)
            if self.cursor_line is None:
                self.cursor_line = self.ax.axvline(x, color='red', linestyle='--', linewidth=1.0, alpha=0.5)
            else:
                self.cursor_line.set_xdata([x, x])
                self.cursor_line.set_visible(True)
            self.canvas.draw_idle()
        else:
            self.peakid_hide()
            if self.cursor_line is not None:
                self.cursor_line.set_visible(False)
                self.canvas.draw_idle()
            self.cursor_var.set("Cursor Position: Wavenumber = --")

    def on_canvas_click(self, event):
        if event.inaxes == self.ax:
            if self.normalization_mode_active and event.button == 1:
                x_click = event.xdata
                try:
                    window_span = float(self.ent_norm_span.get().strip())
                except ValueError:
                    window_span = 10.0
                    self.ent_norm_span.delete(0, tk.END)
                    self.ent_norm_span.insert(0, "10")
                data_keys = [k for k in self.active_datasets.keys()
                             if not k.startswith("__fit_") and not k.startswith("__ref_")]
                will_normalize = False
                for key in data_keys:
                    angles = self.active_datasets[key]['angles']
                    intensities = self.active_datasets[key]['intensities']
                    mask = (angles >= x_click - window_span) & (angles <= x_click + window_span)
                    if np.any(mask):
                        global_max = np.max(intensities)
                        local_peak_max = np.max(intensities[mask])
                        if local_peak_max > 0 and local_peak_max >= (0.05 * global_max):
                            will_normalize = True
                            break
                if will_normalize:
                    self.save_to_history()
                normalized_any = False
                for key in data_keys:
                    angles = self.active_datasets[key]['angles']
                    intensities = self.active_datasets[key]['intensities']
                    mask = (angles >= x_click - window_span) & (angles <= x_click + window_span)
                    if np.any(mask):
                        global_max = np.max(intensities)
                        local_peak_max = np.max(intensities[mask])
                        if local_peak_max > 0 and local_peak_max >= (0.05 * global_max):
                            self.active_datasets[key]['intensities'] = intensities / local_peak_max
                            normalized_any = True
                if normalized_any:
                    self.clear_fitted_artists()
                    self.replot_and_refresh_canvas()
                    self.status_var.set(f"Spectra normalized to band near {x_click:.1f} cm⁻¹.")
                self.normalization_mode_active = False
                self.btn_normalize_toggle.config(text="⚖️ Normalize to Peak")
                return

            elif self.fitting_mode_active and event.button == 3:
                self.save_to_history()
                x_guess = event.xdata
                self.peak_guesses.append(x_guess)
                guess_line = self.ax.axvline(x_guess, color='#d63384', linestyle=':', linewidth=1.5)
                self.guess_lines_artists.append(guess_line)
                self.canvas.draw_idle()

    def apply_shift(self):
        """Linearly shifts the FTIR-shift axis to calibrate a zero-offset."""
        if not self.active_datasets:
            messagebox.showwarning("No Data", "No active spectra to calibrate.")
            return
        try:
            shift_val = float(self.ent_shift_val.get().strip())
        except ValueError:
            messagebox.showerror("Invalid Value", "Please enter a valid numeric shift (cm⁻¹).")
            return
        if shift_val == 0.0:
            return
        self.save_to_history()
        self.clear_fitted_artists()
        data_keys = [k for k in self.active_datasets.keys() if not k.startswith("__fit_") and not k.startswith("__ref_")]
        for key in data_keys:
            self.active_datasets[key]['angles'] = self.active_datasets[key]['angles'] + shift_val
        self._peakid_peak_cache.clear()
        self.replot_and_refresh_canvas()
        self.status_var.set(f"Applied a rigid FTIR-shift calibration of {shift_val} cm⁻¹.")

    def replot_and_refresh_canvas(self):
        """Full refresh: redraw the plot and rebuild the sidebar panels."""
        self.redraw_plot()
        self.refresh_checkbox_targets_panel()
        self.refresh_adjust_targets()

    def redraw_plot(self):
        """Redraws only the plot from current data + visibility, leaving the
        sidebar layer panel untouched (so its scroll position is preserved)."""
        self.ax.clear()
        self.configure_axis_labels()
        self.cursor_line = None
        self._peakid_annot = None
        self._peakid_last = None
        self.fitted_curves_artists = []
        self.guess_lines_artists = []
        self.line_map = {}
        for file_path, data in self.active_datasets.items():
            if file_path.startswith("__fit_overall_composite"):
                line, = self.ax.plot(data['angles'], data['intensities'], color='#000000', linestyle='-', linewidth=2.0, label=data['label'])
                self.fitted_curves_artists.append(line)
            elif file_path.startswith("__fit_"):
                line, = self.ax.plot(data['angles'], data['intensities'], linestyle='--', linewidth=1.2, label=data['label'])
                self.fitted_curves_artists.append(line)
            elif file_path.startswith("__ref_"):
                line, = self.ax.plot(data['angles'], data['intensities'], linestyle='-.', linewidth=1.5, alpha=0.8, label=data['label'])
                self.line_map[file_path] = line
            else:
                # Honor the layer checkbox: unchecked spectra are hidden.
                var = self.target_checkbox_vars.get(file_path)
                if var is not None and not var.get():
                    continue
                line, = self.ax.plot(data['angles'], data['intensities'], label=data['label'], linewidth=1.2)
                self.line_map[file_path] = line
        for g_x in self.peak_guesses:
            guess_line = self.ax.axvline(g_x, color='#d63384', linestyle=':', linewidth=1.5)
            self.guess_lines_artists.append(guess_line)
        handles, _labels = self.ax.get_legend_handles_labels()
        if handles:
            self.ax.legend(loc="upper right", frameon=True, fontsize=8)
        self.ax.relim(); self.ax.autoscale_view()
        # FTIR convention: wavenumber decreases left-to-right.
        lo, hi = sorted(self.ax.get_xlim())
        self.ax.set_xlim(hi, lo)
        self.canvas.draw()

    def run_peak_optimization(self):
        if not self.peak_guesses:
            messagebox.showwarning("Missing Inputs", "Right-click on the plot to specify band center guesses first.")
            return
        keys_to_fit = [k for k, v in self.target_checkbox_vars.items() if v.get() and k in self.active_datasets]
        if not keys_to_fit:
            messagebox.showwarning("Selection Missing", "Please select at least one spectrum to fit.")
            return
        self.save_to_history()
        for line in self.fitted_curves_artists:
            try: line.remove()
            except Exception: pass
        self.fitted_curves_artists.clear()
        for k in list(self.active_datasets.keys()):
            if k.startswith("__fit_"): del self.active_datasets[k]
        for row in self.result_table.get_children(): self.result_table.delete(row)

        fit_errors = []
        for key in keys_to_fit:
            x_data = self.active_datasets[key]['angles']
            y_data = self.active_datasets[key]['intensities']
            label_base = self.active_datasets[key]['label']
            p0 = []; bounds_min = []; bounds_max = []
            max_y = max(float(np.max(y_data)), 1e-6) if len(y_data) else 1.0
            amp_upper = max(max_y * 2.0, 1e-3)
            for g_x in self.peak_guesses:
                idx = np.argmin(np.abs(x_data - g_x))
                amp_guess = min(max(float(y_data[idx]), 1e-6), amp_upper * 0.99)
                # FTIR bands are typically a few to tens of cm-1 wide
                p0.extend([amp_guess, g_x, 10.0])
                bounds_min.extend([0.0, g_x - 25.0, 0.5])
                bounds_max.extend([amp_upper, g_x + 25.0, 200.0])
            try:
                p_opt, _ = curve_fit(multi_gaussian_composite, x_data, y_data, p0=p0, bounds=(bounds_min, bounds_max))
                y_fit_total = multi_gaussian_composite(x_data, *p_opt)
                total_fit_line, = self.ax.plot(x_data, y_fit_total, linestyle='-', linewidth=2.2, label=f"{label_base} Fit Total")
                self.fitted_curves_artists.append(total_fit_line)
                peak_counter = 1
                for i in range(0, len(p_opt), 3):
                    amp, cent, wid = p_opt[i], p_opt[i+1], p_opt[i+2]
                    y_peak = gaussian_profile(x_data, amp, cent, wid)
                    pk_line, = self.ax.plot(x_data, y_peak, linestyle='--', linewidth=1.2, label=f"{label_base} Pk {peak_counter}")
                    self.fitted_curves_artists.append(pk_line)
                    fwhm = 2.0 * np.sqrt(np.log(2)) * wid
                    self.result_table.insert("", "end", values=(label_base, f"Peak {peak_counter}", f"{cent:.2f}", f"{amp:.1f}", f"{fwhm:.2f}"))
                    self.active_datasets[f"__fit_peak_{peak_counter}_{key}"] = {'angles': x_data, 'intensities': y_peak, 'label': f"{label_base} Pk {peak_counter} Fit"}
                    peak_counter += 1
                self.active_datasets[f"__fit_overall_composite_{key}"] = {'angles': x_data, 'intensities': y_fit_total, 'label': f"{label_base} Overall Fit"}
            except Exception as e:
                fit_errors.append(f"{label_base}: {e}")
        self.ax.legend(loc="upper right", frameon=True, fontsize=8)
        self.refresh_checkbox_targets_panel()
        self.canvas.draw()
        if fit_errors: messagebox.showerror("Fitting Errors Encountered", "\n".join(fit_errors))

    def select_and_plot_files(self):
        files = filedialog.askopenfilenames(
            title="Select FTIR Data Files",
            filetypes=[("FTIR Datasets", ("*.jdx", "*.dx", "*.jcm", "*.csv", "*.txt", "*.dat", "*.asc")),
                       ("JCAMP-DX", ("*.jdx", "*.dx", "*.jcm")),
                       ("Text / CSV / RRUFF", ("*.csv", "*.txt", "*.dat", "*.asc")),
                       ("All Files", "*.*")]
        )
        if not files: return
        loaded_count = 0; error_logs = []
        pending = []
        for file_path in files:
            try:
                spectra = load_raman_data(file_path)
            except Exception as e:
                error_logs.append(f"{os.path.basename(file_path)}: {str(e)}")
                continue
            for i, spec in enumerate(spectra):
                key = f"{file_path}::{i}"
                if key in self.active_datasets:
                    continue
                pending.append((key, spec))
        if pending:
            self.save_to_history()
            for key, spec in pending:
                self.active_datasets[key] = {'angles': spec['x'], 'intensities': spec['y'], 'label': spec['label']}
                loaded_count += 1
        if loaded_count > 0:
            self.replot_and_refresh_canvas()
            raw_keys = [k for k in self.active_datasets.keys() if not k.startswith("__fit_")]
            self.status_var.set(f"Active spectra loaded: {len(raw_keys)}")
        if error_logs: messagebox.showwarning("Import Errors", "\n".join(error_logs))

    def export_active_data_to_csv(self):
        if not self.active_datasets: return
        out_dir = filedialog.askdirectory(title="Select Output Folder")
        if not out_dir: return
        success_count = 0
        for path_key, data in self.active_datasets.items():
            try:
                raw_name = data.get('label', path_key)
                b_name = "".join(c if (c.isalnum() or c in "-.") else "_" for c in raw_name).strip("_")
                if not b_name:
                    b_name = "spectrum"
                out_path = os.path.join(out_dir, f"ftir_{b_name}.csv")
                header = "Wavenumber (cm-1),Absorbance\n"
                with open(out_path, "w", encoding="utf-8") as fo:
                    fo.write(header)
                    for xv, yv in zip(data['angles'], data['intensities']):
                        fo.write(f"{xv:.6f},{yv:.4f}\n")
                success_count += 1
            except Exception as e:
                print(f"Exception saving file: {e}")
        messagebox.showinfo("Export Complete", f"Successfully saved {success_count} spectra.")

    # ---------- RRUFF reference database ----------
    def _read_reference_xy(self, hit):
        """Returns (x, y, label) for a search/match hit, from the .h5 library
        (lazy read of the group) or a two-column file, as appropriate."""
        if hit.get('group') is not None and self.rruff_lib:
            with h5py.File(self.rruff_lib['path'], 'r') as f:
                g = f['spectra'][hit['group']]
                x = np.array(g['x'][:], dtype=float)
                y = np.array(g['y'][:], dtype=float)
            label = f"RRUFF: {hit['name']}" + (f" ({hit['id']})" if hit['id'] else "")
            return x, y, label
        with open(hit['path'], 'r', encoding='utf-8', errors='ignore') as f:
            x, y, label = _parse_two_column_text(f.read(), hit['name'])
        if not label.startswith("RRUFF"):
            label = f"RRUFF: {hit['name']}" + (f" ({hit['id']})" if hit['id'] else "")
        return x, y, label

    def _add_reference(self, x, y, label, key, rruff_name=None, rruff_id=None, rruff_url_=None):
        """Scales a reference to the current data maximum and stores it."""
        data_keys = [k for k in self.active_datasets.keys()
                     if not k.startswith("__fit_") and not k.startswith("__ref_")
                     and len(self.active_datasets[k]['intensities']) > 0]
        if data_keys and len(y) > 0 and np.max(y) > 0:
            max_scale = max(np.max(self.active_datasets[k]['intensities']) for k in data_keys)
            if max_scale > 0:
                y = (y / np.max(y)) * max_scale
        self.active_datasets[key] = {'angles': x, 'intensities': y, 'label': label,
                                     'rruff_name': rruff_name, 'rruff_id': rruff_id,
                                     'rruff_url': rruff_url_}

    # ---------- Unified reference-database panel hooks ----------
    def _db_libs(self):
        return self.spec_libs

    def _db_remove_lib(self, idx):
        self._lib_remove(idx)

    def _db_save_libs(self):
        self._lib_save_config()

    def _db_handle_online_only_match(self, sources, exp_peaks, tolerance):
        if any(s['kind'] == 'online' for s in sources):
            self.nist_match_by_peaks()
            return True
        return False

    def _db_overlay_match_hit(self, hit, added):
        if hit['kind'] == 'lib':
            x, y = self._lib_read_xy(hit)
            label, url = self._lib_label(hit), hit.get('url')
        else:
            x, y, label = self._read_reference_xy(hit)
            url = None
        if len(x) == 0:
            return False
        self._add_reference(
            x, y, label,
            f"__ref_match_{hit['tag']}_{hit.get('id')}_{added}",
            rruff_name=hit['name'], rruff_id=hit.get('id'), rruff_url_=url,
        )
        return True

    def db_source_list(self):
        """[{key, label, kind, count, entries}] for every loaded source."""
        out = []
        if self.rruff_lib:
            out.append({'key': 'rruff-lib', 'label': 'RRUFF library', 'kind': 'rruff',
                        'count': len(self.rruff_lib['entries']),
                        'entries': self.rruff_lib['entries']})
        for i, lib in enumerate(self.spec_libs):
            src = (lib['entries'][0].get('source') if lib['entries'] else '') or 'Library'
            lib_key = 'lib:' + os.path.abspath(lib['path'])
            out.append({'key': lib_key, 'label': f"{src} — {lib['name']}", 'kind': 'lib',
                        'count': len(lib['entries']), 'entries': lib['entries'], 'lib_index': i})
        if self.nist_mode_var.get() == 'online':
            out.append({'key': 'nist-online', 'label': 'NIST (online)', 'kind': 'online',
                        'count': 0, 'entries': None})
        return out

    def db_run_search(self):
        query = self.ent_db_query.get().strip()
        self.db_results_list.delete(0, tk.END)
        self.db_hits = []
        sources = self.db_enabled_sources()
        if not sources:
            messagebox.showinfo("No Sources",
                                "Enable a source, or add an .h5 library under Manage sources.")
            return
        q = query.lower()

        for s in sources:
            if s['kind'] == 'online':
                continue                      # handled asynchronously below
            for e in s['entries']:
                if q and q not in self._db_haystack(s['kind'], e):
                    continue
                self.db_hits.append({'kind': s['kind'], 'tag': self._db_tag(s['kind'], e),
                                     'rec': e})
                if len(self.db_hits) >= 400:
                    break
            if len(self.db_hits) >= 400:
                break

        self._db_render_hits()

        online = [s for s in sources if s['kind'] == 'online']
        if online and query:
            self.db_update_status("NIST: searching …")
            field = self.combo_nist_field.get() or "auto"
            try:
                cap = max(1, int(float(self.ent_nist_cap.get().strip())))
            except ValueError:
                cap = 25

            def worker():
                try:
                    hits = nist_search(query, field=field, limit=cap)
                except Exception:                            # noqa: BLE001
                    hits = []
                self.root.after(0, lambda: self._db_append_online(hits))

            threading.Thread(target=worker, daemon=True).start()

    def _db_append_online(self, hits):
        self.nist_hits = list(hits)
        for h in hits:
            self.db_hits.append({'kind': 'online', 'tag': 'NIST', 'rec': h})
        self._db_render_hits()

    def db_overlay_selected(self):
        h = self._db_selected()
        if not h:
            self.db_update_status("Select a search result first.")
            return
        rec, kind = h['rec'], h['kind']
        if kind == 'lib':
            hit = dict(rec)
            hit.setdefault('lib_path', rec.get('lib_path'))
            try:
                x, y = self._lib_read_xy(hit)
                label, url = self._lib_label(hit), hit.get('url')
            except Exception as e:                           # noqa: BLE001
                self.db_update_status(f"Could not read that reference — {e}")
                return
            self.save_to_history()
            self._add_reference(x, y, label, f"__ref_lib_{rec.get('id')}",
                                rruff_name=rec.get('name'), rruff_id=rec.get('id'), rruff_url_=url)
            self.replot_and_refresh_canvas()
            self.db_update_status(f"Overlaid {rec.get('name')}.")
            return
        if kind == 'online':
            self.nist_hits = [rec]
            self.db_results_list.selection_clear(0, tk.END)
            self._db_overlay_online(rec)
            return
        # RRUFF library entry or folder file
        try:
            x, y, label = self._read_reference_xy(rec)
        except Exception as e:                               # noqa: BLE001
            self.db_update_status(f"Could not read that reference — {e}")
            return
        self.save_to_history()
        self._add_reference(x, y, label, f"__ref_rruff_{rec.get('name')}_{rec.get('id')}",
                            rruff_name=rec.get('name'), rruff_id=rec.get('id'))
        self.replot_and_refresh_canvas()
        self.db_update_status(f"Overlaid {rec.get('name')}.")

    def _db_overlay_online(self, rec):
        self.db_update_status(f"NIST: downloading {rec['id']} …")

        def worker():
            try:
                x, y, _hdr = nist_fetch_ir(rec['id'], rec.get('index', 0))
                meta = {'url': rec.get('url') or nist_species_url(rec['id'])}
                err = None
            except Exception as e:                           # noqa: BLE001
                x = y = meta = None
                err = e

            def done():
                if err is not None:
                    self.db_update_status(f"NIST: could not fetch — {err}")
                    return
                name = rec.get('name') or meta.get('name')
                self.save_to_history()
                self._add_reference(x, y, f"NIST: {name} ({rec['id']})",
                                    f"__ref_nist_{rec['id']}",
                                    rruff_name=name, rruff_id=rec['id'],
                                    rruff_url_=meta.get('url'))
                self.replot_and_refresh_canvas()
                self.db_update_status(f"Overlaid {name}.")
            self.root.after(0, done)

        threading.Thread(target=worker, daemon=True).start()

    # ---------- Reference libraries (.h5, multi-library) ----------

    def db_add_libraries(self):
        """Add one or more .h5 reference libraries, whatever schema they use.

        Every file is sniffed and handed to the loader that understands it, so a
        COD, ROD, Open Specy, flat or RRUFF library all arrive through one door.
        """
        paths = filedialog.askopenfilenames(
            title="Add reference .h5 librar(ies) — ROD, Open Specy, COD, RRUFF or flat",
            filetypes=[("Reference library", ("*.h5", "*.hdf5")), ("All Files", "*.*")])
        if not paths:
            return
        added, rruff_loaded, problems = 0, 0, []
        for path in paths:
            base = os.path.basename(path)
            kind = sniff_library_kind(path)
            if kind == 'rruff':
                try:
                    self.rruff_lib = load_rruff_h5_library(path)
                    rruff_loaded += 1
                except Exception as e:
                    problems.append('%s: %s' % (base, e))
            elif kind in ('library', 'flat'):
                try:
                    if self._lib_load_path(path, active=True):
                        added += 1
                    else:
                        problems.append('%s: could not be added' % base)
                except Exception as e:
                    problems.append('%s: %s' % (base, e))
            else:
                problems.append('%s: not one of our libraries (no /spectra group '
                                'and no peaks_all/offsets)' % base)
        if added:
            self._lib_save_config()
        self.db_refresh()
        if problems:
            messagebox.showerror(
                "Library Error",
                "Loaded %d librar(ies).\n\nProblems:\n  %s"
                % (added + rruff_loaded, '\n  '.join(problems)))

    def _lib_load_path(self, path, active=True):
        if any(os.path.abspath(l['path']) == os.path.abspath(path) for l in self.spec_libs):
            self.lib_status_var.set(f"Already loaded: {os.path.basename(path)}")
            return False
        try:
            lib = load_speclib_h5(path)
        except Exception as e:
            messagebox.showerror("Library Error",
                                 f"Could not open library:\n{os.path.basename(path)}\n{e}")
            return False
        for e in lib['entries']:
            e['lib_path'] = path
        self.spec_libs.append({'name': os.path.basename(path), 'path': path,
                               'entries': lib['entries'], 'active': bool(active),
                               'var': tk.BooleanVar(value=bool(active))})
        lib_key = 'lib:' + os.path.abspath(path)
        if not active:
            self.db_disabled.add(lib_key)
        else:
            self.db_disabled.discard(lib_key)
        return True

    def _lib_remove(self, idx):
        if 0 <= idx < len(self.spec_libs):
            removed = self.spec_libs.pop(idx)
            self.db_disabled.discard('lib:' + os.path.abspath(removed['path']))
            self._lib_save_config()
            self._lib_refresh_panel()
            self._lib_update_status()

    def _lib_refresh_panel(self):
        """The unified panel owns the source list now, so defer to it."""
        self.db_refresh()

    def _lib_save_config(self):
        try:
            with open(self.lib_cfg_path, "w", encoding="utf-8") as fh:
                json.dump([{'path': l['path'], 'active': l['active']}
                           for l in self.spec_libs], fh, indent=2)
        except Exception:
            pass

    def _lib_load_config(self):
        if os.path.exists(self.lib_cfg_path):
            try:
                with open(self.lib_cfg_path, "r", encoding="utf-8") as fh:
                    saved = json.load(fh)
            except Exception:
                saved = []
            for item in saved or []:
                p = item.get('path')
                if p and os.path.exists(p):
                    self._lib_load_path(p, active=item.get('active', True))
        self._lib_refresh_panel()
        self._lib_update_status()

    def _lib_update_status(self):
        """Superseded by db_update_status, which counts every source."""
        self.db_update_status()

    @staticmethod
    def _lib_label(e):
        src = e.get('source') or 'Library'
        return f"{src}: {e.get('name','')}" + (f" ({e['id']})" if e.get('id') else "")

    def _lib_read_xy(self, hit):
        if hit.get('lib_path') and hit.get('group') is not None:
            try:
                with h5py.File(hit['lib_path'], 'r') as f:
                    if 'spectra' in f and hit['group'] in f['spectra']:
                        g = f['spectra'][hit['group']]
                        if 'x' in g and 'y' in g:
                            x = np.array(g['x'][:], dtype=float)
                            y = np.array(g['y'][:], dtype=float)
                            return x, y
            except Exception:
                pass
        # Flat or peaks-only library: synthesize Gaussian profile from stored bands
        return synthesize_spectral_profile(hit.get('peaks'), hit.get('intensities'))

    # ---------- NIST WebBook (online, on demand) ----------

    @staticmethod
    def _nist_label(hit):
        return f"NIST: {hit['name']} (#{hit.get('index', 0)})"

    def _nist_stop_scan(self):
        self._nist_scan_cancel = True
        self.nist_status_var.set("NIST: stopping …")

    def _nist_set_scanning(self, scanning):
        if scanning:
            self.btn_nist_match.config(text="⏹ Stop scanning", command=self._nist_stop_scan)
        else:
            self.btn_nist_match.config(text="🎯 Match NIST Search Hits",
                                       command=self.nist_match_by_peaks)

    def nist_match_by_peaks(self):
        """Bounded online match: only the spectra currently listed are fetched.

        Matching all of NIST live is not on -- it would mean downloading the
        whole compilation. So the search results *are* the candidate set: run a
        search first, then rank what it returned.
        """
        if not self.peak_guesses:
            messagebox.showinfo(
                "Mark Peaks First",
                "Turn on '🎯 Peak Selection', then right-click on the plot to mark the "
                "bands you want to match.")
            return
        if not self.nist_hits:
            messagebox.showinfo(
                "Search First",
                "NIST matching ranks the spectra your search returned, because "
                "scanning all of NIST would mean downloading the entire "
                "compilation.\n\nSearch by name, formula or CAS first — then match. "
                "Downloads are cached, so re-running is instant.")
            return
        try:
            tolerance = float(self.ent_lib_match_tol.get().strip())
        except (ValueError, AttributeError):
            tolerance = 12.0
        exp_peaks = list(self.peak_guesses)
        hits = list(self.nist_hits)
        n = len(hits)
        self._nist_scan_cancel = False
        self._nist_set_scanning(True)

        def worker():
            scored, failed = [], 0
            for i, hit in enumerate(hits, 1):
                if self._nist_scan_cancel:
                    break
                try:
                    x, y, _ = nist_fetch_ir(hit['id'], hit.get('index', 0))
                    ref_peaks = detect_reference_peaks(x, y)
                    score, avg, matched = peak_match_score(ref_peaks, exp_peaks, tolerance)
                    if matched > 0:
                        scored.append({'score': score, 'avg': avg, 'matched': matched,
                                       'name': hit['name'], 'id': hit['id'],
                                       'source': 'NIST', 'index': hit.get('index', 0),
                                       'detail': (hit.get('detail') or '')[:60],
                                       'group': None, 'lib_path': None,
                                       'url': hit.get('url') or nist_species_url(hit['id'])})
                except Exception:                        # noqa: BLE001
                    failed += 1
                if i % 3 == 0 or i == n:
                    self.root.after(0, lambda i=i: self.nist_status_var.set(
                        f"NIST: scanned {i}/{n} …"))
            scored.sort(key=lambda t: (-t['score'], t['avg']))
            stopped = self._nist_scan_cancel

            def done():
                self._nist_set_scanning(False)
                self._nist_scan_cancel = False
                note = " (stopped early)" if stopped else ""
                if failed:
                    note += f", {failed} unavailable"
                self.nist_status_var.set(
                    f"NIST: {len(scored)} of {n} scanned matched{note}.")
                self._show_match_results(
                    scored[:100], len(exp_peaks), tolerance, title="NIST WebBook",
                    status_var=self.nist_status_var,
                    reader=lambda h: nist_fetch_ir(h['id'], h.get('index', 0))[:2],
                    labeler=self._nist_label)
            self.root.after(0, done)

        threading.Thread(target=worker, daemon=True).start()

    # ---------- Shared match-results window ----------

    def _show_match_results(self, scored, n_exp, tolerance, title, status_var,
                            reader, labeler):
        """Ranked candidate window, shared by the library and NIST matchers.

        `reader(hit) -> (x, y)` and `labeler(hit) -> str` are what differ
        between the two sources; everything else is identical.
        """
        if not scored:
            status_var.set(f"{title}: nothing matched the marked bands.")
            messagebox.showinfo("No Matches",
                                f"No {title} reference had bands near your marked "
                                f"peaks.\nTry a larger match tolerance or different peaks.")
            return

        pop = tk.Toplevel(self.root)
        pop.title(f"{title} — Candidate Ranking")
        pop.geometry("760x360")
        pop.transient(self.root)
        pop.grab_set()
        ttk.Label(pop, text=f"Ranked by alignment with your {n_exp} marked band(s) "
                            f"(±{tolerance:g} cm⁻¹). Double-click a row to open its page.",
                  font=("Helvetica", 9, "bold")).pack(pady=6, padx=8, anchor="w")

        frame = ttk.Frame(pop)
        frame.pack(fill="both", expand=True, padx=8, pady=4)
        scroll = ttk.Scrollbar(frame)
        scroll.pack(side="right", fill="y")
        tree = ttk.Treeview(frame, columns=("Score", "Name", "ID", "Detail", "Matched"),
                            show="headings", yscrollcommand=scroll.set, height=10,
                            selectmode="extended")
        for col, head, width, anchor in (
                ("Score", "Match Score", 95, "center"),
                ("Name", "Name", 210, "w"),
                ("ID", "ID", 95, "center"),
                ("Detail", "Collection / Detail", 240, "w"),
                ("Matched", "Bands Matched", 105, "center")):
            tree.heading(col, text=head)
            tree.column(col, width=width, anchor=anchor)
        tree.pack(fill="both", expand=True)
        scroll.config(command=tree.yview)

        row_map = {}
        for rec in scored:
            iid = tree.insert("", "end", values=(f"{rec['score']:.0f}%", rec['name'],
                                                 rec['id'], rec.get('detail', ''),
                                                 f"{rec['matched']}/{n_exp}"))
            row_map[iid] = rec

        def open_pages(event=None):
            opened = 0
            for iid in tree.selection():
                rec = row_map.get(iid)
                if rec and rec.get('url'):
                    webbrowser.open_new_tab(rec['url'])
                    opened += 1
            if opened == 0:
                messagebox.showinfo("Nothing Selected", "Select a row, then open its page.")
        tree.bind("<Double-1>", open_pages)

        def overlay_chosen():
            sel = tree.selection()
            if not sel:
                return
            pop.destroy()
            self.save_to_history()
            added = 0
            for iid in sel:
                hit = row_map[iid]
                try:
                    x, y = reader(hit)
                    if len(x) == 0:
                        continue
                except Exception:
                    continue
                self._add_reference(x, y, labeler(hit),
                                    f"__ref_match_{hit['source']}_{hit['id']}_{added}",
                                    rruff_name=hit['name'], rruff_id=hit['id'],
                                    rruff_url_=hit.get('url'))
                added += 1
            if added:
                self.replot_and_refresh_canvas()
                status_var.set(f"{title}: overlaid {added} matched reference(s).")

        btn_row = ttk.Frame(pop)
        btn_row.pack(pady=8)
        ttk.Button(btn_row, text="🔗 Open Page(s)", command=open_pages).pack(side="left", padx=4)
        ttk.Button(btn_row, text="➕ Overlay Selected Match(es)",
                   command=overlay_chosen).pack(side="left", padx=4)

    # ---------- SDBS (external lookup) ----------

    def sdbs_lookup(self):
        """Opens the SDBS search page in the user's browser.

        No scraping and no automated download: SDBS's terms prohibit automated
        retrieval and impose a daily access limit, so the user drives it.
        """
        query = self.ent_sdbs_query.get().strip()
        if not query:
            query = self.ent_nist_query.get().strip() or self.ent_lib_query.get().strip()

        webbrowser.open_new_tab(SDBS_SEARCH_URL)
        if query:
            self.root.clipboard_clear()
            self.root.clipboard_append(query)
            messagebox.showinfo(
                "SDBS Opened",
                f"SDBS search page opened in your browser.\n\n"
                f"'{query}' has been copied to your clipboard — paste it into the "
                f"compound name field.\n\n"
                f"SDBS does not permit automated downloads, so save the FT-IR "
                f"spectrum yourself (JCAMP-DX), then bring it in with 📂 Load Spectra.")
        else:
            messagebox.showinfo(
                "SDBS Opened",
                "SDBS search page opened in your browser. Search by compound name, "
                "formula, CAS number or SDBS number.\n\n"
                "Save the FT-IR spectrum as JCAMP-DX, then bring it in with "
                "📂 Load Spectra.")

    def clear_canvas(self):
        if self.active_datasets:
            self.save_to_history()
        self.active_datasets.clear(); self.clear_fitted_artists(); self.cursor_line = None
        self._peakid_annot = None; self._peakid_last = None
        self.ax.clear(); self.configure_axis_labels(); self.refresh_checkbox_targets_panel(); self.canvas.draw()
        self.fitting_mode_active = False; self.normalization_mode_active = False
        self.adjust_mode = None; self.adjust_armed = False; self.line_map = {}
        self.btn_adjust_offset.config(text="➕ Offset"); self.btn_adjust_scale.config(text="✖ Scale")
        self.refresh_adjust_targets()
        self.btn_fit_toggle.config(text="🎯 Peak Selection: OFF"); self.btn_normalize_toggle.config(text="⚖️ Normalize to Peak"); self.btn_run_fit.config(state="disabled")
        self.status_var.set("Active spectra loaded: 0"); self.cursor_var.set("Cursor Position: Wavenumber = --")


def main():
    """Entry point for the console script; also used by direct execution."""
    root = tk.Tk()
    FTIRPlotterGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
