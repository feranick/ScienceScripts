import os
import csv
import re
import sys
import json
import sqlite3
import urllib.request
import urllib.error
import warnings
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import xml.etree.ElementTree as ET
import numpy as np
import threading
import webbrowser

# Embed Matplotlib into Tkinter
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from scipy.optimize import curve_fit

try:
    from sciencescripts._math import (
        broaden_peaks,
        detect_reference_peaks as _detect_reference_peaks,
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
    )
    from sciencescripts._h5lib import (
        H5_AVAILABLE,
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
        broaden_peaks,
        detect_reference_peaks as _detect_reference_peaks,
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
    )
    from sciencescripts._h5lib import (
        H5_AVAILABLE,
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

# Conditional Imports to ensure app stability if packages are absent on launch.
# pymatgen alone powers pattern simulation (Materials Project AND live COD);
# mp_api is only needed for the Materials Project online search.
try:
    from pymatgen.analysis.diffraction.xrd import XRDCalculator
    from pymatgen.core import Structure
    PYMATGEN_AVAILABLE = True
except ImportError:
    PYMATGEN_AVAILABLE = False

try:
    from mp_api.client import MPRester
    MP_LIBRARIES_AVAILABLE = PYMATGEN_AVAILABLE
except ImportError:
    MP_LIBRARIES_AVAILABLE = False

if H5_AVAILABLE:
    import h5py

# ==========================================
# GLOBAL CONFIGURATIONS & CONSTANTS
# ==========================================
VERSION_TAG = "v2026.07.29.2"
KEY_FILE_NAME = os.path.join(os.path.expanduser("~"), ".xrd_plotter_mp_api_key.txt")
_LEGACY_KEY_FILE = "mp_api_key.txt"

# RRUFF powder reference library (patterns calculated for Cu radiation, i.e. the
# same CuKa convention used for Materials Project simulated patterns).
SYNTH_MIN, SYNTH_MAX, SYNTH_STEP, SYNTH_SIGMA = 5.0, 90.0, 0.02, 0.10
_REF_DATA_ROW = re.compile(r'^\d+\.\d+(?:\s+-?\d+){3,4}$')


# ==========================================
# MATHEMATICAL FUNCTION CODES
# ==========================================

def calculate_crystallographic_match_score(theoretical_angles, experimental_guesses, tolerance=0.18):
    """
    Computes a mathematical Figure of Merit (FOM) matching score based on proximity
    between database reflections and user-marked experimental peak coordinates.
    """
    if not experimental_guesses or len(theoretical_angles) == 0:
        return 0.0, 0.0
    score, avg, _matched = peak_match_score(theoretical_angles, experimental_guesses, tolerance)
    return score, avg


# ==========================================
# RRUFF POWDER REFERENCE DATABASE (added alongside Materials Project)
# ==========================================

def detect_reference_peaks(x, y, max_peaks=60, min_prominence=0.02, distance=2):
    """Detects prominent 2-theta band positions in a continuous pattern."""
    return _detect_reference_peaks(x, y, max_peaks=max_peaks,
                                   min_prominence=min_prominence, distance=distance)


# ---- Peak identification on hover: per-app display settings ----------------
PEAKID_UNIT = "°"
PEAKID_AXIS = "2θ"
PEAKID_WORD = "reflection"
PEAKID_FMT = ".2f"
PEAKID_DEF_TOL = 0.2
PEAKID_SNAP_MIN = 0.2
PEAKID_NAME_CAP = 200          # above this, show counts but no names
PEAKID_TOP_SHOW = 6
PEAKID_MAX_POSITIONS = 40_000_000


def _synth_profile(tth, inten, xmin=SYNTH_MIN, xmax=SYNTH_MAX, step=SYNTH_STEP, sigma=SYNTH_SIGMA):
    return broaden_peaks(tth, inten, xmin=xmin, xmax=xmax, step=step, sigma=sigma)


def parse_rruff_powder(text):
    """Parses any RRUFF powder collection -> (x, y, peaks_or_None, meta).
    XY profile -> continuous x,y (peaks None); DIF / refinement_data /
    refinement_output_data -> 2-theta peak list + a synthesized display profile."""
    meta = {}
    lines = text.splitlines()
    for raw in lines:
        line = raw.strip()
        m = re.match(r'#+\s*([A-Za-z ]+)\s*=\s*(.*)', line)
        if m:
            meta[m.group(1).strip().upper()] = m.group(2).strip()
        mw = re.search(r'X-?RAY WAVELENGTH\s*(?:#\d+\s*)?[:=]?\s*([\d.]+)', line, re.IGNORECASE)
        if mw:
            meta.setdefault('WAVELENGTH', mw.group(1))
    upper = text.upper()

    def clamp(a):
        return 1.0 <= a <= 170.0

    # DIF: "2-THETA INTENSITY D-SPACING H K L"
    if 'INTENSITY' in upper and re.search(r'2-?\s*THETA', upper):
        start = 0
        for i, raw in enumerate(lines):
            if re.search(r'2-?\s*THETA', raw, re.IGNORECASE) and re.search(r'INTENSITY', raw, re.IGNORECASE):
                start = i + 1; break
        tth, inten = [], []
        for raw in lines[start:]:
            s = raw.strip()
            if not s or set(s) <= set('='):
                if tth:
                    break
                continue
            parts = s.split()
            try:
                a = float(parts[0]); b = float(parts[1])
            except (ValueError, IndexError):
                if tth:
                    break
                continue
            if clamp(a):
                tth.append(a); inten.append(b)
        if tth:
            x, y = _synth_profile(tth, inten)
            return x, y, np.array(tth), meta

    # refinement_output_data (REFINE program listing)
    if 'PROGRAM REFINE' in upper or ('OBSERVED' in upper and 'CALCULATED' in upper):
        tth = []
        for raw in lines:
            parts = raw.split()
            if len(parts) < 6:
                continue
            try:
                a = float(parts[0])
            except ValueError:
                continue
            if clamp(a):
                tth.append(a)
        if tth:
            x, y = _synth_profile(tth, [100.0] * len(tth))
            return x, y, np.array(tth), meta

    # refinement_data ("2theta h k l [wave#]")
    ref_rows = [l.strip() for l in lines if _REF_DATA_ROW.match(l.strip())]
    if len(ref_rows) >= 3:
        tth = [float(r.split()[0]) for r in ref_rows if clamp(float(r.split()[0]))]
        if tth:
            x, y = _synth_profile(tth, [100.0] * len(tth))
            return x, y, np.array(tth), meta

    # XY continuous two-column
    xs, ys = [], []
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith('#'):
            continue
        for sep in (',', '\t', ';'):
            if sep in s:
                parts = s.split(sep); break
        else:
            parts = s.split()
        if len(parts) < 2:
            continue
        try:
            xv = float(parts[0]); yv = float(parts[1])
        except ValueError:
            continue
        xs.append(xv); ys.append(yv)
    return np.array(xs), np.array(ys), None, meta


def rruff_meta_from_filename(fname):
    stem = os.path.splitext(os.path.basename(fname))[0]
    parts = stem.split('__')
    name = parts[0] if parts else stem
    rid = ''
    for p in parts[1:]:
        mm = re.match(r'(R\d{5,7})', p)
        if mm:
            rid = mm.group(1); break
    return name, rid


def load_rruff_powder_h5_library(path):
    """Reads a consolidated RRUFF powder library .h5 (from build_rruff_powder_library.py).
    Returns {'path', 'entries': [{group, name, id, url, peaks, intensities}], 'damaged'}."""
    return load_rruff_library(path, include_quality=False)


# ==========================================
# CRYSTALLOGRAPHY OPEN DATABASE (COD) SUPPORT
# ==========================================
# Three ways to bring COD reference patterns into the app:
#   1. A baked .h5 library built by build_cod_powder_library.py  (fully offline).
#   2. Live search of a local Profex COD SQLite index (cod-*.db3), then fetch
#      the selected CIF from COD and simulate its pattern with pymatgen.
#   3. Direct CIF id fetch + simulation.
# The .h5 uses the same schema as the RRUFF library, so overlays (x/y datasets)
# and peak-matching (peaks attr) both work with real reflection intensities.

COD_CIF_URL = "https://www.crystallography.net/cod/{cid}.cif"
COD_PAGE_URL = "https://www.crystallography.net/cod/{cid}.html"
COD_UA = ("Mozilla/5.0 (compatible; XRD-Toolkit-COD/1.0; "
          "+https://www.crystallography.net/)")


def cod_url(cod_id):
    """Public COD page for an entry id."""
    if cod_id in (None, "", "\\N"):
        return None
    return COD_PAGE_URL.format(cid=cod_id)


def load_cod_powder_h5_library(path):
    """Read a COD powder .h5 built by build_cod_powder_library.py (group-per-entry or flat)."""
    return load_generic_library(
        path,
        default_source='COD',
        id_attrs=('cod_id', 'id'),
        url_for=cod_url,
        extra_fields=(('sg', 'sg'),),
    )


def cod_fetch_cif(cod_id, timeout=30, retries=3, ua=COD_UA):
    """Download CIF text for a COD id from crystallography.net."""
    url = COD_CIF_URL.format(cid=cod_id)
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": ua})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="ignore")
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
            last = e
    raise RuntimeError(f"Could not fetch COD {cod_id}: {last}")


def _cod_structure_from_cif(cif_text):
    """Parse a CIF string tolerantly and quietly. Many COD entries are
    disordered / partially occupied; the default parser rejects them
    (occupancy > tolerance). A generous occupancy tolerance salvages most,
    and warnings are suppressed so they don't flood the console."""
    from pymatgen.io.cif import CifParser
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            parser = CifParser.from_str(cif_text, occupancy_tolerance=100.0, site_tolerance=1e-4)
        except AttributeError:  # older pymatgen
            parser = CifParser.from_string(cif_text, occupancy_tolerance=100.0)
        structures = parser.parse_structures(primitive=False)
    if not structures:
        raise ValueError("no parseable structure in CIF")
    return structures[0]


def cod_pattern_from_cif(cif_text, wavelength="CuKa", xmin=5.0, xmax=90.0,
                         step=SYNTH_STEP, sigma=SYNTH_SIGMA):
    """CIF text -> (x, y, peaks): a broadened profile plus reflection 2-theta list."""
    if not PYMATGEN_AVAILABLE:
        raise ImportError("Live COD simulation needs pymatgen (pip install pymatgen).")
    structure = _cod_structure_from_cif(cif_text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = XRDCalculator(wavelength=wavelength)
        pat = calc.get_pattern(structure, two_theta_range=(xmin, xmax))
    px = np.asarray(pat.x, dtype=float)
    py = np.asarray(pat.y, dtype=float)
    x, y = _synth_profile(px, py, xmin=xmin, xmax=xmax, step=step, sigma=sigma)
    return x, y, px


def cod_db3_search(db3_path, query, limit=500):
    """Search a Profex COD SQLite index. Returns candidate rows (dicts).
    Matches the query across mineral / chemical / common names and formula."""
    if not os.path.exists(db3_path):
        raise FileNotFoundError(db3_path)
    con = sqlite3.connect(db3_path)
    con.row_factory = sqlite3.Row
    q = (query or "").strip()
    cols = ("file, sg, sgNumber, formula, calcformula, mineral, "
            "chemname, commonname, Z")
    if q:
        like = f"%{q}%"
        sql = (f"SELECT {cols} FROM data WHERE mineral LIKE ? OR chemname LIKE ? "
               f"OR commonname LIKE ? OR formula LIKE ? OR calcformula LIKE ? "
               f"ORDER BY file LIMIT ?")
        rows = con.execute(sql, (like, like, like, like, like, limit)).fetchall()
    else:
        rows = con.execute(f"SELECT {cols} FROM data ORDER BY file LIMIT ?",
                           (limit,)).fetchall()
    con.close()

    def dispname(r):
        for k in ("mineral", "commonname", "chemname"):
            v = r[k]
            if v and str(v) not in ("\\N", ""):
                return str(v)
        f = r["calcformula"] or r["formula"]
        return (str(f).replace("-", " ").strip() if f else f"COD {r['file']}")

    out = []
    for r in rows:
        out.append({
            'source': 'db3',
            'file': r['file'],
            'id': str(r['file']),
            'name': dispname(r),
            'formula': (str(r['calcformula'] or r['formula'] or '')
                        .replace('-', ' ').strip()),
            'sg': str(r['sg'] or ''),
            'url': cod_url(r['file']),
        })
    return out


# ==========================================
# PARSING ENGINE CORE LOGIC
# ==========================================

def load_xrd_data(file_path):
    """Parses custom instrument-tagged XRD CSV, simple tabular CSV, or native XML XRDML files."""
    ext = os.path.splitext(file_path)[1].lower()
    filename = os.path.basename(file_path)
    sample_id = os.path.splitext(filename)[0]
    
    if ext == '.csv':
        skiprows = 0
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
        except Exception as e:
            raise IOError(f"Error reading CSV structure headers: {e}")

        for idx, line in enumerate(lines):
            if 'Sample identification' in line:
                parts = line.split(',')
                if len(parts) > 1 and parts[1].strip():
                    sample_id = parts[1].strip()
            if '[Scan points]' in line:
                skiprows = idx + 1
                break

        try:
            rows = [r for r in csv.reader(lines[skiprows:]) if any(c.strip() for c in r)]
            if not rows:
                raise ValueError("No tabular rows found in CSV file.")

            first = [c.strip() for c in rows[0]]
            is_header = False
            if len(first) >= 2:
                try:
                    float(first[0])
                    float(first[1])
                except ValueError:
                    is_header = True

            ang_idx, int_idx = 0, 1
            data_rows = rows[1:] if is_header else rows
            if is_header:
                angle_cols = [i for i, c in enumerate(first)
                              if 'angle' in c.lower() or '2theta' in c.lower() or '2θ' in c.lower()]
                inten_cols = [i for i, c in enumerate(first)
                              if 'intensity' in c.lower() or 'count' in c.lower()]
                if angle_cols and inten_cols:
                    ang_idx, int_idx = angle_cols[0], inten_cols[0]
                elif len(first) < 2:
                    raise ValueError("Missing required distinct Angle and Intensity coordinate streams.")

            angles, intensities = [], []
            for row in data_rows:
                if len(row) <= max(ang_idx, int_idx):
                    continue
                try:
                    a = float(row[ang_idx].strip())
                    iv = float(row[int_idx].strip())
                except ValueError:
                    continue
                angles.append(a)
                intensities.append(iv)
            if not angles:
                raise ValueError("Missing required distinct Angle and Intensity coordinate streams.")
            return np.asarray(angles, dtype=float), np.asarray(intensities, dtype=float), sample_id
        except Exception as e:
            raise ValueError(f"Parsing index exception inside CSV array: {e}")

    elif ext == '.xrdml':
        try:
            tree = ET.parse(file_path)
            root = tree.getroot()
            ns = {'x': root.tag[1:root.tag.index('}')]} if root.tag.startswith('{') else {}
            def _find(el, path):
                return el.find(path, ns) if ns else el.find(path.replace('x:', ''))

            s_id = _find(root, './/x:sample/x:id')
            if s_id is not None and s_id.text:
                sample_id = s_id.text
                
            counts_el = _find(root, './/x:counts')
            if counts_el is None or not counts_el.text:
                raise ValueError("No intensity counts data blocks located.")
            counts = [float(c) for c in counts_el.text.split()]
            
            pos_el = _find(root, './/x:positions[@axis="2Theta"]')
            if pos_el is None:
                raise ValueError("No 2Theta scanning positions found.")
                
            list_pos = _find(pos_el, 'x:listPosition')
            if list_pos is not None and list_pos.text:
                angles = [float(a) for a in list_pos.text.split()]
            else:
                start_el = _find(pos_el, 'x:startPosition')
                end_el = _find(pos_el, 'x:endPosition')
                if start_el is not None and end_el is not None:
                    start_val, end_val = float(start_el.text), float(end_el.text)
                    angles = np.linspace(start_val, end_val, len(counts))
                else:
                    raise ValueError("Unable to determine coordinate limits bounds.")
            
            if len(angles) != len(counts):
                raise ValueError(f"Position/count length mismatch: {len(angles)} vs {len(counts)}.")
            return np.array(angles), np.array(counts), sample_id
        except Exception as e:
            raise ValueError(f"XML Tree processing exception: {e}")
    else:
        raise ValueError(f"Unsupported file extension: {ext}")


# ==========================================
# GUI & EMBEDDED PLOTTING INTERFACE
# ==========================================

class XRDPlotterGUI(BaseSpectroscopyPlotterGUI):
    PEAKID_UNIT = PEAKID_UNIT
    PEAKID_AXIS = PEAKID_AXIS
    PEAKID_WORD = PEAKID_WORD
    PEAKID_FMT = PEAKID_FMT
    PEAKID_DEF_TOL = PEAKID_DEF_TOL
    PEAKID_SNAP_MIN = PEAKID_SNAP_MIN
    PEAKID_NAME_CAP = PEAKID_NAME_CAP
    PEAKID_TOP_SHOW = PEAKID_TOP_SHOW
    PEAKID_MAX_POSITIONS = PEAKID_MAX_POSITIONS
    PEAKID_DETECT_DIST = 2
    DB_TOL_UNIT = "° 2θ"
    DB_COUNT_NOUN = "patterns"
    DB_SKIP_KINDS = ("online", "db3")

    def __init__(self, root):
        self.root = root
        self.root.title("Advanced XRD Peak Analysis Toolkit")
        self.root.geometry("1050x780")
        self.root.minsize(850, 600)
        
        style = ttk.Style()
        style.theme_use('clam')
        
        # In-memory arrays session states initialization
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
        self.rruff_lib = None
        self.rruff_search_hits = []
        # COD (Crystallography Open Database) sources
        self.cod_libs = []             # list of loaded .h5 libraries (multi, toggleable)
        self.cod_db3_path = None       # loaded Profex db3 search index
        self.cod_source = None         # 'h5' (libraries) or 'db3' (online) — active mode
        self.cod_search_hits = []
        self.cod_cfg_path = os.path.join(os.path.expanduser("~"), ".xrd_plotter_cod_libraries.json")
        self._legacy_cod_cfg_path = "cod_libraries.json"
        self.guess_lines_artists = []
        self.fitted_curves_artists = []
        self.target_checkbox_vars = {} 
        self.history_stack = []
        
        self.fitting_mode_active = False
        self.normalization_mode_active = False
        self.cursor_line = None  
        
        # --- Left Sidebar Panel Layout (scrollable) ---
        # The sidebar hosts many panels (tools, Materials Project, COD, RRUFF,
        # layers). Wrap it in a Canvas + Scrollbar so it scrolls when the window
        # is shorter than the controls, instead of clipping the bottom items.
        sidebar_container = ttk.Frame(root)
        sidebar_container.pack(side="left", fill="y", padx=5, pady=5)
        sidebar_canvas = tk.Canvas(sidebar_container, borderwidth=0, highlightthickness=0, width=300)
        sidebar_vscroll = ttk.Scrollbar(sidebar_container, orient="vertical", command=sidebar_canvas.yview)
        sidebar_canvas.configure(yscrollcommand=sidebar_vscroll.set)
        sidebar_vscroll.pack(side="right", fill="y")
        sidebar_canvas.pack(side="left", fill="both", expand=True)

        sidebar_frame = ttk.Frame(sidebar_canvas, padding=12, relief="flat")
        _sb_window = sidebar_canvas.create_window((0, 0), window=sidebar_frame, anchor="nw")

        def _sb_on_frame_config(event):
            sidebar_canvas.configure(scrollregion=sidebar_canvas.bbox("all"))
        sidebar_frame.bind("<Configure>", _sb_on_frame_config)

        def _sb_on_canvas_config(event):
            sidebar_canvas.itemconfigure(_sb_window, width=event.width)
        sidebar_canvas.bind("<Configure>", _sb_on_canvas_config)

        def _sb_on_mousewheel(event):
            if event.num == 4:
                sidebar_canvas.yview_scroll(-1, "units")
            elif event.num == 5:
                sidebar_canvas.yview_scroll(1, "units")
            else:
                sidebar_canvas.yview_scroll(int(-1 * (event.delta / 120)) or (-1 if event.delta > 0 else 1), "units")

        def _sb_bind_wheel(_):
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                sidebar_canvas.bind_all(seq, _sb_on_mousewheel)

        def _sb_unbind_wheel(_):
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                sidebar_canvas.unbind_all(seq)
        # Only capture the wheel while the pointer is over the sidebar, so it
        # doesn't interfere with the plot area.
        sidebar_container.bind("<Enter>", _sb_bind_wheel)
        sidebar_container.bind("<Leave>", _sb_unbind_wheel)

        ttk.Label(sidebar_frame, text="🔬 XRD Data Analyzer", font=("Helvetica", 12, "bold")).pack(side="top", anchor="w", pady=(0, 10))
        
        ttk.Button(sidebar_frame, text="📁 Select File(s)", command=self.select_and_plot_files).pack(side="top", fill="x", pady=3)
        ttk.Button(sidebar_frame, text="✂️ Crop to View", command=self.crop_to_current_view).pack(side="top", fill="x", pady=3)
        ttk.Button(sidebar_frame, text="✨ Subtract Background", command=self.subtract_background_profile).pack(side="top", fill="x", pady=3)
        ttk.Button(sidebar_frame, text="🧪 Subtract Reference Scan", command=self.open_blank_subtraction_dialog).pack(side="top", fill="x", pady=3)
        
        # Savitzky-Golay Signal Noise Smoothing Layout Row
        smooth_row = ttk.Frame(sidebar_frame)
        smooth_row.pack(side="top", fill="x", pady=3)
        
        ttk.Button(smooth_row, text="🍃 Smooth Noise", command=self.smooth_active_profiles).pack(side="left", fill="x", expand=True)
        ttk.Label(smooth_row, text="Win:", font=("Helvetica", 9)).pack(side="left", padx=(4, 1))
        self.ent_smooth_win = ttk.Entry(smooth_row, width=4)
        self.ent_smooth_win.insert(0, "11")
        self.ent_smooth_win.pack(side="left", padx=1)
        
        # Rigid 2-Theta Zero-Offset Calibration Interface row
        shift_row = ttk.Frame(sidebar_frame)
        shift_row.pack(side="top", fill="x", pady=3)
        
        ttk.Button(shift_row, text="📐 Shift 2θ", command=self.apply_two_theta_shift).pack(side="left", fill="x", expand=True)
        ttk.Label(shift_row, text="Δ:", font=("Helvetica", 9)).pack(side="left", padx=(4, 1))
        self.ent_shift_val = ttk.Entry(shift_row, width=5)
        self.ent_shift_val.insert(0, "0.0")
        self.ent_shift_val.pack(side="left", padx=1)
        ttk.Label(shift_row, text="°", font=("Helvetica", 9)).pack(side="left", padx=(1, 2))
        
        # Inline Horizontal Configuration Row for Normalization and variable window field bounds
        norm_row = ttk.Frame(sidebar_frame)
        norm_row.pack(side="top", fill="x", pady=3)
        
        self.btn_normalize_toggle = ttk.Button(norm_row, text="⚖️ Normalize to Peak", command=self.toggle_normalization_mode)
        self.btn_normalize_toggle.pack(side="left", fill="x", expand=True)
        
        ttk.Label(norm_row, text="±", font=("Helvetica", 10)).pack(side="left", padx=(5, 1))
        self.ent_norm_span = ttk.Entry(norm_row, width=5)
        self.ent_norm_span.insert(0, "0.3")
        self.ent_norm_span.pack(side="left", padx=1)
        ttk.Label(norm_row, text="°", font=("Helvetica", 10)).pack(side="left", padx=(1, 2))
        
        self.btn_fit_toggle = ttk.Button(sidebar_frame, text="🎯 Peak Selection: OFF", command=self.toggle_fitting_mode)
        self.btn_fit_toggle.pack(side="top", fill="x", pady=3)
        
        self.btn_run_fit = ttk.Button(sidebar_frame, text="⚡ Fit", command=self.run_peak_optimization, state="disabled")
        self.btn_run_fit.pack(side="top", fill="x", pady=3)
        
        ttk.Button(sidebar_frame, text="📥 Export to CSV", command=self.export_active_data_to_csv).pack(side="top", fill="x", pady=3)
        ttk.Button(sidebar_frame, text="🗑️ Clear Canvas", command=self.clear_canvas).pack(side="top", fill="x", pady=3)
        self.btn_undo = ttk.Button(sidebar_frame, text="↩️ Undo Last Action", command=self.undo_last_action, state="disabled")
        self.btn_undo.pack(side="top", fill="x", pady=3)
        
        ttk.Separator(sidebar_frame, orient="horizontal").pack(side="top", fill="x", pady=10)
        
        # Status Active Profiles Badge
        self.status_var = tk.StringVar(value="Active profiles loaded: 0")
        lbl_status = ttk.Label(sidebar_frame, textvariable=self.status_var, font=("Helvetica", 9, "bold"), background="#cff4fc", foreground="#055160", relief="solid", borderwidth=1, padding=6, anchor="center")
        lbl_status.pack(side="top", fill="x", pady=2)
        
        # --- Materials Genome API Search Control Panel ---
        # --- Unified Reference Databases panel -------------------------------
        # One search box over every enabled source: the RRUFF powder folder /
        # .h5 library, any number of baked COD .h5 libraries, and -- when their
        # online modes are on -- the COD db3 index and the Materials Project.
        # Results merge into one list with a source tag, and Match ranks across
        # all enabled offline sources in a single pass.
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
        self.ent_db_match_tol.insert(0, "0.2")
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

        # One entry point for every schema. Two schema-specific buttons meant a
        # COD library opened through the RRUFF one was rejected as "not a RRUFF
        # powder library", which reads like a broken file rather than a wrong door.
        ttk.Button(mf, text="📚 Add .h5 librar(ies)…",
                   command=self.db_add_libraries).pack(fill="x", pady=2)
        ttk.Label(mf, text="COD, ROD, Open Specy, RRUFF or flat — detected automatically",
                  font=("Helvetica", 7), foreground="#6c757d", wraplength=240,
                  justify="left").pack(anchor="w")

        ttk.Separator(mf, orient="horizontal").pack(fill="x", pady=4)
        ttk.Button(mf, text="🗂️ Search COD online (needs a db3 index)…",
                   command=self.cod_open).pack(fill="x", pady=2)
        ttk.Button(mf, text="🎯 Match COD db3 Search Hits",
                   command=self._cod_match_db3_hits).pack(fill="x", pady=2)

        ttk.Separator(mf, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(mf, text="Materials Project (online)", font=("Helvetica", 8, "bold")).pack(anchor="w")
        key_header_frame = ttk.Frame(mf)
        key_header_frame.pack(fill="x", pady=(0, 2))
        ttk.Label(key_header_frame, text="API Key:", font=("Helvetica", 8, "bold")).pack(side="left", anchor="w")
        lbl_hyperlink = ttk.Label(key_header_frame, text="Get Key ↗", foreground="#0d6efd",
                                  cursor="hand2", font=("Helvetica", 8, "underline"))
        lbl_hyperlink.pack(side="right", anchor="e")
        lbl_hyperlink.bind("<Button-1>", lambda e: webbrowser.open_new("https://next-gen.materialsproject.org/api"))
        key_entry_row = ttk.Frame(mf)
        key_entry_row.pack(fill="x", pady=(0, 4))
        self.ent_api_key = ttk.Entry(key_entry_row, show="*")
        self.ent_api_key.pack(side="left", fill="x", expand=True)
        ttk.Button(key_entry_row, text="💾", width=3, command=self.save_api_key_locally).pack(side="right", padx=(3, 0))
        mp_mode_row = ttk.Frame(mf)
        mp_mode_row.pack(fill="x", pady=2)
        self.mp_mode_var = tk.StringVar(value="off")
        ttk.Radiobutton(mp_mode_row, text="Off", value="off", variable=self.mp_mode_var,
                        command=self.db_refresh).pack(side="left")
        ttk.Radiobutton(mp_mode_row, text="Include in search", value="online", variable=self.mp_mode_var,
                        command=self.db_refresh).pack(side="left", padx=(6, 0))
        ttk.Button(mf, text="🎯 MP Search/Match by Peaks",
                   command=lambda: self.execute_database_search(mode="peaks")).pack(fill="x", pady=2)

        # Aliases so the retained per-source code keeps working against the
        # shared widgets of the unified panel.
        self.ent_formula = self.ent_db_query
        self.ent_rruff_query = self.ent_db_query
        self.ent_cod_query = self.ent_db_query
        self.ent_rruff_tol = self.ent_db_match_tol
        self.ent_cod_match_tol = self.ent_db_match_tol
        self.ent_cod_tol = self.ent_db_match_tol
        self.rruff_status_var = self.db_status_var
        self.cod_status_var = self.db_status_var
        self.rruff_results_list = self.db_results_list
        self.cod_results_list = self.db_results_list
        self.rruff_search_hits = []
        self.cod_search_hits = []
        self.db_hits = []
        self.db_disabled = set()
        self.cod_libs_frame = self.db_sources_frame
        self.panel_fit_targets = ttk.LabelFrame(sidebar_frame, text=" 📋 Plotted Canvas Layers ", padding=(8, 6))
        self.panel_fit_targets.pack(side="top", fill="x", pady=8, expand=True)
        self.lbl_no_targets = ttk.Label(self.panel_fit_targets, text="No Scans Loaded", font=("Helvetica", 9, "italic"), foreground="#888888")
        self.lbl_no_targets.pack(side="top", anchor="w", padx=4)
        
        # Version tag pinned to the absolute sidebar bottom
        lbl_version = ttk.Label(sidebar_frame, text=VERSION_TAG, font=("Helvetica", 8), foreground="#888888")
        lbl_version.pack(side="bottom", pady=2)
        
        # --- Main Viewport Container Panel (Right side) ---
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

        self.cursor_var = tk.StringVar(value="Cursor Position: 2θ = --")
        ttk.Label(self.plot_frame, textvariable=self.cursor_var, font=("Consolas", 10, "bold"), background="#e9ecef", relief="solid", borderwidth=1, padding=5).pack(side="bottom", fill="x", pady=(4, 0))

        # --- Bottom Results Dashboard ---
        self.table_frame = ttk.LabelFrame(self.main_container, text=" 📊 Peak Optimization Results Dashboard ", padding=5)
        self.main_container.add(self.table_frame, weight=1)
        
        self.result_table = ttk.Treeview(self.table_frame, columns=("Dataset", "Peak", "Center", "Amplitude", "FWHM"), show="headings", height=5)
        self.result_table.heading("Dataset", text="Dataset / Sample")
        self.result_table.heading("Peak", text="Peak Identity Index")
        self.result_table.heading("Center", text="Center position (2θ°)")
        self.result_table.heading("Amplitude", text="Peak Amplitude (counts)")
        self.result_table.heading("FWHM", text="FWHM Line Width (deg)")
        
        self.result_table.column("Dataset", width=160, anchor="w")
        self.result_table.column("Peak", width=110, anchor="center")
        self.result_table.column("Center", width=130, anchor="center")
        self.result_table.column("Amplitude", width=130, anchor="center")
        self.result_table.column("FWHM", width=130, anchor="center")
        self.result_table.pack(fill="both", expand=True)

        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        self.canvas.mpl_connect('button_press_event', self.on_canvas_click)

        self.load_api_key_on_launch()
        self._cod_load_config()   # re-load any remembered COD libraries
        self.db_refresh()          # initial paint of the unified source list

    def configure_axis_labels(self):
        self.ax.set_xlabel(r"2$\theta$ Angle (degrees)", fontsize=10, fontweight='bold')
        self.ax.set_ylabel("Intensity (Normalized or Counts)", fontsize=10, fontweight='bold')
        self.ax.set_title("XRD Diffraction Pattern Analysis", fontsize=11, fontweight='bold', pad=8)
        self.ax.grid(True, linestyle="--", alpha=0.5)

    def save_to_history(self):
        """Generates a deep state matrix cache to enable instantaneous layout rollbacks."""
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
        """Pops the last layout footprint snapshot off the history array stack and restores the UI state."""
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

    def load_api_key_on_launch(self):
        for candidate in (KEY_FILE_NAME, _LEGACY_KEY_FILE):
            if os.path.exists(candidate):
                try:
                    with open(candidate, "r", encoding="utf-8") as f:
                        cached_key = f.read().strip()
                        if cached_key:
                            self.ent_api_key.insert(0, cached_key)
                            return
                except Exception:
                    pass
        if os.environ.get("MP_API_KEY"):
            self.ent_api_key.insert(0, os.environ.get("MP_API_KEY"))

    def save_api_key_locally(self):
        key_to_save = self.ent_api_key.get().strip()
        if not key_to_save:
            messagebox.showwarning("Empty String", "Please type or paste a valid API key string value before saving.")
            return
        try:
            with open(KEY_FILE_NAME, "w", encoding="utf-8") as f:
                f.write(key_to_save)
            messagebox.showinfo("Success", "Materials Project API key saved locally!")
        except Exception as e:
            messagebox.showerror("IO Fault", f"Could not write configuration token: {e}")

    def refresh_checkbox_targets_panel(self):
        """Itemizes ALL loaded data, mathematical fit, and literature curves with target checkboxes and deletion gates."""
        for child in self.panel_fit_targets.winfo_children():
            child.destroy()
            
        if not self.active_datasets:
            self.lbl_no_targets = ttk.Label(self.panel_fit_targets, text="No Scans Loaded", font=("Helvetica", 9, "italic"), foreground="#888888")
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
                cb = ttk.Checkbutton(row_frame, text=data['label'], variable=self.target_checkbox_vars[key])
                cb.pack(side="left", anchor="w")
            else:
                url = None
                if key.startswith("__ref_"):
                    url = data.get('rruff_url')
                    if not url and key.startswith("__ref_rruff_"):
                        url = rruff_url(data.get('rruff_name'), data.get('rruff_id'))
                    elif not url and key.startswith("__ref_cod_"):
                        url = cod_url(data.get('rruff_id'))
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
            self.cursor_var.set(f"Cursor Position: 2θ = {x:.4f}°")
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
            self.cursor_var.set("Cursor Position: 2θ = --")

    def on_canvas_click(self, event):
        if event.inaxes == self.ax:
            if self.normalization_mode_active and event.button == 1:
                x_click = event.xdata
                
                try:
                    window_span = float(self.ent_norm_span.get().strip())
                except ValueError:
                    window_span = 0.3  
                    self.ent_norm_span.delete(0, tk.END)
                    self.ent_norm_span.insert(0, "0.3")
                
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
                    self.status_var.set(f"Profiles successfully normalized to peak near 2θ = {x_click:.3f}°.")
                    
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

    def apply_two_theta_shift(self):
        """Linearly shifts the independent 2-Theta coordinates vector array to calibrate zero-offset artifacts."""
        if not self.active_datasets:
            messagebox.showwarning("No Data", "No active profiles found to execute calibration translations.")
            return
            
        try:
            shift_val = float(self.ent_shift_val.get().strip())
        except ValueError:
            messagebox.showerror("Invalid Value", "Please enter a valid numeric calculation factor for the 2θ shift.")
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
        self.status_var.set(f"Applied a rigid 2θ shift calibration correction of {shift_val}°.")

    def replot_and_refresh_canvas(self):
        self.ax.clear()
        self.configure_axis_labels()
        self.cursor_line = None
        self._peakid_annot = None
        self._peakid_last = None
        # ax.clear() detached every artist; rebuild the tracking lists from scratch
        # so they don't accumulate stale references across replots.
        self.fitted_curves_artists = []
        self.guess_lines_artists = []
        
        for file_path, data in self.active_datasets.items():
            if file_path.startswith("__fit_overall_composite"):
                line, = self.ax.plot(data['angles'], data['intensities'], color='#000000', linestyle='-', linewidth=2.0, label=data['label'])
                self.fitted_curves_artists.append(line)
            elif file_path.startswith("__fit_"):
                line, = self.ax.plot(data['angles'], data['intensities'], linestyle='--', linewidth=1.2, label=data['label'])
                self.fitted_curves_artists.append(line)
            elif file_path.startswith("__ref_"):
                self.ax.plot(data['angles'], data['intensities'], linestyle='-.', linewidth=1.5, alpha=0.8, label=data['label'])
            else:
                self.ax.plot(data['angles'], data['intensities'], label=data['label'], linewidth=1.2)
        
        # Redraw the peak-center guess markers so they survive a replot
        # (e.g. after removing a dataset), mirroring the web version's behaviour.
        for g_x in self.peak_guesses:
            guess_line = self.ax.axvline(g_x, color='#d63384', linestyle=':', linewidth=1.5)
            self.guess_lines_artists.append(guess_line)
                
        if self.active_datasets:
            self.ax.legend(loc="upper right", frameon=True, fontsize=8)
        self.ax.relim(); self.ax.autoscale_view(); self.refresh_checkbox_targets_panel(); self.canvas.draw()

    def execute_database_search(self, mode="text"):
        if not MP_LIBRARIES_AVAILABLE:
            messagebox.showinfo("Packages Missing", "To query reference data directly, run this command in your terminal folder:\npip install mp-api pymatgen")
            return
            
        api_key = self.ent_api_key.get().strip()
        formula = self.ent_formula.get().strip()
        
        if not formula:
            messagebox.showwarning("Missing Inputs", "Please specify a crystal target formula / system constraint.")
            return
        if not api_key:
            messagebox.showwarning("Missing Key", "Materials Project queries require an API key.")
            return
        if mode == "peaks" and not self.peak_guesses:
            messagebox.showwarning("No Peak Targets", "Right-click on the canvas map area to designate reference peaks first.")
            return
            
        self.status_var.set("Searching Materials Project...")
        threading.Thread(target=self._bg_search_worker, args=(api_key, formula, mode), daemon=True).start()

    def _bg_search_worker(self, api_key, query_str, mode):
        try:
            query_kwargs = {
                "fields": ["material_id", "structure", "symmetry", "energy_above_hull", "formula_pretty"]
            }
            if "-" in query_str:
                query_kwargs["chemsys"] = query_str
            else:
                query_kwargs["formula"] = query_str
                
            with MPRester(api_key) as mpr:
                docs = mpr.materials.summary.search(**query_kwargs)
                
            compiled_results = []
            calculator = XRDCalculator(wavelength="CuKa")
            
            for doc in docs:
                try:
                    if mode == "peaks":
                        pattern = calculator.get_pattern(doc.structure, two_theta_range=(5, 90))
                        theoretical_peaks = np.array(pattern.x)
                        score, avg_err = calculate_crystallographic_match_score(theoretical_peaks, self.peak_guesses)
                        compiled_results.append((score, avg_err, doc))
                    else:
                        compiled_results.append((0.0, 0.0, doc))
                except Exception:
                    continue
            
            if mode == "peaks":
                compiled_results.sort(key=lambda item: (-item[0], item[1]))
                
            self.root.after(0, self.show_polymorph_selection, compiled_results, mode)
        except Exception as e:
            self.root.after(0, lambda err=str(e): messagebox.showerror("API Connection Error", f"Network handshake fault: {err}"))
            raw_keys = [k for k in self.active_datasets.keys() if not k.startswith("__fit_")]
            self.root.after(0, lambda: self.status_var.set(f"Active profiles loaded: {len(raw_keys)}"))

    def show_polymorph_selection(self, scored_docs, mode="text"):
        if not scored_docs:
            messagebox.showinfo("Empty Registry", "No matching thermodynamic crystal arrays found for that search query.")
            self.refresh_checkbox_targets_panel()
            return
            
        pop = tk.Toplevel(self.root)
        pop.title("Select Structural Polymorph" if mode == "text" else "Search & Match Candidate Ranking")
        pop.geometry("640x280") 
        pop.transient(self.root); pop.grab_set()
        
        lbl_msg = "Select a crystallographic reference entry to simulate:" if mode == "text" else "Crystallographic candidates ranked by experimental peak alignment FOM scores:"
        ttk.Label(pop, text=lbl_msg, font=("Helvetica", 9, "bold")).pack(pady=6)
        
        frame = ttk.Frame(pop)
        frame.pack(fill="both", expand=True, padx=8, pady=4)
        scroll = ttk.Scrollbar(frame)
        scroll.pack(side="right", fill="y")
        
        tree = ttk.Treeview(frame, columns=("Score", "Formula", "ID", "Symmetry", "Stability"), show="headings", yscrollcommand=scroll.set, height=6, selectmode="extended")
        tree.heading("Score", text="Match Score")
        tree.heading("Formula", text="Material / Formula")
        tree.heading("ID", text="Material ID")
        tree.heading("Symmetry", text="Space Group Symbol")
        tree.heading("Stability", text="E Above Hull (eV/atom)")
        
        tree.column("Score", width=95, anchor="center")
        tree.column("Formula", width=120, anchor="center")
        tree.column("ID", width=95, anchor="center")
        tree.column("Symmetry", width=135, anchor="center")
        tree.column("Stability", width=145, anchor="center")
        tree.pack(fill="both", expand=True)
        scroll.config(command=tree.yview)
        
        doc_map = {}
        for item in scored_docs:
            score, avg_err, doc = item
            m_id = str(getattr(doc, 'material_id', 'Unknown'))
            sym = getattr(doc, 'symmetry', None)
            sym_symbol = getattr(sym, 'symbol', 'Unknown') if sym else 'Unknown'
            e_hull = getattr(doc, 'energy_above_hull', 0.0)
            formula = getattr(doc, 'formula_pretty', 'Unknown')
            
            score_string = f"{score:.1f}%" if mode == "peaks" else "N/A"
            
            item_id = tree.insert("", "end", values=(score_string, formula, m_id, sym_symbol, f"{e_hull:.4f}"))
            doc_map[item_id] = doc
            
        def trigger_plot_conversion():
            sel = tree.selection()
            if not sel: return
            pop.destroy()
            self.save_to_history() 
            for item_id in sel:
                target_doc = doc_map[item_id]
                self.simulate_and_add_reference(target_doc)
            
        ttk.Button(pop, text="Plot Theoretical Diffractogram", command=trigger_plot_conversion).pack(pady=8)

    def simulate_and_add_reference(self, doc):
        structure = doc.structure
        mat_id = str(doc.material_id)
        sym_symbol = doc.symmetry.symbol if doc.symmetry else "Unknown"
        formula = doc.formula_pretty if getattr(doc, 'formula_pretty', None) else "Ref"
        
        xmin, xmax = self.ax.get_xlim()
        if xmin >= xmax or xmin < 0:
            xmin, xmax = 5.0, 90.0
        
        calculator = XRDCalculator(wavelength="CuKa")
        pattern = calculator.get_pattern(structure, two_theta_range=(xmin, xmax))
        
        angles_grid = np.linspace(xmin, xmax, 2000)
        intensities_grid = np.zeros_like(angles_grid)
        sigma = 0.12  
        
        for x, y in zip(pattern.x, pattern.y):
            intensities_grid += y * np.exp(-((angles_grid - x) / sigma) ** 2)
            
        if np.max(intensities_grid) > 0:
            max_scale = 100.0
            data_keys = [k for k in self.active_datasets.keys() if not k.startswith("__fit_")]
            if data_keys:
                max_scale = max([np.max(self.active_datasets[k]['intensities']) for k in data_keys])
            intensities_grid = (intensities_grid / np.max(intensities_grid)) * max_scale
            
        label = f"Ref: {formula} ({sym_symbol})"
        key_handle = f"__ref_{mat_id}"
        
        self.active_datasets[key_handle] = {'angles': angles_grid, 'intensities': intensities_grid, 'label': label}
        self.ax.plot(angles_grid, intensities_grid, linestyle='-.', linewidth=1.5, alpha=0.8, label=label)
        self.ax.legend(loc="upper right", frameon=True, fontsize=8)
        self.refresh_checkbox_targets_panel()
        self.canvas.draw()
        
        raw_keys = [k for k in self.active_datasets.keys() if not k.startswith("__fit_")]
        self.status_var.set(f"Active profiles loaded: {len(raw_keys)}")

    def run_peak_optimization(self):
        if not self.peak_guesses:
            messagebox.showwarning("Missing Inputs", "Right-click on the graph canvas to specify peak center guesses first.")
            return
            
        keys_to_fit = [k for k, v in self.target_checkbox_vars.items() if v.get() and k in self.active_datasets]
        if not keys_to_fit:
            messagebox.showwarning("Selection Missing", "Please select at least one check box pattern row to fit.")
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
                p0.extend([amp_guess, g_x, 0.08])
                bounds_min.extend([0.0, g_x - 0.4, 0.005])
                bounds_max.extend([amp_upper, g_x + 0.4, 1.5])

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
                    self.result_table.insert("", "end", values=(label_base, f"Peak {peak_counter}", f"{cent:.4f}°", f"{amp:.1f}", f"{fwhm:.4f}°"))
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
            title="Select XRD Data Files",
            filetypes=[("XRD Datasets", ("*.csv", "*.xrdml")), ("Spreadsheets", "*.csv"), ("XML Readouts", "*.xrdml"), ("All Files", "*.*")]
        )
        if not files: return
        
        loaded_count = 0; error_logs = []
        pending = []
        for file_path in files:
            if file_path in self.active_datasets: continue
            try:
                angles, intensities, label = load_xrd_data(file_path)
                pending.append((file_path, angles, intensities, label))
            except Exception as e:
                error_logs.append(f"{os.path.basename(file_path)}: {str(e)}")
        if pending:
            self.save_to_history()
            for file_path, angles, intensities, label in pending:
                self.active_datasets[file_path] = {'angles': angles, 'intensities': intensities, 'label': label}
                loaded_count += 1
        if loaded_count > 0:
            self.replot_and_refresh_canvas()
            raw_keys = [k for k in self.active_datasets.keys() if not k.startswith("__fit_")]
            self.status_var.set(f"Active profiles loaded: {len(raw_keys)}")
        if error_logs: messagebox.showwarning("Import Errors", "\n".join(error_logs))

    def export_active_data_to_csv(self):
        if not self.active_datasets: return
        out_dir = filedialog.askdirectory(title="Select Output Folder")
        if not out_dir: return 
        success_count = 0
        for path_key, data in self.active_datasets.items():
            try:
                if path_key.startswith("__fit_") or path_key.startswith("__ref_"):
                    # Synthetic curves have no real path; build a safe name from the label.
                    raw_name = data.get('label', path_key)
                    b_name = "".join(c if (c.isalnum() or c in "-.") else "_" for c in raw_name).strip("_")
                    if not b_name:
                        b_name = "curve"
                else:
                    b_name = os.path.splitext(os.path.basename(path_key))[0]
                out_path = os.path.join(out_dir, f"clean_{b_name}.csv")
                with open(out_path, 'w', encoding='utf-8', newline='') as fh:
                    writer = csv.writer(fh)
                    writer.writerow(['Angle', 'Intensity'])
                    for a, inten in zip(data['angles'], data['intensities']):
                        writer.writerow([a, inten])
                success_count += 1
            except Exception as e: print(f"Exception tracking file save: {e}")
        messagebox.showinfo("Export Complete", f"Successfully saved {success_count} data profiles.")

    # ==========================================
    # RRUFF (powder) reference database methods
    # ==========================================
    def _rruff_read_reference(self, hit):
        """Returns (x, y, label) for a hit from the .h5 library or a powder file."""
        if hit.get('group') is not None and self.rruff_lib:
            with h5py.File(self.rruff_lib['path'], 'r') as f:
                g = f['spectra'][hit['group']]
                x = np.array(g['x'][:], dtype=float); y = np.array(g['y'][:], dtype=float)
        else:
            with open(hit['path'], 'r', encoding='utf-8', errors='ignore') as fh:
                x, y, _peaks, _meta = parse_rruff_powder(fh.read())
        label = f"RRUFF: {hit['name']}" + (f" ({hit['id']})" if hit['id'] else "")
        return x, y, label

    def _rruff_add_reference(self, x, y, label, key, name=None, rid=None, url=None):
        data_keys = [k for k in self.active_datasets.keys()
                     if not k.startswith("__fit_") and not k.startswith("__ref_")
                     and len(self.active_datasets[k]['intensities']) > 0]
        if data_keys and len(y) > 0 and np.max(y) > 0:
            max_scale = max(np.max(self.active_datasets[k]['intensities']) for k in data_keys)
            if max_scale > 0:
                y = (y / np.max(y)) * max_scale
        self.active_datasets[key] = {'angles': x, 'intensities': y, 'label': label,
                                     'rruff_name': name, 'rruff_id': rid, 'rruff_url': url}

    # ==========================================
    # Unified Reference Databases panel hooks
    # ==========================================
    def _db_libs(self):
        return self.cod_libs

    def _db_remove_lib(self, idx):
        self._cod_remove_library(idx)

    def _db_save_libs(self):
        self._cod_save_config()

    def _db_handle_online_only_match(self, sources, exp_peaks, tolerance):
        if any(s['kind'] == 'db3' for s in sources):
            self._cod_match_db3_hits()
            return True
        return False

    def _db_overlay_match_hit(self, hit, added):
        if hit['kind'] == 'lib':
            x, y = self._cod_entry_xy(hit)
            src_lbl = hit.get('source') or 'COD'
            label = f"{src_lbl}: {hit['name']} ({hit.get('id')})"
            url = hit.get('url') or (cod_url(hit.get('id')) if src_lbl.upper() == 'COD' else None)
        else:
            x, y, label = self._rruff_read_reference(hit)
            url = None
        if len(x) == 0:
            return False
        self._rruff_add_reference(
            x, y, label,
            f"__ref_match_{hit['tag']}_{hit.get('id')}_{added}",
            name=hit['name'], rid=hit.get('id'), url=url,
        )
        return True

    def db_source_list(self):
        """[{key, label, kind, count, entries}] for every loaded source."""
        out = []
        if self.rruff_lib:
            out.append({'key': 'rruff-lib', 'label': 'RRUFF library', 'kind': 'rruff',
                        'count': len(self.rruff_lib['entries']),
                        'entries': self.rruff_lib['entries']})
        for i, lib in enumerate(self.cod_libs):
            src = (lib['entries'][0].get('source') if lib['entries'] else '') or 'Library'
            lib_key = 'lib:' + os.path.abspath(lib['path'])
            out.append({'key': lib_key, 'label': f"{src} — {lib['name']}", 'kind': 'lib',
                        'count': len(lib['entries']), 'entries': lib['entries'], 'lib_index': i})
        if self.cod_db3_path:
            out.append({'key': 'cod-db3', 'label': f"COD db3 — {os.path.basename(self.cod_db3_path)}",
                        'kind': 'db3', 'count': 0, 'entries': None})
        if self.mp_mode_var.get() == 'online':
            out.append({'key': 'mp-online', 'label': 'Materials Project (online)', 'kind': 'online',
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
                continue                      # handled via Materials Project button
            if s['kind'] == 'db3':
                try:
                    db3_hits = cod_db3_search(self.cod_db3_path, query, limit=max(1, 400 - len(self.db_hits)))
                except Exception as e:
                    self.db_update_status(f"COD db3 search failed: {e}")
                    db3_hits = []
                self.cod_search_hits = db3_hits
                for h in db3_hits:
                    self.db_hits.append({'kind': 'db3', 'tag': 'COD·db3', 'rec': h})
                    if len(self.db_hits) >= 400:
                        break
                if len(self.db_hits) >= 400:
                    break
                continue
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

        # Materials Project search stays on its own button: it needs an API key
        # and returns simulated patterns, so it is not merged into this list.
        if any(s['kind'] == 'online' for s in sources) and query:
            self.db_update_status(
                f"{len(self.db_hits)} offline match(es). For Materials Project, "
                f"use 'MP Search/Match by Peaks' under Manage sources.")

    def db_overlay_selected(self):
        h = self._db_selected()
        if not h:
            self.db_update_status("Select a search result first.")
            return
        rec, kind = h['rec'], h['kind']
        if kind == 'db3':
            self._db_overlay_cod_db3(rec)
            return
        if kind == 'lib':
            hit = dict(rec)
            hit.setdefault('lib_path', rec.get('lib_path'))
            self.cod_search_hits = [hit]
            try:
                x, y = self._cod_entry_xy(hit)
                src_lbl = rec.get('source') or 'COD'
                label = f"{src_lbl}: {rec.get('name')} ({rec.get('id')})"
                url = rec.get('url') or (cod_url(rec.get('id')) if src_lbl.upper() == 'COD' else None)
            except Exception as e:                           # noqa: BLE001
                self.db_update_status(f"Could not read that reference — {e}")
                return
            self.save_to_history()
            self._rruff_add_reference(x, y, label, f"__ref_lib_{rec.get('id')}",
                                name=rec.get('name'), rid=rec.get('id'), url=url)
            self.replot_and_refresh_canvas()
            self.db_update_status(f"Overlaid {rec.get('name')}.")
            return
        # RRUFF library entry or folder file
        try:
            x, y, label = self._rruff_read_reference(rec)
        except Exception as e:                               # noqa: BLE001
            self.db_update_status(f"Could not read that reference — {e}")
            return
        self.save_to_history()
        self._rruff_add_reference(x, y, label, f"__ref_rruff_{rec.get('name')}_{rec.get('id')}",
                            name=rec.get('name'), rid=rec.get('id'), url=rec.get('url'))
        self.replot_and_refresh_canvas()
        self.db_update_status(f"Overlaid {rec.get('name')}.")

    def _db_overlay_cod_db3(self, hit):
        """Fetch CIF + simulate pattern for a COD db3 search hit."""
        if not PYMATGEN_AVAILABLE:
            messagebox.showinfo("pymatgen Required",
                                "Live COD overlays simulate the pattern from the CIF.\n"
                                "Install it with:\n\npip install pymatgen")
            return
        xmin, xmax = self.ax.get_xlim()
        if xmin >= xmax or xmin < 0:
            xmin, xmax = 5.0, 90.0
        self.db_update_status(f"COD db3: fetching + simulating {hit['name']} ({hit['id']}) …")
        self._busy_open("Fetching COD pattern", 1)

        def worker():
            try:
                cif = cod_fetch_cif(hit['id'])
                x, y, _pk = cod_pattern_from_cif(cif, "CuKa", xmin, xmax)
                res = [(0, hit, x, y)]
            except Exception as e:
                res = [(0, hit, None, str(e))]
            self.root.after(0, lambda: (self._busy_close(), self._cod_finish_live_overlay(res)))

        threading.Thread(target=worker, daemon=True).start()

    def _cod_match_db3_hits(self):
        if not self.cod_db3_path:
            messagebox.showinfo("No COD db3 Index",
                                "Load a Profex cod-*.db3 index first via 'Search COD online'.")
            return
        prev_src = self.cod_source
        self.cod_source = 'db3'
        try:
            self.cod_match_by_peaks()
        finally:
            self.cod_source = prev_src

    def cod_open(self):
        """Single COD entry point. Choose the working mode:
          • Browse all of COD via the Profex db3 index, fetching + simulating
            patterns online (needs pymatgen + network); or
          • Load a local baked .h5 library and work fully offline.
        The .h5 upload is offered right here when that mode is chosen."""
        pop = tk.Toplevel(self.root)
        pop.title("Open COD Reference Source")
        pop.geometry("460x250")
        pop.transient(self.root); pop.grab_set()
        ttk.Label(pop, text="How would you like to use the Crystallography Open Database?",
                  font=("Helvetica", 10, "bold"), wraplength=420).pack(padx=14, pady=(14, 8), anchor="w")

        f1 = ttk.Frame(pop, padding=10, relief="groove"); f1.pack(fill="x", padx=12, pady=6)
        ttk.Label(f1, text="🌐  Search all of COD (db3 index) — fetch & simulate patterns online",
                  font=("Helvetica", 9, "bold"), wraplength=410).pack(anchor="w")
        note = "" if PYMATGEN_AVAILABLE else "   (install pymatgen first)"
        ttk.Button(f1, text="Choose db3 index…" + note,
                   command=lambda: (pop.destroy(), self.cod_open_db3())).pack(fill="x", pady=(6, 0))

        f2 = ttk.Frame(pop, padding=10, relief="groove"); f2.pack(fill="x", padx=12, pady=6)
        ttk.Label(f2, text="📚  Use local baked .h5 libraries — fully offline (add as many as you like)",
                  font=("Helvetica", 9, "bold"), wraplength=410).pack(anchor="w")
        ttk.Button(f2, text="Add .h5 library…",
                   command=lambda: (pop.destroy(), self.cod_add_library())).pack(fill="x", pady=(6, 0))

    # ---- multi-library management (remembered across launches) ----
    def db_add_libraries(self):
        """Add one or more .h5 reference libraries, whatever schema they use.

        Replaces the old pair of schema-specific buttons. Each file is sniffed
        and sent to the loader that understands it, so a COD, ROD, Open Specy,
        flat or RRUFF library all arrive through the same door.
        """
        paths = filedialog.askopenfilenames(
            title="Add reference .h5 librar(ies) — COD, ROD, Open Specy, RRUFF or flat",
            filetypes=[("Reference library", ("*.h5", "*.hdf5")), ("All Files", "*.*")])
        if not paths:
            return
        added, rruff_loaded, problems = 0, 0, []
        for path in paths:
            base = os.path.basename(path)
            kind = sniff_library_kind(path)
            if kind == 'rruff':
                try:
                    self.rruff_lib = load_rruff_powder_h5_library(path)
                    self.rruff_status_var.set(
                        "RRUFF library: %d patterns (precomputed peaks). Search or Match."
                        % len(self.rruff_lib['entries']))
                    rruff_loaded += 1
                except Exception as e:
                    problems.append('%s: %s' % (base, e))
            elif kind in ('library', 'flat'):
                try:
                    if self._cod_load_library_path(path, active=True, persist=False):
                        added += 1
                    else:
                        problems.append('%s: could not be added' % base)
                except Exception as e:
                    problems.append('%s: %s' % (base, e))
            else:
                problems.append('%s: not one of our libraries (no /spectra group '
                                'and no peaks_all/offsets)' % base)
        if added:
            self._cod_save_config()
            self._cod_refresh_libs_panel()
            self._cod_update_lib_status()
        self.db_refresh()
        if problems:
            messagebox.showerror(
                "Library Error",
                "Loaded %d librar(ies)%s.\n\nProblems:\n  %s"
                % (added + rruff_loaded,
                   '' if not (added + rruff_loaded) else '',
                   '\n  '.join(problems)))

    def cod_add_library(self):
        """Add one or more baked COD .h5 libraries to the managed list."""
        paths = filedialog.askopenfilenames(
            title="Add COD powder .h5 librar(ies) (from build_cod_powder_library.py)",
            filetypes=[("COD powder library", ("*.h5", "*.hdf5")), ("All Files", "*.*")])
        added = 0
        for path in paths:
            if self._cod_load_library_path(path, active=True, persist=False):
                added += 1
        if added:
            self._cod_save_config()
            self._cod_refresh_libs_panel()
            self._cod_update_lib_status()

    def _cod_load_library_path(self, path, active=True, persist=False):
        """Load an .h5 into the managed list. Returns True on success."""
        if any(os.path.abspath(l['path']) == os.path.abspath(path) for l in self.cod_libs):
            self.cod_status_var.set(f"Already loaded: {os.path.basename(path)}")
            return False
        try:
            lib = load_cod_powder_h5_library(path)
        except Exception as e:
            messagebox.showerror("Library Error", f"Could not open COD library:\n{os.path.basename(path)}\n{e}")
            return False
        for e in lib['entries']:
            e['lib_path'] = path
        self.cod_libs.append({'name': os.path.basename(path), 'path': path,
                              'entries': lib['entries'], 'active': bool(active),
                              'var': tk.BooleanVar(value=bool(active))})
        lib_key = 'lib:' + os.path.abspath(path)
        if not active:
            self.db_disabled.add(lib_key)
        else:
            self.db_disabled.discard(lib_key)
        self.cod_source = 'h5'
        if persist:
            self._cod_save_config()
            self._cod_refresh_libs_panel()
            self._cod_update_lib_status()
        return True

    def _cod_remove_library(self, idx):
        if 0 <= idx < len(self.cod_libs):
            removed = self.cod_libs.pop(idx)
            self.db_disabled.discard('lib:' + os.path.abspath(removed['path']))
            self._cod_save_config()
            self._cod_refresh_libs_panel()
            self._cod_update_lib_status()

    def _cod_update_lib_status(self):
        """Superseded by db_update_status, which counts every source."""
        self.db_update_status()

    def _cod_refresh_libs_panel(self):
        """The unified panel owns the source list now, so defer to it."""
        self.db_refresh()

    def _cod_save_config(self):
        try:
            with open(self.cod_cfg_path, "w", encoding="utf-8") as fh:
                json.dump([{'path': l['path'], 'active': l['active']} for l in self.cod_libs], fh, indent=2)
        except Exception:
            pass

    def _cod_load_config(self):
        """On launch, re-load remembered libraries (skipping any now-missing files)."""
        cfg = self.cod_cfg_path if os.path.exists(self.cod_cfg_path) else self._legacy_cod_cfg_path
        if not os.path.exists(cfg):
            return
        try:
            with open(cfg, "r", encoding="utf-8") as fh:
                saved = json.load(fh)
        except Exception:
            return
        for item in saved:
            p = item.get('path')
            if p and os.path.exists(p):
                self._cod_load_library_path(p, active=item.get('active', True), persist=False)
        self._cod_refresh_libs_panel()
        self._cod_update_lib_status()

    def _cod_entry_xy(self, entry):
        """Return (x, y) broadened profile for a library entry: read the stored
        curve if present (curve libraries), else rebuild it from the stored
        peaks + intensities (peaks-only libraries)."""
        path = entry.get('lib_path')
        grp = entry.get('group')
        if path and grp:
            try:
                with h5py.File(path, 'r') as f:
                    g = f['spectra'][grp]
                    if 'x' in g and 'y' in g:
                        return np.array(g['x'][:], dtype=float), np.array(g['y'][:], dtype=float)
            except Exception:
                pass
        peaks = np.asarray(entry.get('peaks', []), dtype=float)
        inten = np.asarray(entry.get('intensities', []), dtype=float)
        if peaks.size == 0:
            return np.array([]), np.array([])
        if inten.size != peaks.size:
            inten = np.ones_like(peaks)
        return _synth_profile(peaks, inten)

    def cod_open_db3(self):
        """Load a Profex COD SQLite index for live search + on-demand simulation."""
        path = filedialog.askopenfilename(
            title="Load a Profex COD SQLite index (cod-*.db3)",
            filetypes=[("COD SQLite index", ("*.db3", "*.db", "*.sqlite")), ("All Files", "*.*")])
        if not path:
            return
        try:
            con = sqlite3.connect(path)
            n = con.execute("SELECT COUNT(*) FROM data").fetchone()[0]
            con.close()
        except Exception as e:
            messagebox.showerror("db3 Error", f"Not a readable COD index:\n{e}")
            return
        self.cod_db3_path = path
        self.cod_source = 'db3'
        self.db_refresh()
        note = "" if PYMATGEN_AVAILABLE else "  (install pymatgen to overlay live patterns)"
        self.cod_status_var.set(f"COD db3: {n:,} entries. Search, then Overlay to fetch + simulate.{note}")

    def _cod_candidates(self, query=""):
        """Return candidate hit dicts from the active COD source: the union of
        all *active* .h5 libraries, or the db3 index when in online mode."""
        if self.cod_source == 'db3' and self.cod_db3_path:
            return cod_db3_search(self.cod_db3_path, query, limit=500)
        q = (query or "").strip().lower()
        out = []
        for lib in self.cod_libs:
            if not lib.get('active'):
                continue
            for e in lib['entries']:
                hay = f"{e['name']} {e['id']} {e.get('formula','')}".lower()
                if not q or q in hay:
                    rec = dict(e)
                    rec['source'] = 'h5'
                    rec['lib_path'] = lib['path']
                    rec['lib_name'] = lib['name']
                    out.append(rec)
        return out

    def _cod_has_active_libs(self):
        return any(l.get('active') for l in self.cod_libs)

    def _cod_add_overlay(self, x, y, name, cod_id, url, idx):
        label = f"COD: {name} ({cod_id})"
        key = f"__ref_cod_{cod_id}_{idx}"
        self._rruff_add_reference(x, y, label, key, name=name, rid=cod_id, url=url)

    # ---- lightweight progress dialog for network/simulation work ----
    def _busy_open(self, title, total):
        self._busy = tk.Toplevel(self.root)
        self._busy.title(title)
        self._busy.geometry("380x120")
        self._busy.transient(self.root)
        self._busy.resizable(False, False)
        try:
            self._busy.grab_set()
        except Exception:
            pass
        self._busy_lbl = ttk.Label(self._busy, text="Starting…", font=("Helvetica", 9), wraplength=350)
        self._busy_lbl.pack(padx=16, pady=(18, 8), anchor="w")
        self._busy_bar = ttk.Progressbar(self._busy, orient="horizontal", mode="determinate",
                                         maximum=max(1, total), length=348)
        self._busy_bar.pack(padx=16, pady=(0, 12))
        self._busy.update_idletasks()

    def _busy_update(self, done, total, msg):
        if getattr(self, "_busy", None) is None:
            return
        try:
            self._busy_bar['value'] = done
            self._busy_lbl.config(text=msg)
        except Exception:
            pass

    def _busy_close(self):
        b = getattr(self, "_busy", None)
        if b is not None:
            try:
                b.grab_release()
            except Exception:
                pass
            try:
                b.destroy()
            except Exception:
                pass
            self._busy = None

    def _cod_finish_live_overlay(self, results):
        good = [r for r in results if r[2] is not None]
        if good:
            self.save_to_history()
        added = 0
        errors = []
        for idx, hit, x, y in results:
            if x is None:
                errors.append(f"{hit['name']} ({hit['id']}): {y}")
                continue
            self._cod_add_overlay(x, y, hit['name'], hit['id'], hit.get('url'), idx)
            added += 1
        if added:
            self.replot_and_refresh_canvas()
        self.cod_status_var.set(f"COD: overlaid {added} simulated pattern(s)."
                                + (f" {len(errors)} failed." if errors else ""))
        if errors:
            messagebox.showwarning("Some COD Entries Failed", "\n".join(errors[:10]))

    def cod_match_by_peaks(self):
        """Rank COD references by alignment with the marked peaks.
        Offline (.h5): matches against the whole library instantly.
        Online (db3): first run a search to narrow candidates, then this fetches
        those CIFs, simulates them, and ranks — so db3 mode needs no .h5."""
        if not self.peak_guesses:
            messagebox.showinfo("Mark Peaks First",
                                "Turn on '🎯 Peak Selection', right-click on the plot to mark peaks, then Match.")
            return
        try:
            tolerance = float(self.ent_cod_tol.get().strip())
        except ValueError:
            tolerance = 0.2
        exp = list(self.peak_guesses)

        # ---- Offline libraries: match all active-library entries by stored peaks ----
        if self.cod_source != 'db3' and self._cod_has_active_libs():
            candidates = self._cod_candidates(self.ent_cod_query.get())
            if not candidates:
                messagebox.showinfo("No Candidates", "No COD references to match (check the search filter).")
                return
            scored = []
            for hit in candidates:
                peaks = hit.get('peaks')
                if peaks is None or len(peaks) == 0:
                    continue
                score, avg, matched = peak_match_score(peaks, exp, tolerance)
                if matched > 0:
                    rec = dict(hit); rec.update({'score': score, 'avg': avg, 'matched': matched})
                    scored.append(rec)
            scored.sort(key=lambda t: (-t['score'], t['avg']))
            self._show_cod_match_results(scored[:100], len(exp), tolerance)
            return

        # ---- Online db3 mode: fetch + simulate the current search hits ----
        if self.cod_source == 'db3' and self.cod_db3_path:
            if not PYMATGEN_AVAILABLE:
                messagebox.showinfo("pymatgen Required",
                                    "Matching COD online simulates each candidate's pattern.\n\npip install pymatgen")
                return
            hits = list(self.cod_search_hits)
            if not hits:
                messagebox.showinfo("Search First",
                                    "For online (db3) matching, run a search first to narrow the\n"
                                    "candidates. Match then fetches those CIFs and ranks them.\n\n"
                                    "(Load a baked .h5 to match a whole library offline instead.)")
                return
            cap = 60
            hits = hits[:cap]
            total = len(hits)
            self.cod_status_var.set(f"COD: fetching + simulating {total} candidate(s) to match...")
            self._busy_open("Matching COD candidates", total)

            def worker():
                scored = []
                for i, hit in enumerate(hits, 1):
                    self.root.after(0, lambda i=i, hit=hit: self._busy_update(
                        i - 1, total, f"Fetching + simulating {hit['name']} ({hit['id']}) — {i}/{total}"))
                    try:
                        cif = cod_fetch_cif(hit['id'])
                        x, y, peaks = cod_pattern_from_cif(cif, "CuKa", 5, 90)
                        score, avg, matched = peak_match_score(peaks, exp, tolerance)
                        if matched > 0:
                            rec = dict(hit)
                            rec.update({'score': score, 'avg': avg, 'matched': matched,
                                        'x': x, 'y': y, 'peaks': peaks})
                            scored.append(rec)
                    except Exception:
                        pass
                scored.sort(key=lambda t: (-t['score'], t['avg']))
                self.root.after(0, lambda: (self._busy_close(),
                                            self._show_cod_match_results(scored[:100], len(exp), tolerance)))

            threading.Thread(target=worker, daemon=True).start()
            return

        messagebox.showinfo("No COD Source",
                            "Open a COD source first (🗂️ Open COD Source…):\n"
                            "a db3 index for online matching, or a baked .h5 for offline.")

    def _show_cod_match_results(self, scored, n_exp, tolerance):
        if not scored:
            self.cod_status_var.set("COD: no references matched the marked peaks.")
            messagebox.showinfo("No Matches", "No COD reference had reflections near your marked peaks.\nTry a larger tolerance.")
            return
        self.cod_status_var.set(f"COD: {len(scored)} candidate(s) ranked (tol ±{tolerance:g}°).")
        pop = tk.Toplevel(self.root)
        pop.title("COD Powder — Search & Match")
        pop.geometry("680x340")
        pop.transient(self.root); pop.grab_set()
        ttk.Label(pop, text=f"Ranked by alignment of COD reflections with your {n_exp} marked peak(s) "
                            f"(±{tolerance:g}°). Double-click a row to open its COD page.",
                  font=("Helvetica", 9, "bold")).pack(pady=6, padx=8, anchor="w")
        frame = ttk.Frame(pop)
        frame.pack(fill="both", expand=True, padx=8, pady=4)
        scroll = ttk.Scrollbar(frame); scroll.pack(side="right", fill="y")
        tree = ttk.Treeview(frame, columns=("Score", "Name", "Formula", "ID", "Matched"), show="headings",
                            yscrollcommand=scroll.set, height=10, selectmode="extended")
        for c, t, w in (("Score", "Match Score", 90), ("Name", "Name", 210), ("Formula", "Formula", 120),
                        ("ID", "COD ID", 90), ("Matched", "Peaks Matched", 110)):
            tree.heading(c, text=t); tree.column(c, width=w, anchor=("w" if c in ("Name", "Formula") else "center"))
        tree.pack(fill="both", expand=True); scroll.config(command=tree.yview)
        row_map = {}
        for rec in scored:
            iid = tree.insert("", "end", values=(f"{rec['score']:.0f}%", rec['name'], rec.get('formula', ''),
                                                 rec['id'], f"{rec['matched']}/{n_exp}"))
            row_map[iid] = rec

        def open_pages(event=None):
            for iid in tree.selection():
                rec = row_map.get(iid)
                if rec and (rec.get('url') or cod_url(rec.get('id'))):
                    webbrowser.open_new_tab(rec.get('url') or cod_url(rec.get('id')))
        tree.bind("<Double-1>", open_pages)

        def overlay_chosen():
            sel = tree.selection()
            if not sel:
                return
            pop.destroy(); self.save_to_history(); added = 0
            for n, iid in enumerate(sel):
                hit = row_map[iid]
                try:
                    if hit.get('x') is not None:          # online match carries the simulated pattern
                        x = np.asarray(hit['x'], dtype=float)
                        y = np.asarray(hit['y'], dtype=float)
                    else:                                  # offline library match: curve or peaks-only
                        x, y = self._cod_entry_xy(hit)
                    if len(x) == 0:
                        continue
                    self._cod_add_overlay(x, y, hit['name'], hit['id'], hit.get('url'), f"m{n}")
                    added += 1
                except Exception:
                    continue
            if added:
                self.replot_and_refresh_canvas()
                self.cod_status_var.set(f"COD: overlaid {added} matched reference(s).")

        btn_row = ttk.Frame(pop); btn_row.pack(pady=8)
        ttk.Button(btn_row, text="🔗 Open COD Page(s)", command=open_pages).pack(side="left", padx=4)
        ttk.Button(btn_row, text="➕ Overlay Selected Match(es)", command=overlay_chosen).pack(side="left", padx=4)

    def clear_canvas(self):
        if self.active_datasets:
            self.save_to_history() 
        self.active_datasets.clear(); self.clear_fitted_artists(); self.cursor_line = None
        self._peakid_annot = None; self._peakid_last = None
        self.ax.clear(); self.configure_axis_labels(); self.refresh_checkbox_targets_panel(); self.canvas.draw()
        self.fitting_mode_active = False; self.normalization_mode_active = False
        self.btn_fit_toggle.config(text="🎯 Peak Selection: OFF"); self.btn_normalize_toggle.config(text="⚖️ Normalize to Peak"); self.btn_run_fit.config(state="disabled")
        self.status_var.set("Active profiles loaded: 0"); self.cursor_var.set("Cursor Position: 2θ = --")


def main():
    """Entry point for the console script; also used by direct execution."""
    root = tk.Tk()
    XRDPlotterGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
