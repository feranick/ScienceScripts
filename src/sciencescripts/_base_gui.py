"""Shared Tkinter GUI mixin for the XRD, Raman, and FTIR spectroscopy plotters."""

import os
import threading
import webbrowser
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from scipy.signal import savgol_filter

from ._math import (
    detect_reference_peaks,
    peak_id_summary,
    peak_index_build,
    peak_index_narrow,
    peak_match_candidates,
    peak_match_exclusive,
    peak_match_score,
    snip_background,
)
from ._h5lib import rruff_url


class BaseSpectroscopyPlotterGUI:
    """Shared interactive plotting, hover peak-ID, and unified Reference DB engine."""

    PEAKID_UNIT = "cm⁻¹"
    PEAKID_AXIS = "Wavenumber"
    PEAKID_WORD = "band"
    PEAKID_FMT = ".0f"
    PEAKID_DEF_TOL = 12.0
    PEAKID_SNAP_MIN = 4.0
    PEAKID_NAME_CAP = 200
    PEAKID_TOP_SHOW = 6
    PEAKID_MAX_POSITIONS = 40_000_000
    PEAKID_DETECT_DIST = 3

    DB_TOL_UNIT = "cm⁻¹"
    DB_COUNT_NOUN = "spectra"
    DB_SKIP_KINDS = ("online",)
    DEFAULT_OFFSET_STEP = 100.0

    # ---- Shared mode toggles & artist cleanup ----

    def toggle_normalization_mode(self):
        if not self.active_datasets:
            messagebox.showwarning("Execution Halted", "Load spectra before normalization.")
            return
        self.normalization_mode_active = not self.normalization_mode_active
        if self.normalization_mode_active:
            if self.fitting_mode_active:
                self.toggle_fitting_mode()
            if getattr(self, "adjust_mode", None):
                self.set_adjust_mode(self.adjust_mode)
            self.btn_normalize_toggle.config(text="⚖️ Mode: SELECT PEAK")
            self.status_var.set("Left-click near a peak to scale all active spectra.")
        else:
            self.btn_normalize_toggle.config(text="⚖️ Normalize to Peak")

    def toggle_fitting_mode(self):
        if not self.active_datasets:
            messagebox.showwarning("Execution Halted", "Load spectra before fitting.")
            return
        self.fitting_mode_active = not self.fitting_mode_active
        if self.fitting_mode_active:
            if self.normalization_mode_active:
                self.toggle_normalization_mode()
            if getattr(self, "adjust_mode", None):
                self.set_adjust_mode(self.adjust_mode)
            self.btn_fit_toggle.config(text="🎯 Peak Selection: ACTIVE")
            self.btn_run_fit.config(state="normal")
        else:
            self.btn_fit_toggle.config(text="🎯 Peak Selection: OFF")
            self.btn_run_fit.config(state="disabled")

    def remove_fitted_only_artists(self):
        for line in self.fitted_curves_artists:
            try:
                line.remove()
            except Exception:
                pass
        self.fitted_curves_artists.clear()
        for row in self.result_table.get_children():
            self.result_table.delete(row)

    def clear_fitted_artists(self):
        self.remove_fitted_only_artists()
        for line in self.guess_lines_artists:
            try:
                line.remove()
            except Exception:
                pass
        self.guess_lines_artists.clear()
        self.peak_guesses.clear()

    # ---- Shared spectrum operations ----

    def subtract_background_profile(self):
        if not self.active_datasets:
            messagebox.showwarning("No Data", "No active profiles found to apply background corrections.")
            return
        data_keys = [k for k in self.active_datasets.keys()
                     if not k.startswith("__fit_") and not k.startswith("__ref_")]
        if not data_keys:
            return
        self.save_to_history()
        self.clear_fitted_artists()
        for key in data_keys:
            data = self.active_datasets[key]
            intensities = data['intensities']
            if len(intensities) < 3:
                continue
            bg = snip_background(intensities, iterations=40)
            data['intensities'] = intensities - bg
        self.replot_and_refresh_canvas()

    def open_blank_subtraction_dialog(self):
        raw_keys = [k for k in self.active_datasets.keys()
                    if not k.startswith("__fit_") and not k.startswith("__ref_")]
        if len(raw_keys) < 2:
            messagebox.showwarning("Insufficient Data",
                                   "You must have at least two scans loaded to execute subtraction.")
            return

        pop = tk.Toplevel(self.root)
        pop.title("Reference / Blank Subtraction")
        pop.geometry("460x320")
        pop.transient(self.root)
        pop.grab_set()

        ttk.Label(pop, text="Select Reference / Blank Scan:",
                  font=("Helvetica", 9, "bold")).pack(anchor="w", padx=12, pady=(12, 2))
        combo_blank = ttk.Combobox(pop, state="readonly", width=55)
        combo_blank['values'] = [self.active_datasets[k]['label'] for k in raw_keys]
        combo_blank.current(0)
        combo_blank.pack(fill="x", padx=12, pady=(0, 12))

        ttk.Label(pop, text="Select Target Scan(s) to Clean:",
                  font=("Helvetica", 9, "bold")).pack(anchor="w", padx=12, pady=(4, 2))
        frame_list = ttk.Frame(pop)
        frame_list.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        scroll = ttk.Scrollbar(frame_list)
        scroll.pack(side="right", fill="y")

        listbox_targets = tk.Listbox(frame_list, selectmode="multiple",
                                     yscrollcommand=scroll.set, exportselection=False)
        for k in raw_keys:
            listbox_targets.insert(tk.END, self.active_datasets[k]['label'])
        listbox_targets.pack(fill="both", expand=True, side="left")
        scroll.config(command=listbox_targets.yview)
        for idx in range(1, len(raw_keys)):
            listbox_targets.select_set(idx)

        def run_reference_subtraction():
            blank_idx = combo_blank.current()
            selected_targets = listbox_targets.curselection()
            if not selected_targets:
                messagebox.showwarning("No Target", "Please select at least one target scan.")
                return
            blank_key = raw_keys[blank_idx]
            bx = np.asarray(self.active_datasets[blank_key]['angles'], dtype=float)
            by = np.asarray(self.active_datasets[blank_key]['intensities'], dtype=float)
            if bx.size > 1 and bx[-1] < bx[0]:
                order = np.argsort(bx)
                bx, by = bx[order], by[order]

            self.save_to_history()
            self.clear_fitted_artists()
            for idx in selected_targets:
                target_key = raw_keys[idx]
                if target_key == blank_key:
                    continue
                tx = self.active_datasets[target_key]['angles']
                ty = self.active_datasets[target_key]['intensities']
                interp_blank = np.interp(tx, bx, by)
                self.active_datasets[target_key]['intensities'] = ty - interp_blank
            pop.destroy()
            self.replot_and_refresh_canvas()
            self.status_var.set(f"Subtracted reference scan: '{self.active_datasets[blank_key]['label']}'.")

        ttk.Button(pop, text="Subtract Reference", command=run_reference_subtraction).pack(pady=8)

    def smooth_active_profiles(self):
        """Apply peak-preserving Savitzky-Golay smoothing (polyorder=2) to active data layers."""
        if not self.active_datasets:
            messagebox.showwarning("No Data", "No active profiles found to smooth.")
            return
        try:
            window = int(self.ent_smooth_win.get().strip())
            if window < 3:
                raise ValueError
            if window % 2 == 0:
                window += 1
        except ValueError:
            window = 11
            self.ent_smooth_win.delete(0, tk.END)
            self.ent_smooth_win.insert(0, "11")

        data_keys = [k for k in self.active_datasets.keys()
                     if not k.startswith("__fit_") and not k.startswith("__ref_")
                     and len(self.active_datasets[k]['intensities']) > window]
        if not data_keys:
            return
        self.save_to_history()
        self.clear_fitted_artists()
        for key in data_keys:
            y = self.active_datasets[key]['intensities']
            self.active_datasets[key]['intensities'] = savgol_filter(y, window, polyorder=2)
        self.replot_and_refresh_canvas()
        self.status_var.set(f"Smoothed residual noise across {len(data_keys)} layers (Savgol window={window}).")

    def crop_to_current_view(self):
        if not self.active_datasets:
            return
        xlim = self.ax.get_xlim()
        xmin, xmax = min(xlim[0], xlim[1]), max(xlim[0], xlim[1])
        self.save_to_history()
        self.clear_fitted_artists()
        for k in list(self.active_datasets.keys()):
            if k.startswith("__fit_"):
                del self.active_datasets[k]
                continue
            data = self.active_datasets[k]
            ang = data['angles']
            intset = data['intensities']
            mask = (ang >= xmin) & (ang <= xmax)
            if np.any(mask):
                data['angles'] = ang[mask]
                data['intensities'] = intset[mask]
        self.replot_and_refresh_canvas()

    # ---- Interactive Offset / Scale adjustment (used by Raman & FTIR) ----

    def refresh_adjust_targets(self):
        if not hasattr(self, "combo_adjust_target"):
            return
        keys = [k for k in self.active_datasets.keys() if not k.startswith("__fit_")]
        self._adjust_key_by_label = {self.active_datasets[k]['label']: k for k in keys}
        labels = [self.active_datasets[k]['label'] for k in keys]
        current = self.combo_adjust_target.get()
        self.combo_adjust_target['values'] = labels
        if current in labels:
            self.combo_adjust_target.set(current)
        elif labels:
            self.combo_adjust_target.set(labels[0])
        else:
            self.combo_adjust_target.set('')

    def set_adjust_mode(self, mode):
        if not self.active_datasets:
            messagebox.showwarning("No Data", "Load spectra first.")
            return
        if self.adjust_mode == mode:
            self.adjust_mode = None
        else:
            self.adjust_mode = mode
            if self.fitting_mode_active:
                self.toggle_fitting_mode()
            if self.normalization_mode_active:
                self.toggle_normalization_mode()
        self.adjust_armed = False
        self.btn_adjust_offset.config(
            text=("➕ Offset ✓" if self.adjust_mode == 'offset' else "➕ Offset"))
        self.btn_adjust_scale.config(
            text=("✖ Scale ✓" if self.adjust_mode == 'scale' else "✖ Scale"))
        if self.adjust_mode:
            self.status_var.set(f"Wheel-adjust '{self.adjust_mode}' armed — scroll over the plot.")
        else:
            self.status_var.set("Wheel-adjust off.")

    def on_scroll(self, event):
        if getattr(self, "adjust_mode", None) is None or event.inaxes != self.ax:
            return
        step_val = getattr(event, 'step', 0) or 0
        if step_val == 0:
            step_val = 1 if getattr(event, 'button', None) == 'up' else -1
        self._apply_adjust(1.0 if step_val > 0 else -1.0)

    def adjust_step_button(self, direction):
        """Discrete +/- step from the on-screen buttons (no wheel needed)."""
        if not self.active_datasets:
            messagebox.showwarning("No Data", "Load spectra first.")
            return
        if getattr(self, "adjust_mode", None) is None:
            self.set_adjust_mode('offset')
        self._apply_adjust(float(direction))

    def _apply_adjust(self, direction):
        """Applies one offset/scale step to the selected target spectrum."""
        label = self.combo_adjust_target.get()
        key = self._adjust_key_by_label.get(label)
        if key is None or key not in self.active_datasets:
            return
        if not self.adjust_armed:
            self.save_to_history()
            self.adjust_armed = True

        y = self.active_datasets[key]['intensities']
        if self.adjust_mode == 'offset':
            try:
                step = float(self.ent_offset_step.get().strip())
            except ValueError:
                step = self.DEFAULT_OFFSET_STEP
            y = y + step * direction
        else:
            try:
                pct = float(self.ent_scale_step.get().strip())
            except ValueError:
                pct = 5.0
            factor = (1.0 + pct / 100.0) ** direction
            y = y * factor
        self.active_datasets[key]['intensities'] = y

        line = self.line_map.get(key)
        if line is not None:
            line.set_ydata(y)
            self.canvas.draw_idle()
        else:
            self.replot_and_refresh_canvas()

    # ---- Unified Reference Databases & Hover Peak-ID Controller ----

    def db_toggle_manage(self):
        if self._db_manage_open:
            self.db_manage_frame.pack_forget()
            self.btn_db_manage.config(text="▾")
        else:
            self.db_manage_frame.pack(fill="x", pady=(4, 0))
            self.btn_db_manage.config(text="▴")
        self._db_manage_open = not self._db_manage_open

    def peakid_tol(self):
        try:
            return float(self.ent_db_match_tol.get().strip())
        except (ValueError, AttributeError):
            return self.PEAKID_DEF_TOL

    def peakid_source_sig(self):
        return '|'.join('%s:%s' % (s['key'], s['count']) for s in self.db_enabled_sources())

    def peakid_ensure_index(self):
        sig = self.peakid_source_sig()
        if self._peakid_index is not None and sig == self._peakid_sig:
            return self._peakid_index
        srcs = self.db_enabled_sources()
        positions = sum(0 if e.get('peaks') is None else len(e['peaks'])
                        for s in srcs if s.get('entries') for e in s['entries'])
        if positions > self.PEAKID_MAX_POSITIONS:
            self._peakid_index = None
            self._peakid_sig = sig
            self.peakid_note.set(
                f"Too many reference {self.PEAKID_WORD}s to index "
                f"({positions / 1e6:.0f}M). Disable a library."
            )
            return None
        self._peakid_index = peak_index_build(srcs, skip_kinds=self.DB_SKIP_KINDS) if srcs else None
        self._peakid_sig = sig
        self._peakid_base = None
        self._peakid_base_sig = ''
        if bool(self.peakid_var.get()):
            self.peakid_report()
        return self._peakid_index

    def peakid_report(self):
        if self._peakid_index is None:
            self.peakid_note.set("Nothing indexable in the enabled sources.")
            return
        self.peakid_note.set(
            "Indexed {:,} {}s from {:,} references. Hover a {} on the plot.".format(
                self._peakid_index['n_peaks'],
                self.PEAKID_WORD,
                len(self._peakid_index['entries']),
                self.PEAKID_WORD,
            )
        )

    def peakid_ensure_base(self, tol):
        sig = '%s@%s#%s' % (list(self.peak_guesses), tol, self._peakid_sig)
        if self._peakid_base is not None and sig == self._peakid_base_sig:
            return self._peakid_base
        self._peakid_base = peak_index_narrow(self._peakid_index, list(self.peak_guesses), tol)
        self._peakid_base_sig = sig
        return self._peakid_base

    def peakid_toggle(self):
        if not bool(self.peakid_var.get()):
            self.peakid_hide()
            self.peakid_note.set("")
            return
        srcs = [s for s in self.db_enabled_sources() if s.get('entries')]
        if not srcs:
            self.peakid_note.set("Load or enable an .h5 library first.")
            self.peakid_var.set(False)
            return
        self.peakid_ensure_index()
        self.peakid_report()

    def peakid_spectrum_peaks(self, key):
        d = self.active_datasets.get(key)
        if not d:
            return []
        x = np.asarray(d['angles'], dtype=float)
        y = np.asarray(d['intensities'], dtype=float)
        if x.size < 5:
            return []
        stamp = (int(x.size), float(x[0]), float(x[-1]), float(y[0]), float(y[-1]))
        hit = self._peakid_peak_cache.get(key)
        if hit is not None and hit[0] == stamp:
            return hit[1]
        pk = list(detect_reference_peaks(x, y, max_peaks=80, min_prominence=0.02,
                                         distance=self.PEAKID_DETECT_DIST))
        self._peakid_peak_cache[key] = (stamp, pk)
        return pk

    def peakid_snap(self, x, tol):
        best, best_d = None, float('inf')
        for key in list(self.active_datasets.keys()):
            if key.startswith('__fit_') or key.startswith('__ref_'):
                continue
            for p in self.peakid_spectrum_peaks(key):
                d = abs(float(p) - x)
                if d < best_d:
                    best_d, best = d, float(p)
        return best if (best is not None and best_d <= tol) else None

    def peakid_hide(self):
        self._peakid_last = None
        if self._peakid_annot is not None and self._peakid_annot.get_visible():
            self._peakid_annot.set_visible(False)
            self.canvas.draw_idle()

    def peakid_text(self, s, tol):
        pct = s['common_frac'] * 100.0
        rarity = ('very common' if pct >= 20 else 'common' if pct >= 5
                  else 'fairly distinctive' if pct >= 1 else 'distinctive')
        pct_s = '<0.1' if pct < 0.1 else format(pct, '.1f')
        w = self.PEAKID_WORD
        lines = [
            '%s %s %s' % (self.PEAKID_AXIS, format(s['x'], self.PEAKID_FMT), self.PEAKID_UNIT),
            'in {:,} of {:,} refs ({}%) - {}'.format(s['at_all'], s['total'], pct_s, rarity),
        ]
        n_marked = len(self.peak_guesses)
        if s['already']:
            lines.append('already marked - adds nothing new')
            lines.append('{:,} candidate(s) still match your {} marked peak(s)'.format(
                s['after'], n_marked))
        elif not n_marked:
            lines.append('{:,} references have a {} here.'.format(s['after'], w))
            lines.append(f'One {w} is not an identification -')
            lines.append('right-click to mark peaks and watch this fall.')
        elif s['after'] == 0:
            lines.append('no reference matches all %d marked peak(s)' % n_marked)
            lines.append('and this one (tol +/-%g %s)' % (tol, self.PEAKID_UNIT))
        else:
            cut = 100.0 * (1 - s['after'] / s['before']) if s['before'] else 0.0
            lines.append('add this {}: {:,} become {:,}{}'.format(
                w, s['before'], s['after'], '  (-%.0f%%)' % cut if cut >= 1 else ''))
        if s['top']:
            shown = s['top'][:self.PEAKID_TOP_SHOW]
            shown_entries = sum(r.get('count', 1) for r in shown)
            lines.append('-' * 38)
            for r in shown:
                nm = r['name'] if len(r['name']) <= 24 else r['name'][:23] + '~'
                if r['formula']:
                    nm = '%s %s' % (nm, r['formula'])
                if r.get('count', 1) > 1:
                    nm = '%s x%d' % (nm, r['count'])
                lines.append('%-30s %3.0f%%' % (nm[:30], r['strength'] * 100))
            if s['after'] > shown_entries:
                lines.append('+{:,} more - use Match for the full ranking'.format(
                    s['after'] - shown_entries))
        elif s['capped']:
            lines.append('too many to name; mark more peaks (< %d)' % s['name_cap'])
        return '\n'.join(lines)

    def peakid_hover(self, x):
        if not bool(self.peakid_var.get()) or x is None:
            return
        idx = self.peakid_ensure_index()
        if idx is None:
            return
        tol = self.peakid_tol()
        snap = self.peakid_snap(x, max(tol, self.PEAKID_SNAP_MIN))
        if snap is None:
            self.peakid_hide()
            return
        base = self.peakid_ensure_base(tol)
        s = peak_id_summary(idx, base, list(self.peak_guesses), snap, tol, self.PEAKID_NAME_CAP)
        if s is None:
            self.peakid_hide()
            return
        text = self.peakid_text(s, tol)
        if self._peakid_last == (snap, text):
            return
        self._peakid_last = (snap, text)
        if self._peakid_annot is None:
            self._peakid_annot = self.ax.annotate(
                text, xy=(snap, 0.98), xycoords=('data', 'axes fraction'),
                xytext=(11, -11), textcoords='offset points',
                ha='left', va='top', fontsize=7.0, family='monospace', zorder=30,
                bbox=dict(boxstyle='round,pad=0.4', fc='#ffffff', ec='#ced4da', alpha=0.95))
        else:
            self._peakid_annot.set_text(text)
            self._peakid_annot.xy = (snap, 0.98)
            self._peakid_annot.set_visible(True)
        lo, hi = self.ax.get_xlim()
        frac = (snap - lo) / (hi - lo) if hi != lo else 0.5
        flip = frac > 0.55
        self._peakid_annot.set_ha('right' if flip else 'left')
        self._peakid_annot.set_position((-11, -11) if flip else (11, -11))
        self.canvas.draw_idle()

    def db_enabled_sources(self):
        return [s for s in self.db_source_list() if s['key'] not in self.db_disabled]

    def db_refresh(self):
        for child in self.db_sources_frame.winfo_children():
            child.destroy()
        sources = self.db_source_list()
        if not sources:
            ttk.Label(self.db_sources_frame, text="No sources loaded — see Manage sources.",
                      font=("Helvetica", 8, "italic"), foreground="#888888").pack(anchor="w")
        for s in sources:
            row = ttk.Frame(self.db_sources_frame)
            row.pack(fill="x", pady=1)
            var = tk.BooleanVar(value=s['key'] not in self.db_disabled)
            label = s['label'] + (f" · {s['count']:,}" if s['count'] else "")
            if s['kind'] == 'lib':
                ttk.Button(row, text="✕", width=3,
                           command=lambda i=s['lib_index']: (self._db_remove_lib(i),
                                                             self.db_refresh())
                           ).pack(side="right", padx=(4, 0))
            shown = label if len(label) <= 34 else label[:33] + "…"
            ttk.Checkbutton(row, text=shown, variable=var,
                            command=lambda k=s['key'], v=var, s=s: self._db_toggle_source(k, v, s)
                            ).pack(side="left", anchor="w", fill="x", expand=True)
            row._db_var = var
        self.db_update_status()

    def _db_toggle_source(self, key, var, source):
        if var.get():
            self.db_disabled.discard(key)
        else:
            self.db_disabled.add(key)
        if source['kind'] == 'lib':
            libs = self._db_libs()
            if 0 <= source['lib_index'] < len(libs):
                libs[source['lib_index']]['active'] = var.get()
                self._db_save_libs()
        self.db_update_status()

    def db_update_status(self, msg=None):
        if msg:
            self.db_status_var.set(msg)
            return
        all_s = self.db_source_list()
        if not all_s:
            self.db_status_var.set("Add a library under Manage sources, then search.")
            return
        on = self.db_enabled_sources()
        total = sum(s['count'] for s in on)
        self.db_status_var.set(
            f"{len(on)}/{len(all_s)} source(s) enabled · {total:,} {self.DB_COUNT_NOUN}. "
            f"Search, or mark peaks and Match."
        )

    @staticmethod
    def _db_haystack(kind, e):
        if kind == 'lib':
            return (f"{e.get('name','')} {e.get('id','')} {e.get('formula','')} "
                    f"{e.get('mineral','')} {e.get('collection','')}").lower()
        return f"{e.get('name','')} {e.get('id','')}".lower()

    @staticmethod
    def _db_tag(kind, e):
        if kind == 'rruff':
            return 'RRUFF'
        src = (e.get('source') if isinstance(e, dict) else None) or 'LIB'
        return 'SPECY' if src == 'OpenSpecy' else src.upper()[:6]

    def _db_render_hits(self):
        self.db_results_list.delete(0, tk.END)
        for h in self.db_hits:
            e = h['rec']
            extra = e.get('formula') or e.get('collection') or ''
            bits = [f"[{h['tag']}]", e.get('name', '')]
            if e.get('id'):
                bits.append(str(e['id']))
            if extra:
                bits.append(extra)
            self.db_results_list.insert(tk.END, "  ".join(b for b in bits if b))
        if self.db_hits:
            self.db_results_list.selection_set(0)
            self.db_update_status(f"{len(self.db_hits)} match(es). Select and overlay.")
        else:
            q = self.ent_db_query.get().strip()
            total = sum(s['count'] for s in self.db_enabled_sources())
            self.db_update_status(
                f'No match for "{q}" in {total:,} entries — clear the box to see '
                f'everything (this filter also applies to Match).'
                if q else "The enabled sources are empty."
            )

    def _db_selected(self):
        sel = self.db_results_list.curselection()
        if not sel or sel[0] >= len(self.db_hits):
            return None
        return self.db_hits[sel[0]]

    def db_match_by_peaks(self):
        """Rank every enabled offline source against marked peaks on a background thread."""
        if not self.peak_guesses:
            messagebox.showinfo(
                "Mark Peaks First",
                "Turn on '🎯 Peak Selection', then right-click on the plot to mark the "
                "peaks you want to match.",
            )
            return
        sources = self.db_enabled_sources()
        if not sources:
            messagebox.showinfo("No Sources",
                                "Enable a source, or add an .h5 library under Manage sources.")
            return
        try:
            tolerance = float(self.ent_db_match_tol.get().strip())
        except ValueError:
            tolerance = self.PEAKID_DEF_TOL
        exp_peaks = list(self.peak_guesses)
        q = self.ent_db_query.get().strip().lower()
        exclusive = bool(self.db_exclusive_var.get())
        try:
            floor_frac = max(0.0, float(self.ent_db_floor.get().strip()) / 100.0)
        except ValueError:
            floor_frac = 0.05

        xlo = xhi = None
        if exclusive:
            for _k, _d in self.active_datasets.items():
                if _k.startswith("__fit_") or _k.startswith("__ref_"):
                    continue
                _ang = _d.get('angles')
                if _ang is None or len(_ang) == 0:
                    continue
                _lo, _hi = float(np.min(_ang)), float(np.max(_ang))
                xlo = _lo if xlo is None else min(xlo, _lo)
                xhi = _hi if xhi is None else max(xhi, _hi)

        offline_sources = [s for s in sources if s['kind'] not in self.DB_SKIP_KINDS]
        if not offline_sources and self._db_handle_online_only_match(sources, exp_peaks, tolerance):
            return
        if getattr(self, '_db_match_busy', False):
            return
        self._db_match_busy = True
        sig = self.peakid_source_sig()
        cached_idx = self._peakid_index if (self._peakid_index is not None and sig == self._peakid_sig) else None
        total_entries = sum(src['count'] for src in sources)
        n_offline_sources = len(offline_sources)
        self.db_update_status("Matching marked peaks against reference libraries…")

        def _worker():
            try:
                idx = cached_idx
                built_new = False
                if idx is None:
                    positions = sum(0 if e.get('peaks') is None else len(e['peaks'])
                                    for s in offline_sources if s.get('entries') for e in s['entries'])
                    if positions <= self.PEAKID_MAX_POSITIONS:
                        idx = peak_index_build(offline_sources, skip_kinds=self.DB_SKIP_KINDS)
                        built_new = idx is not None

                scored, scanned, no_inten = [], 0, 0
                if idx is not None:
                    cand_ids = peak_match_candidates(idx, exp_peaks, tolerance)
                    if q:
                        scanned = sum(
                            1 for item in idx['entries']
                            if q in self._db_haystack(item['kind'], item['rec'])
                        )
                    else:
                        scanned = len(idx['entries'])
                    for ei in cand_ids:
                        item = idx['entries'][int(ei)]
                        e, skind = item['rec'], item['kind']
                        if q and q not in self._db_haystack(skind, e):
                            continue
                        peaks = e.get('peaks')
                        if peaks is None or len(peaks) == 0:
                            continue
                        if exclusive:
                            (score, avg, matched, recall, precision,
                             extra, considered, have_int) = peak_match_exclusive(
                                peaks, e.get('intensities'), exp_peaks, tolerance,
                                xlo, xhi, floor_frac)
                            if not have_int:
                                no_inten += 1
                        else:
                            score, avg, matched = peak_match_score(peaks, exp_peaks, tolerance)
                            recall = precision = extra = considered = None
                        if matched > 0:
                            scored.append({
                                'score': score, 'avg': avg, 'matched': matched,
                                'recall': recall, 'precision': precision, 'extra': extra,
                                'considered': considered,
                                'name': e.get('name'), 'id': e.get('id'),
                                'tag': self._db_tag(skind, e), 'kind': skind,
                                'group': e.get('group'), 'lib_path': e.get('lib_path'),
                                'peaks': peaks, 'intensities': e.get('intensities'),
                                'source': e.get('source'),
                                'url': e.get('url'), 'cod_url': e.get('cod_url', ''),
                                'detail': e.get('formula') or e.get('collection') or '',
                            })
                else:
                    for s in offline_sources:
                        for e in s['entries']:
                            if q and q not in self._db_haystack(s['kind'], e):
                                continue
                            peaks = e.get('peaks')
                            if peaks is None or len(peaks) == 0:
                                continue
                            scanned += 1
                            if exclusive:
                                (score, avg, matched, recall, precision,
                                 extra, considered, have_int) = peak_match_exclusive(
                                    peaks, e.get('intensities'), exp_peaks, tolerance,
                                    xlo, xhi, floor_frac)
                                if not have_int:
                                    no_inten += 1
                            else:
                                score, avg, matched = peak_match_score(peaks, exp_peaks, tolerance)
                                recall = precision = extra = considered = None
                            if matched > 0:
                                scored.append({
                                    'score': score, 'avg': avg, 'matched': matched,
                                    'recall': recall, 'precision': precision, 'extra': extra,
                                    'considered': considered,
                                    'name': e.get('name'), 'id': e.get('id'),
                                    'tag': self._db_tag(s['kind'], e), 'kind': s['kind'],
                                    'group': e.get('group'), 'lib_path': e.get('lib_path'),
                                    'peaks': peaks, 'intensities': e.get('intensities'),
                                    'source': e.get('source'),
                                    'url': e.get('url'), 'cod_url': e.get('cod_url', ''),
                                    'detail': e.get('formula') or e.get('collection') or '',
                                })
                scored.sort(key=lambda t: (-t['score'], t['avg']))
                self.root.after(0, lambda: _finish(scored, scanned, no_inten, idx, built_new, None))
            except Exception as exc:
                self.root.after(0, lambda err=exc: _finish([], 0, 0, None, False, err))

        def _finish(scored, scanned, no_inten, idx, built_new, err):
            self._db_match_busy = False
            if err is not None:
                self.db_update_status(f"Match failed: {err}")
                return
            if built_new and self.peakid_source_sig() == sig:
                self._peakid_index = idx
                self._peakid_sig = sig
                self._peakid_base = None
                self._peakid_base_sig = ""
            if not scanned and q:
                self.db_update_status(
                    f'Nothing to match: "{q}" excludes all {total_entries:,} entries.')
                messagebox.showinfo(
                    "Nothing to Match",
                    f'No reference matches the search box ("{q}"), so there was '
                    f'nothing to rank.\n\nThe search text filters Match as well as the '
                    f'result list. Clear the box to match against all {total_entries:,} entries.',
                )
                return
            note = ""
            if exclusive:
                note = f" · exclusive, floor {floor_frac * 100:g}%"
                if xlo is not None:
                    note += f", range {xlo:g}–{xhi:g}"
                if no_inten:
                    note += f", {no_inten} without intensities"
            self.db_update_status(
                f"Matched {len(scored)}/{scanned} references across "
                f"{n_offline_sources} source(s) (tol ±{tolerance:g} {self.DB_TOL_UNIT}{note})."
            )
            self._db_show_match_results(scored[:100], len(exp_peaks), tolerance, exclusive=exclusive)

        threading.Thread(target=_worker, daemon=True).start()

    def _db_show_match_results(self, scored, n_exp, tolerance, exclusive=False):
        if not scored:
            messagebox.showinfo(
                "No Matches",
                f"None of the {n_exp} marked peak(s) fell within ±{tolerance:g} {self.DB_TOL_UNIT} "
                f"of a reference {self.PEAKID_WORD} in the scanned entries.\n\n"
                f"Try a larger tolerance, or check the search box is not filtering out "
                f"the phases you expect.",
            )
            return
        pop = tk.Toplevel(self.root)
        pop.title("Reference Databases — Candidate Ranking")
        pop.geometry("780x380")
        pop.transient(self.root)
        pop.grab_set()
        if exclusive:
            hdr = (f"Exclusive: ranked by F1 of recall and precision. A reference with "
                   f"unexplained strong peaks inside your measured range scores lower "
                   f"even if it contains all {n_exp} marked peak(s). "
                   f"Unexpl. = observable reference peaks you did not mark "
                   f"(±{tolerance:g} {self.DB_TOL_UNIT}).")
        else:
            hdr = (f"Ranked across every enabled source by alignment with your "
                   f"{n_exp} marked peak(s) (±{tolerance:g} {self.DB_TOL_UNIT}). "
                   f"Double-click a row to open its database page.")
        ttk.Label(pop, text=hdr, font=("Helvetica", 9, "bold")).pack(pady=6, padx=8, anchor="w")

        frame = ttk.Frame(pop)
        frame.pack(fill="both", expand=True, padx=8, pady=4)
        scroll = ttk.Scrollbar(frame)
        scroll.pack(side="right", fill="y")
        cols = (("Score", "Recall", "Prec", "Extra", "Src", "Name", "ID", "Detail")
                if exclusive else ("Score", "Src", "Name", "ID", "Detail", "Matched"))
        tree = ttk.Treeview(frame, columns=cols, show="headings",
                            yscrollcommand=scroll.set, height=11, selectmode="extended")
        specs = (
            (("Score", "F1", 60, "center"), ("Recall", "Recall", 60, "center"),
             ("Prec", "Precision", 70, "center"), ("Extra", "Unexpl.", 60, "center"),
             ("Src", "Source", 70, "center"), ("Name", "Name", 200, "w"),
             ("ID", "ID", 90, "center"), ("Detail", "Formula / Collection", 170, "w"))
            if exclusive else
            (("Score", "Match", 70, "center"), ("Src", "Source", 70, "center"),
             ("Name", "Name", 210, "w"), ("ID", "ID", 95, "center"),
             ("Detail", "Formula / Collection", 190, "w"), ("Matched", "Peaks", 70, "center"))
        )
        for col, head, w, anchor in specs:
            tree.heading(col, text=head)
            tree.column(col, width=w, anchor=anchor)
        tree.pack(fill="both", expand=True)
        scroll.config(command=tree.yview)

        row_map = {}
        for rec in scored:
            if exclusive:
                vals = (
                    f"{rec['score']:.0f}%",
                    f"{(rec.get('recall') or 0):.0f}%",
                    f"{(rec.get('precision') or 0):.0f}%",
                    str(rec.get('extra') if rec.get('extra') is not None else ''),
                    rec['tag'], rec['name'], rec.get('id', ''), rec.get('detail', ''),
                )
            else:
                vals = (
                    f"{rec['score']:.0f}%", rec['tag'], rec['name'],
                    rec.get('id', ''), rec.get('detail', ''),
                    f"{rec['matched']}/{n_exp}",
                )
            iid = tree.insert("", "end", values=vals)
            row_map[iid] = rec

        def open_pages(event=None):
            opened = 0
            for iid in tree.selection():
                rec = row_map.get(iid)
                if not rec:
                    continue
                url = rec.get('url') or (
                    rruff_url(rec['name'], rec.get('id')) if rec['tag'] == 'RRUFF' else None
                )
                if url:
                    webbrowser.open_new_tab(url)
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
                    if self._db_overlay_match_hit(hit, added):
                        added += 1
                except Exception:
                    continue
            if added:
                self.replot_and_refresh_canvas()
                self.db_update_status(f"Overlaid {added} matched reference(s).")

        btn_row = ttk.Frame(pop)
        btn_row.pack(pady=8)
        ttk.Button(btn_row, text="🔗 Open Page(s)", command=open_pages).pack(side="left", padx=4)
        ttk.Button(btn_row, text="➕ Overlay Selected Match(es)",
                   command=overlay_chosen).pack(side="left", padx=4)
