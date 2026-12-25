"""Shared JCAMP-DX and two-column spectroscopy parsers for ScienceScripts."""

import re
import numpy as np

_ASDF_SQZ = {'@': '0', 'A': '1', 'B': '2', 'C': '3', 'D': '4', 'E': '5',
             'F': '6', 'G': '7', 'H': '8', 'I': '9',
             'a': '-1', 'b': '-2', 'c': '-3', 'd': '-4', 'e': '-5',
             'f': '-6', 'g': '-7', 'h': '-8', 'i': '-9'}
_ASDF_DIF = {'%': '0', 'J': '1', 'K': '2', 'L': '3', 'M': '4', 'N': '5',
             'O': '6', 'P': '7', 'Q': '8', 'R': '9',
             'j': '-1', 'k': '-2', 'l': '-3', 'm': '-4', 'n': '-5',
             'o': '-6', 'p': '-7', 'q': '-8', 'r': '-9'}
_ASDF_DUP = {'S': '1', 'T': '2', 'U': '3', 'V': '4', 'W': '5', 'X': '6',
             'Y': '7', 'Z': '8', 's': '9'}
_AFFN_NUM = re.compile(r'^[+-]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][+-]?\d+)?$')


def _asdf_tokenize(line, has_asdf=True):
    """Split a JCAMP data line into (kind, text) tokens ('num', 'dif', 'dup')."""
    if not has_asdf:
        raw_parts = [p for p in re.split(r'[\s,;]+', line.strip()) if p]
        if raw_parts and all(_AFFN_NUM.match(p) for p in raw_parts):
            return [('num', p.replace('D', 'E').replace('d', 'e')) for p in raw_parts]

    toks, cur, kind, from_asdf = [], '', None, False
    n = len(line)

    def flush():
        nonlocal cur, kind, from_asdf
        if cur not in ('', '-', '+'):
            toks.append((kind or 'num', cur))
        cur, kind, from_asdf = '', None, False

    i = 0
    while i < n:
        ch = line[i]
        # Scientific notation inside an AFFN token must be checked before _ASDF_SQZ
        # (since 'E' and 'e' are also SQZ digits).
        if (not from_asdf and ch in 'eEdD' and cur
                and (cur[-1].isdigit() or cur[-1] == '.')):
            nxt = line[i + 1] if i + 1 < n else ''
            nxt2 = line[i + 2] if i + 2 < n else ''
            if (nxt in '+-' and nxt2.isdigit()) or ('.' in cur and nxt.isdigit() and not has_asdf):
                cur += 'E'
                if nxt in '+-':
                    cur += nxt
                    i += 2
                    continue
                i += 1
                continue
        if ch in _ASDF_SQZ:
            flush(); cur, kind, from_asdf = _ASDF_SQZ[ch], 'num', True
        elif ch in _ASDF_DIF:
            flush(); cur, kind, from_asdf = _ASDF_DIF[ch], 'dif', True
        elif ch in _ASDF_DUP:
            flush(); cur, kind, from_asdf = _ASDF_DUP[ch], 'dup', True
        elif ch in '+-':
            flush(); cur, kind, from_asdf = ('' if ch == '+' else '-'), 'num', False
        elif ch.isdigit() or ch == '.':
            if kind is None:
                kind = 'num'
            cur += ch
        else:
            flush()
        i += 1
    flush()
    return toks


def _asdf_expand(tokens):
    """Reconstruct Y values of one JCAMP line. Returns (values, ended_in_dif)."""
    ys, last_dif, ended_dif = [], None, False
    for kind, text in tokens:
        try:
            val = float(text)
        except ValueError:
            continue
        if kind == 'dup':
            if not ys:
                continue
            for _ in range(int(val) - 1):
                ys.append(ys[-1] + last_dif if last_dif is not None else ys[-1])
        elif kind == 'dif':
            if not ys:
                continue
            last_dif = val
            ys.append(ys[-1] + val)
            ended_dif = True
        else:
            ys.append(val)
            last_dif, ended_dif = None, False
    return ys, ended_dif


def parse_jcamp_dx(text):
    """Parse a JCAMP-DX spectrum -> (x, y, header).

    Supports both ##XYDATA=(X++(Y..Y)) (AFFN/PAC/SQZ/DIF/DUP) and
    ##XYPOINTS=(XY..XY) / ##PEAK TABLE / ##DATA TABLE.
    """
    header, data_lines = {}, []
    block, collecting = None, False
    for line in text.splitlines():
        m = re.match(r'^\s*##\s*([^=]+?)\s*=\s*(.*)$', line)
        if m:
            key, val = m.group(1).strip().upper(), m.group(2).strip()
            header[key] = val
            if key in ('XYDATA', 'XYPOINTS', 'PEAK TABLE', 'DATA TABLE'):
                block, collecting = (key, val.upper()), True
            else:
                collecting = False
            continue
        if collecting and line.strip():
            data_lines.append(line)

    if not data_lines or block is None:
        raise ValueError("No ##XYDATA / ##XYPOINTS block found in JCAMP file.")

    def _num(k, default=None):
        try:
            return float(str(header[k]).replace('D', 'E').replace('d', 'e'))
        except (KeyError, ValueError, TypeError):
            return default

    xfactor = _num('XFACTOR', 1.0) or 1.0
    yfactor = _num('YFACTOR', 1.0) or 1.0
    kind, form = block

    if kind in ('XYPOINTS', 'PEAK TABLE', 'DATA TABLE') or 'XY..XY' in form:
        nums = [float(t.replace('D', 'E').replace('d', 'e'))
                for t in re.findall(r'[-+]?\d*\.?\d+(?:[EeDd][-+]?\d+)?',
                                    " ".join(data_lines))]
        if len(nums) % 2:
            nums = nums[:-1]
        if len(nums) < 4:
            raise ValueError("Too few data points in JCAMP file.")
        arr = np.asarray(nums, dtype=float).reshape(-1, 2)
        x, y = arr[:, 0] * xfactor, arr[:, 1] * yfactor
    else:
        has_asdf = any(re.search(r'[@A-CF-Za-cf-z%]', ln) for ln in data_lines)
        ys, prev_dif = [], False
        for raw in data_lines:
            toks = _asdf_tokenize(raw, has_asdf=has_asdf)
            if not toks:
                continue
            line_ys, ended_dif = _asdf_expand(toks[1:])   # toks[0] is the abscissa
            if prev_dif and ys and line_ys and abs(line_ys[0] - ys[-1]) <= max(1e-6, 1e-4 * abs(ys[-1])):
                line_ys = line_ys[1:]      # DIF Y-check value, not a data point
            ys.extend(line_ys)
            prev_dif = ended_dif
        if len(ys) < 2:
            raise ValueError("No numeric data parsed from JCAMP file.")
        y = np.asarray(ys, dtype=float) * yfactor
        n = len(y)
        firstx, lastx, deltax = _num('FIRSTX'), _num('LASTX'), _num('DELTAX')
        # FIRSTX/LASTX are already in final units; only raw abscissas take XFACTOR.
        if firstx is not None and lastx is not None and n > 1:
            x = np.linspace(firstx, lastx, n)
        elif firstx is not None and deltax is not None:
            x = firstx + np.arange(n) * deltax
        else:
            x = np.arange(n, dtype=float)

    order = np.argsort(x)
    x, y = x[order], y[order]
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    if x.size < 2:
        raise ValueError("Fewer than 2 finite points in JCAMP file.")
    return x, y, header


def parse_two_column_text(text, base_id):
    """Shared parser for two-column / RRUFF text files. Returns (x, y, label)."""
    x_list, y_list = [], []
    rruff_name, rruff_id = None, None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith('#'):
            m = re.match(r'#+\s*([A-Za-z ]+)\s*=\s*(.*)', line)
            if m:
                key = m.group(1).strip().upper()
                val = m.group(2).strip()
                if key == 'NAMES' and val:
                    rruff_name = val
                elif key == 'RRUFFID' and val:
                    rruff_id = val
            continue
        for sep in (',', '\t', ';'):
            if sep in line:
                parts = line.split(sep)
                break
        else:
            parts = line.split()
        if len(parts) < 2:
            continue
        try:
            xv = float(parts[0])
            yv = float(parts[1])
        except ValueError:
            continue
        x_list.append(xv)
        y_list.append(yv)

    if rruff_name:
        label = f"RRUFF: {rruff_name}" + (f" ({rruff_id})" if rruff_id else "")
    else:
        label = base_id
    x = np.array(x_list, dtype=float)
    y = np.array(y_list, dtype=float)
    if x.size > 1:
        order = np.argsort(x)
        x, y = x[order], y[order]
    return x, y, label
