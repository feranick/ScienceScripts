// Shared Raman / FTIR interactive adjust, JCAMP-DX, two-column text, peak synthesis, and SDBS lookup.

function refreshAdjustTargets() {
    const sel = document.getElementById('adjust-target');
    if (!sel) return;
    const prev = sel.value;
    const keys = Object.keys(persistentDatasets).filter(k => !k.startsWith("__fit_"));
    sel.innerHTML = "";
    keys.forEach(k => {
        const o = document.createElement('option');
        o.value = k; o.innerText = persistentDatasets[k].label;
        sel.appendChild(o);
    });
    if (keys.indexOf(prev) !== -1) sel.value = prev;
}

function setAdjustMode(mode) {
    if (Object.keys(persistentDatasets).length === 0) { alert("Load spectra first."); return; }
    adjustMode = (adjustMode === mode) ? null : mode;
    adjustArmed = false;
    if (adjustMode) {
        if (fittingModeActive) toggleFittingMode();
        if (normalizationModeActive) toggleNormalizationMode();
    }
    document.getElementById('btn-adjust-offset').classList.toggle('adjust-on', adjustMode === 'offset');
    document.getElementById('btn-adjust-scale').classList.toggle('adjust-on', adjustMode === 'scale');
}

function adjustStep(dir) {
    const sel = document.getElementById('adjust-target');
    if (!sel || !sel.value || !persistentDatasets[sel.value]) { alert("Select a target spectrum first."); return; }
    if (!adjustMode) setAdjustMode('offset');
    applyAdjust(dir);
}

function applyAdjust(dir) {
    const sel = document.getElementById('adjust-target');
    const key = sel && sel.value;
    if (!key || !persistentDatasets[key]) return;
    if (!adjustArmed) { saveToHistory(); adjustArmed = true; }
    const ds = persistentDatasets[key];
    if (adjustMode === 'scale') {
        let pct = parseFloat(document.getElementById('scale-step').value);
        if (isNaN(pct)) pct = 5;
        const f = Math.pow(1 + pct / 100, dir);
        ds.intensities = ds.intensities.map(v => v * f);
    } else {
        let step = parseFloat(document.getElementById('offset-step').value);
        if (isNaN(step)) step = APP_CONFIG.defaultOffsetStep;
        ds.intensities = ds.intensities.map(v => v + step * dir);
    }
    const idx = traceIndexByKey[key];
    if (idx !== undefined) Plotly.restyle('chart-container', { y: [ds.intensities] }, [idx]);
    else updateChartCanvas();
}

const _ASDF_SQZ = { '@':'0', A:'1', B:'2', C:'3', D:'4', E:'5', F:'6', G:'7', H:'8', I:'9',
                    a:'-1', b:'-2', c:'-3', d:'-4', e:'-5', f:'-6', g:'-7', h:'-8', i:'-9' };
const _ASDF_DIF = { '%':'0', J:'1', K:'2', L:'3', M:'4', N:'5', O:'6', P:'7', Q:'8', R:'9',
                    j:'-1', k:'-2', l:'-3', m:'-4', n:'-5', o:'-6', p:'-7', q:'-8', r:'-9' };
const _ASDF_DUP = { S:'1', T:'2', U:'3', V:'4', W:'5', X:'6', Y:'7', Z:'8', s:'9' };
const _AFFN_NUM = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][+-]?\d+)?$/;

function _asdfTokenize(line, hasAsdf) {
    if (!hasAsdf) {
        const rawParts = line.trim().split(/[\s,;]+/).filter(Boolean);
        if (rawParts.length && rawParts.every(p => _AFFN_NUM.test(p))) {
            return rawParts.map(p => ['num', p.replace(/[Dd]/g, 'E')]);
        }
    }
    const toks = []; let cur = '', kind = null, fromAsdf = false;
    const flush = () => { if (cur !== '' && cur !== '-' && cur !== '+') toks.push([kind || 'num', cur]); cur = ''; kind = null; fromAsdf = false; };
    for (let i = 0; i < line.length; i++) {
        const ch = line[i];
        if (!fromAsdf && (ch === 'e' || ch === 'E' || ch === 'd' || ch === 'D') && cur.length) {
            const prev = cur[cur.length - 1];
            if ((prev >= '0' && prev <= '9') || prev === '.') {
                const nxt = line[i + 1] || '', nxt2 = line[i + 2] || '';
                const signedExp = (nxt === '+' || nxt === '-') && nxt2 >= '0' && nxt2 <= '9';
                const floatExp = cur.includes('.') && nxt >= '0' && nxt <= '9' && !hasAsdf;
                if (signedExp || floatExp) {
                    cur += 'E';
                    if (nxt === '+' || nxt === '-') { cur += nxt; i++; }
                    continue;
                }
            }
        }
        if (_ASDF_SQZ[ch] !== undefined) { flush(); cur = _ASDF_SQZ[ch]; kind = 'num'; fromAsdf = true; }
        else if (_ASDF_DIF[ch] !== undefined) { flush(); cur = _ASDF_DIF[ch]; kind = 'dif'; fromAsdf = true; }
        else if (_ASDF_DUP[ch] !== undefined) { flush(); cur = _ASDF_DUP[ch]; kind = 'dup'; fromAsdf = true; }
        else if (ch === '+' || ch === '-') { flush(); cur = (ch === '+' ? '' : '-'); kind = 'num'; fromAsdf = false; }
        else if ((ch >= '0' && ch <= '9') || ch === '.') { if (kind === null) kind = 'num'; cur += ch; }
        else { flush(); }
    }
    flush();
    return toks;
}

function _asdfExpand(tokens) {
    const ys = []; let lastDif = null, endedDif = false;
    for (const [kind, text] of tokens) {
        const val = parseFloat(text);
        if (isNaN(val)) continue;
        if (kind === 'dup') {
            if (!ys.length) continue;
            const count = Math.floor(val);
            for (let k = 1; k < count; k++) ys.push(lastDif !== null ? ys[ys.length - 1] + lastDif : ys[ys.length - 1]);
        } else if (kind === 'dif') {
            if (!ys.length) continue;
            lastDif = val; ys.push(ys[ys.length - 1] + val); endedDif = true;
        } else {
            ys.push(val); lastDif = null; endedDif = false;
        }
    }
    return [ys, endedDif];
}

function parseJCAMP(text, filename) {
    const hdr = {}, dataLines = [];
    let block = null, collecting = false;
    for (const line of text.split(/\r?\n/)) {
        const m = line.match(/^\s*##\s*([^=]+?)\s*=\s*(.*)$/);
        if (m) {
            const key = m[1].trim().toUpperCase(), val = m[2].trim();
            hdr[key] = val;
            if (key === 'XYDATA' || key === 'XYPOINTS' || key === 'PEAK TABLE' || key === 'DATA TABLE') {
                block = [key, val.toUpperCase()]; collecting = true;
            } else { collecting = false; }
            continue;
        }
        if (collecting && line.trim()) dataLines.push(line);
    }
    if (!dataLines.length || !block) throw new Error("No ##XYDATA / ##XYPOINTS block found.");
    const num = (k, d) => { if (hdr[k] === undefined) return d; const v = parseFloat(String(hdr[k]).replace(/[Dd]/g, 'E')); return isNaN(v) ? d : v; };
    const xfactor = num('XFACTOR', 1) || 1, yfactor = num('YFACTOR', 1) || 1;
    const [kind, form] = block;
    let rawX = [], rawY = [];
    if (kind === 'XYPOINTS' || kind === 'PEAK TABLE' || kind === 'DATA TABLE' || form.includes('XY..XY')) {
        const matches = dataLines.join(' ').match(/[-+]?\d*\.?\d+(?:[EeDd][-+]?\d+)?/g) || [];
        const pairs = Math.floor(matches.length / 2);
        if (pairs < 2) throw new Error("Too few data points in JCAMP file.");
        for (let i = 0; i < pairs * 2; i += 2) {
            rawX.push(parseFloat(matches[i].replace(/[Dd]/g, 'E')) * xfactor);
            rawY.push(parseFloat(matches[i + 1].replace(/[Dd]/g, 'E')) * yfactor);
        }
    } else {
        const hasAsdf = dataLines.some(ln => /[@A-CF-Za-cf-z%]/.test(ln));
        const ys = []; let prevDif = false;
        for (const raw of dataLines) {
            const toks = _asdfTokenize(raw, hasAsdf);
            if (!toks.length) continue;
            let [lineYs, endedDif] = _asdfExpand(toks.slice(1));
            if (prevDif && ys.length && lineYs.length && Math.abs(lineYs[0] - ys[ys.length - 1]) <= Math.max(1e-6, 1e-4 * Math.abs(ys[ys.length - 1]))) {
                lineYs = lineYs.slice(1);
            }
            for (let k = 0; k < lineYs.length; k++) ys.push(lineYs[k]);
            prevDif = endedDif;
        }
        if (ys.length < 2) throw new Error("No numeric data parsed from JCAMP file.");
        rawY = ys.map(v => v * yfactor);
        const n = rawY.length;
        const firstx = num('FIRSTX', null), lastx = num('LASTX', null), deltax = num('DELTAX', null);
        if (firstx !== null && lastx !== null && n > 1) {
            const step = (lastx - firstx) / (n - 1);
            for (let k = 0; k < n; k++) rawX.push(firstx + k * step);
        } else if (firstx !== null && deltax !== null) {
            for (let k = 0; k < n; k++) rawX.push(firstx + k * deltax);
        } else {
            for (let k = 0; k < n; k++) rawX.push(k);
        }
    }
    const idx = [];
    for (let i = 0; i < rawX.length; i++) if (isFinite(rawX[i]) && isFinite(rawY[i])) idx.push(i);
    idx.sort((a, b) => rawX[a] - rawX[b]);
    if (idx.length < 2) throw new Error("Fewer than 2 finite points in JCAMP file.");
    const angles = idx.map(i => rawX[i]), intensities = idx.map(i => rawY[i]);
    const baseId = filename.replace(/\.[^.]+$/, '') || filename;
    let label = (hdr.TITLE || '').trim() || baseId;
    const dtype = (hdr['DATA TYPE'] || '').trim().toUpperCase();
    const expectedTag = (typeof APP_CONFIG !== 'undefined' && APP_CONFIG.jcampExpectedType) || 'RAMAN';
    if (dtype && !expectedTag.split('|').some(t => dtype.includes(t))) label += ` [${dtype}]`;
    return { angles, intensities, label };
}

function parseTwoColumn(text, filename) {
    const lines = text.split(/\r?\n/);
    const sampleId = filename.split('.').slice(0, -1).join('.') || filename;
    let rruffName = null, rruffId = null;
    const rawX = [], rawY = [];
    for (let i = 0; i < lines.length; i++) {
        const line = lines[i].trim(); if (!line) continue;
        if (line.startsWith('#')) {
            const m = line.match(/^#+\s*([A-Za-z ]+)\s*=\s*(.*)$/);
            if (m) {
                const key = m[1].trim().toUpperCase(), val = m[2].trim();
                if (key === 'NAMES' && val) rruffName = val;
                else if (key === 'RRUFFID' && val) rruffId = val;
            }
            continue;
        }
        let parts;
        if (line.includes(',')) parts = line.split(',');
        else if (line.includes('\t')) parts = line.split('\t');
        else if (line.includes(';')) parts = line.split(';');
        else parts = line.split(/\s+/);
        if (parts.length < 2) continue;
        const xv = parseFloat(parts[0]), yv = parseFloat(parts[1]);
        if (!isNaN(xv) && !isNaN(yv)) { rawX.push(xv); rawY.push(yv); }
    }
    if (rawX.length === 0) throw new Error("Could not parse two numeric columns (Wavenumber, Intensity).");
    const idx = rawX.map((_, i) => i).sort((a, b) => rawX[a] - rawX[b]);
    const angles = idx.map(i => rawX[i]), intensities = idx.map(i => rawY[i]);
    const label = rruffName ? (`RRUFF: ${rruffName}` + (rruffId ? ` (${rruffId})` : "")) : sampleId;
    return { angles, intensities, label };
}

function specEntryXY(rec) {
    if (rec.x && rec.x.length) return { x: Array.from(rec.x), y: Array.from(rec.y) };
    const peaks = rec.peaks || [];
    if (!peaks.length) return { x: [], y: [] };
    const inten = (rec.intensities && rec.intensities.length === peaks.length) ? rec.intensities : null;
    let pmin = Infinity, pmax = -Infinity;
    for (let k = 0; k < peaks.length; k++) {
        const p = peaks[k];
        if (p < pmin) pmin = p;
        if (p > pmax) pmax = p;
    }
    const sigma = 8.0, step = 1.0, pad = 6 * sigma;
    const xMin = Math.max(0, Math.floor(pmin - pad));
    const xMax = Math.ceil(pmax + pad);
    const n = Math.max(2, Math.floor((xMax - xMin) / step) + 1);
    const x = new Array(n);
    const y = new Float64Array(n);
    for (let i = 0; i < n; i++) x[i] = xMin + i * step;
    const invS2 = 1 / (sigma * sigma);
    for (let k = 0; k < peaks.length; k++) {
        const p = peaks[k], h = inten ? inten[k] : 1.0;
        const lo = Math.max(0, Math.floor((p - pad - xMin) / step));
        const hi = Math.min(n - 1, Math.ceil((p + pad - xMin) / step));
        for (let i = lo; i <= hi; i++) {
            const dx = x[i] - p;
            y[i] += h * Math.exp(-(dx * dx) * invS2);
        }
    }
    let mx = 0;
    for (let i = 0; i < n; i++) if (y[i] > mx) mx = y[i];
    const yy = new Array(n);
    if (mx > 0) { for (let i = 0; i < n; i++) yy[i] = (y[i] / mx) * 100; }
    else { for (let i = 0; i < n; i++) yy[i] = 0; }
    return { x, y: yy };
}

const SDBS_SEARCH_URL = "https://sdbs.db.aist.go.jp/sdbs/cgi-bin/cre_index.cgi";
function sdbsLookup() {
    const statusEl = document.getElementById('sdbs-status');
    const q = document.getElementById('db-query').value.trim();
    const specKind = APP_CONFIG.sdbsSpectrumKind || "spectrum";
    window.open(SDBS_SEARCH_URL, '_blank', 'noopener');
    if (q && navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(q).then(
            () => { statusEl.innerText = `Opened SDBS — "${q}" copied to your clipboard. Save the ${specKind} as JCAMP-DX, then load the .jdx.`; },
            () => { statusEl.innerText = `Opened SDBS. Search for "${q}", save the ${specKind} as JCAMP-DX, then load the .jdx.`; });
    } else {
        statusEl.innerText = `Opened SDBS. Save a ${specKind} as JCAMP-DX, then load the .jdx here.`;
    }
}
