const VERSION_TAG = "raman-v2026.07.29.2";
const HOST_LIBRARY_URL = "rruff_raman_library.h5";
const IDB_NAME = "ramanPlotter", IDB_STORE = "rruff", IDB_KEY = "library_h5";
const PEAKID_BIN_W = 1.0;
const PEAKID_UNIT = 'cm⁻¹';
const PEAKID_DEF_TOL = 12;

const APP_CONFIG = {
    fileInputId: 'raman-files',
    hasAdjust: true,
    defaultOffsetStep: 100,
    checkboxTogglesVisibility: true,
    codFallbackUrl: false,
    defaultLibSource: 'ROD',
    libHostUrl: 'rod_raman_library.h5',
    libIdbIndexKey: 'rod_lib_index',
    libKeyPrefix: 'rod_lib_',
    libServerPrefix: 'rod_lib_server_',
    urlParam: 'rodlib',
    countNoun: 'spectra',
    peakWord: 'band',
    peakAxis: 'Raman shift',
    matchUnit: 'cm⁻¹',
    noLayersText: 'No Spectra Loaded',
    statusPrefix: 'Active spectra loaded',
    chartTitle: 'Raman Spectra',
    xAxisTitle: 'Raman shift (cm⁻¹)',
    yAxisTitle: 'Intensity (counts)',
    placeholderXRange: [0, 3500],
    placeholderYRange: [0, 3000],
    placeholderText: 'No spectra loaded. Use the control panel to browse files.',
    reverseX: false,
    hoverTemplate: '%{y:.1f} counts<extra></extra>',
    cursorInit: 'Cursor Position: Raman shift = --',
    cursorDecimals: 2,
    cursorUnit: ' cm⁻¹',
    normDefault: 10,
    fitInitWidth: 10.0,
    fitMinWidth: 0.3,
    fitDecimals: 2,
    fitUnitSuffix: '',
    csvHeader: 'Raman shift (cm-1),Intensity (counts)',
    csvPrefix: 'raman',
    jcampExpectedType: 'RAMAN',
    sdbsSpectrumKind: 'Raman spectrum',
};

const FILE_PICKER_TYPES = [
    { description: "Raman Datasets (.h5 .xml .jdx .txt .csv .dat .asc)", accept: { "application/octet-stream": [".h5", ".hdf5", ".xml", ".jdx", ".dx", ".jcm", ".txt", ".csv", ".dat", ".asc"] } },
    { description: "HORIBA LabSpec HDF5 (.h5, .hdf5)", accept: { "application/octet-stream": [".h5", ".hdf5"] } },
    { description: "HORIBA LabSpec XML (.xml)", accept: { "application/xml": [".xml"] } },
    { description: "JCAMP-DX (.jdx, .dx, .jcm)", accept: { "application/octet-stream": [".jdx", ".dx", ".jcm"] } },
    { description: "Text / CSV / RRUFF (.txt .csv .dat .asc)", accept: { "text/plain": [".txt", ".csv", ".dat", ".asc"] } }
];

const DB_CANDIDATE_LIBRARIES = [
    "rod_raman_library.h5", "rod_library.h5",
    "openspecy_raman.h5", "openspecy_library.h5",
    "cod_library.h5", "raman_library.h5",
    "openspecy_raman_web.h5", "rod_raman_library_web.h5"
];

function rodUrl(id) {
    if (id === undefined || id === null || id === "" || id === "\\N") return null;
    return "https://solsa.crystallography.net/rod/" + id + ".html";
}

async function recordToParsed(rec) {
    let parsed;
    if (rec.x && rec.y && rec.x.length) {
        parsed = { angles: Array.from(rec.x), intensities: Array.from(rec.y),
                   label: `RRUFF: ${rec.name}${rec.id ? ' (' + rec.id + ')' : ''}` };
    } else if (rec.file) {
        parsed = parseTwoColumn(await rec.file.text(), rec.name);
        if (!parsed.label || !parsed.label.startsWith("RRUFF")) {
            parsed.label = `RRUFF: ${rec.name}${rec.id ? ' (' + rec.id + ')' : ''}`;
        }
    } else {
        const xy = specEntryXY(rec);
        parsed = { angles: xy.x, intensities: xy.y,
                   label: `RRUFF: ${rec.name}${rec.id ? ' (' + rec.id + ')' : ''}` };
    }
    parsed.rruffName = rec.name;
    parsed.rruffId = rec.id;
    parsed.rruffUrl = rec.url || rruffUrl(rec.name, rec.id);
    return parsed;
}

function genericRecordToParsed(rec) {
    const xy = specEntryXY(rec);
    const src = rec.source || 'ROD';
    return {
        angles: xy.x, intensities: xy.y,
        label: `${src}: ${rec.name}` + (rec.id ? ` (${rec.id})` : ''),
        rruffName: rec.name, rruffId: rec.id,
        rruffUrl: rec.url || (src.toUpperCase() === 'ROD' ? rodUrl(rec.id) : (src.toUpperCase() === 'RRUFF' ? rruffUrl(rec.name, rec.id) : null))
    };
}

function handleFileSelections(event) {
    const files = event.target.files; if (!files.length) return;
    let itemsProcessed = 0;
    let historySaved = false;
    const saveOnce = function () { if (!historySaved) { saveToHistory(); historySaved = true; } };
    const finalize = function () {
        itemsProcessed++;
        if (itemsProcessed === files.length) { refreshCheckboxTargetsPanel(); updateChartCanvas(); event.target.value = ''; }
    };
    for (let i = 0; i < files.length; i++) {
        const file = files[i];
        const extension = file.name.split('.').pop().toLowerCase();
        if (extension === 'h5' || extension === 'hdf5') {
            const reader = new FileReader();
            reader.onload = function (e) {
                parseH5(e.target.result, file.name)
                    .then(function (specList) {
                        if (specList && specList.length) {
                            saveOnce();
                            specList.forEach(function (spec, si) {
                                const key = `${file.name}::${si}`;
                                if (!persistentDatasets[key]) persistentDatasets[key] = spec;
                            });
                        }
                    })
                    .catch(function (err) { alert(`Could not read ${file.name}\nReason: ${err.message}`); })
                    .finally(finalize);
            };
            reader.onerror = function () { alert(`Failed to read file: ${file.name}`); finalize(); };
            reader.readAsArrayBuffer(file);
        } else {
            const reader = new FileReader();
            reader.onload = function (e) {
                try {
                    if (extension === 'xml') {
                        const specList = parseLSXXML(e.target.result, file.name);
                        if (specList && specList.length) {
                            saveOnce();
                            specList.forEach(function (spec, si) {
                                const key = specList.length === 1 ? file.name : `${file.name}::${si}`;
                                if (!persistentDatasets[key]) persistentDatasets[key] = spec;
                            });
                        }
                    } else if (extension === 'jdx' || extension === 'dx' || extension === 'jcm') {
                        if (persistentDatasets[file.name]) { finalize(); return; }
                        const parsed = parseJCAMP(e.target.result, file.name);
                        if (parsed) { saveOnce(); persistentDatasets[file.name] = parsed; }
                    } else {
                        if (persistentDatasets[file.name]) { finalize(); return; }
                        const parsed = parseTwoColumn(e.target.result, file.name);
                        if (parsed) { saveOnce(); persistentDatasets[file.name] = parsed; }
                    }
                } catch (err) { alert(`Parsing error: ${file.name}\nReason: ${err.message}`); }
                finalize();
            };
            reader.onerror = function () { alert(`Failed to read file: ${file.name}`); finalize(); };
            reader.readAsText(file);
        }
    }
}

async function parseH5(arrayBuffer, filename) {
    const lib = await window.loadH5Wasm();
    const h5 = lib.h5, FS = lib.FS;
    const fsName = `upload_${Date.now()}_${Math.random().toString(36).slice(2)}.h5`;
    FS.writeFile(fsName, new Uint8Array(arrayBuffer));
    const spectra = [];
    let f;
    try {
        f = new h5.File(fsName, "r");
        const datas = f.get("Datas");
        if (!datas) throw new Error("Not a LabSpec .h5 file ('Datas' group missing).");
        const names = datas.keys().filter(k => k.startsWith("Data") && !k.startsWith("DataInfo"));
        names.sort((a, b) => (parseInt(a.replace(/\D/g, ""), 10) || 0) - (parseInt(b.replace(/\D/g, ""), 10) || 0));
        const usedLabels = {};
        names.forEach(name => {
            const ds = f.get("Datas/" + name);
            if (!ds || !ds.attrs) return;
            const dtype = attrToString(ds.attrs["DataType"]);
            const shape = ds.shape || [];
            if (dtype !== "Spectrum" || shape.length !== 1) return;
            if (!ds.attrs["Axis1"]) return;
            const x = Array.from(attrToArray(ds.attrs["Axis1"]));
            const y = Array.from(ds.value);
            if (x.length !== y.length) return;
            let title = attrToString(ds.attrs["Title"]) || name;
            if (usedLabels[title]) { usedLabels[title]++; title = `${title} (${usedLabels[title]})`; }
            else usedLabels[title] = 1;
            spectra.push({ angles: x, intensities: y, label: title });
        });
    } finally {
        try { if (f) f.close(); } catch (e) {}
        try { FS.unlink(fsName); } catch (e) {}
    }
    if (spectra.length === 0) throw new Error("No 1-D Raman spectra found inside this .h5 file.");
    return spectra;
}

function parseLSXXML(xmlText, filename) {
    const parser = new DOMParser();
    const doc = parser.parseFromString(xmlText, "text/xml");
    if (doc.getElementsByTagName("parsererror").length) throw new Error("Malformed XML.");
    let title = filename.split('.').slice(0, -1).join('.') || filename;
    const allLSX = doc.getElementsByTagName("LSX");
    for (let i = 0; i < allLSX.length; i++) {
        if (allLSX[i].getAttribute("Format") === "8" && allLSX[i].textContent) {
            const v = allLSX[i].textContent.trim();
            if (!v.includes(":\\") && !v.includes("/")) { title = v; break; }
        }
    }
    let xAxis = null;
    for (let i = 0; i < allLSX.length; i++) {
        if (allLSX[i].getAttribute("Format") === "6" && allLSX[i].textContent && allLSX[i].textContent.trim()) {
            xAxis = allLSX[i].textContent.trim().split(/\s+/).map(Number);
            break;
        }
    }
    const rows = [];
    const matrices = doc.getElementsByTagName("LSX_Matrix");
    for (let m = 0; m < matrices.length; m++) {
        const rowEls = matrices[m].getElementsByTagName("LSX_Row");
        for (let r = 0; r < rowEls.length; r++) {
            const txt = rowEls[r].textContent;
            if (txt && txt.trim()) rows.push(txt.trim().split(/\s+/).map(Number));
        }
    }
    if (rows.length === 0) throw new Error("No spectral data (LSX_Matrix rows) found in this XML.");
    return rows.map((y, i) => {
        const x = (xAxis && xAxis.length === y.length) ? xAxis : Array.from({ length: y.length }, (_, k) => k);
        return { angles: x, intensities: y, label: rows.length === 1 ? title : `${title} [${i}]` };
    });
}
