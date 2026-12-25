const VERSION_TAG = "ftir-v2026.07.29.2";
const HOST_LIBRARY_URL = "rruff_ir_library.h5";
const IDB_NAME = "ftirPlotter", IDB_STORE = "rruff", IDB_KEY = "library_h5";
const OPENSPECY_URL = "https://openspecy.org";
const PEAKID_BIN_W = 1.0;
const PEAKID_UNIT = 'cm⁻¹';
const PEAKID_DEF_TOL = 12;

const APP_CONFIG = {
    fileInputId: 'ftir-files',
    hasAdjust: true,
    defaultOffsetStep: 0.1,
    checkboxTogglesVisibility: true,
    codFallbackUrl: false,
    defaultLibSource: 'Library',
    libHostUrl: 'openspecy_ftir.h5',
    libIdbIndexKey: 'spec_lib_index',
    libKeyPrefix: 'spec_lib_',
    libServerPrefix: 'spec_lib_server_',
    urlParam: 'lib',
    countNoun: 'spectra',
    peakWord: 'band',
    peakAxis: 'Wavenumber',
    matchUnit: 'cm⁻¹',
    noLayersText: 'No Spectra Loaded',
    statusPrefix: 'Active spectra loaded',
    chartTitle: 'FTIR Spectra',
    xAxisTitle: 'Wavenumber (cm⁻¹)',
    yAxisTitle: 'Absorbance',
    placeholderXRange: [4000, 400],
    placeholderYRange: [0, 1],
    placeholderText: 'No spectra loaded. Use the control panel to browse files.',
    reverseX: true,
    hoverTemplate: '%{y:.4f} abs.<extra></extra>',
    cursorInit: 'Cursor Position: Wavenumber = --',
    cursorDecimals: 2,
    cursorUnit: ' cm⁻¹',
    normDefault: 10,
    fitInitWidth: 10.0,
    fitMinWidth: 0.3,
    fitDecimals: 2,
    fitUnitSuffix: '',
    csvHeader: 'Wavenumber (cm-1),Absorbance',
    csvPrefix: 'ftir',
    jcampExpectedType: 'INFRARED|IR',
    sdbsSpectrumKind: 'FT-IR spectrum',
};

const FILE_PICKER_TYPES = [
    { description: "FTIR Datasets (.jdx .dx .csv .txt .dat .asc)", accept: { "application/octet-stream": [".jdx", ".dx", ".jcm", ".csv", ".txt", ".dat", ".asc"] } },
    { description: "JCAMP-DX (.jdx, .dx, .jcm)", accept: { "application/octet-stream": [".jdx", ".dx", ".jcm"] } },
    { description: "Text / CSV / RRUFF (.csv .txt .dat .asc)", accept: { "text/plain": [".csv", ".txt", ".dat", ".asc"] } }
];

const DB_CANDIDATE_LIBRARIES = [
    "openspecy_ftir.h5", "openspecy_library.h5",
    "ftir_library.h5",
    "ir_library.h5", "openspecy_ir.h5",
    "openspecy_ftir_web.h5"
];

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
    const src = rec.source || 'Library';
    return {
        angles: xy.x, intensities: xy.y,
        label: `${src}: ${rec.name}` + (rec.id ? ` (${rec.id})` : ''),
        rruffName: rec.name, rruffId: rec.id,
        rruffUrl: rec.url || (src.toUpperCase() === 'RRUFF' ? rruffUrl(rec.name, rec.id) : OPENSPECY_URL)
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
        const reader = new FileReader();
        reader.onload = function (e) {
            try {
                if (persistentDatasets[file.name]) { finalize(); return; }
                const parsed = (extension === 'jdx' || extension === 'dx' || extension === 'jcm')
                    ? parseJCAMP(e.target.result, file.name)
                    : parseTwoColumn(e.target.result, file.name);
                if (parsed) { saveOnce(); persistentDatasets[file.name] = parsed; }
            } catch (err) { alert(`Parsing error: ${file.name}\nReason: ${err.message}`); }
            finalize();
        };
        reader.onerror = function () { alert(`Failed to read file: ${file.name}`); finalize(); };
        reader.readAsText(file);
    }
}
