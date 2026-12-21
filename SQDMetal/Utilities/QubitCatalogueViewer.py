"""Desktop viewer for a QubitCatalogue: browse the simulated qubits, see their geometry, simulated and
derived parameters, and copy their options into a SQDMetal / Qiskit Metal design.

Run it with:
    python -m SQDMetal.Utilities.QubitCatalogueViewer /path/to/qubit_catalogue [--zoom 0.85]

or from a notebook (opens in its own process and returns at once, so the kernel stays free):
    from SQDMetal.Utilities.QubitCatalogueViewer import launch
    launch("/path/to/qubit_catalogue")

or in this process (blocks until the window is closed):
    from SQDMetal.Utilities.QubitCatalogueViewer import QubitCatalogueViewer
    QubitCatalogueViewer("/path/to/qubit_catalogue").run()

View > Zoom (Cmd/Ctrl + =, -, 0) scales the text; the last zoom is remembered.
The viewer only reads the catalogue (apart from collect() rewriting catalogue.csv, as the notebooks do,
and the archive / restore buttons, which move entry folders).
"""
import argparse
import base64
import importlib
import io
import json
import pkgutil
import subprocess
import sys
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from qiskit_metal import Dict, designs

from SQDMetal.Utilities.QubitCatalogue import QubitCatalogue, _flatten, _merge, _plain


# ---------------------------------------------------------------------- #
# Helpers (no GUI; used by the viewer and testable on their own)
def options_to_code(options, indent=4, _level=0):
    """Formats (nested) qubit options as Python code, e.g.
    Dict(
        pad_gap="85.0um",
        connection_pads=Dict(
            readout=Dict(pad_gap="5.0um"),
        ),
    )"""
    pad = " " * indent * (_level + 1)
    lines = ["Dict("]
    for k, v in options.items():
        if isinstance(v, dict):
            v = options_to_code(v, indent, _level + 1) if v else "Dict()"
        else:
            v = json.dumps(v) if isinstance(v, str) else repr(v)
        name = k if str(k).isidentifier() else None
        lines.append(f"{pad}{name}={v}," if name else f'{pad}**{{{json.dumps(k)}: {v}}},')
    lines.append(" " * indent * _level + ")")
    return "\n".join(lines)


def qubit_class(name):
    """The qubit component class called `name` (SQDMetal.Comps.Qubits first, then Qiskit Metal's library)."""
    mod = importlib.import_module("SQDMetal.Comps.Qubits")
    if hasattr(mod, name):
        return getattr(mod, name)
    import qiskit_metal.qlibrary.qubits as qq
    for info in pkgutil.walk_packages(qq.__path__, qq.__name__ + "."):
        try:
            m = importlib.import_module(info.name)
        except Exception:
            continue
        if hasattr(m, name):
            return getattr(m, name)
    raise ValueError(f"Qubit class '{name}' not found.")


def entry_options(record, scope="catalogue"):
    """Qubit options of a catalogue entry (its variant.json record).
        scope = 'swept'     - only what was varied (differs from the catalogue's base options)
                'catalogue' - base options + swept options, as simulated (unlisted options are the
                              qubit class's defaults)
                'complete'  - every option, the class defaults included"""
    spec = record["spec"]
    if scope == "swept":
        return Dict(spec.get("variant", {}))
    opts = Dict(spec["qubit"])
    for k in ("pos_x", "pos_y", "orientation"):
        opts.pop(k, None)
    if scope == "catalogue":
        return opts
    if scope == "complete":
        cls = qubit_class(spec["cell"].get("qubit_class", "TransmonTaperedInsets"))
        defaults = cls.get_template_options(designs.DesignPlanar({}, overwrite_enabled=True))
        out = Dict(_plain(_merge(defaults, opts)))
        for k in ("pos_x", "pos_y", "orientation", "chip", "layer"):
            out.pop(k, None)
        # template connection pads hold the defaults for every pad; only the real pads are kept
        pads = out.get("connection_pads", Dict())
        tmpl = out.pop("_default_connection_pads", Dict())
        out["connection_pads"] = Dict({n: Dict(_plain(_merge(tmpl, p))) for n, p in pads.items()})
        return out
    raise ValueError(f"Unknown scope '{scope}'.")


def build_cell(record):
    """Rebuilds the unit cell of a catalogue entry for display. Returns (design, qubit_name).
    Entries imported from a full chip (cell.builder != 'default') are shown as the qubit alone."""
    cell = record["spec"]["cell"]
    own_cell = cell.get("builder", "default") == "default"
    cat = QubitCatalogue.__new__(QubitCatalogue)       # no catalogue folder needed to build a cell
    cat.base_options, cat.cell_builder = Dict(), None
    cat.qubit_class = qubit_class(cell.get("qubit_class", "TransmonTaperedInsets"))
    cat.readout_pin = cell.get("readout_pin", "") if own_cell else ""
    cat.stub_length = cell.get("stub_length", "300um")
    cat.cpw_width, cat.cpw_gap = cell.get("cpw_width", "") or "", cell.get("cpw_gap", "") or ""
    cat.cell_size = cell.get("cell_size", "2mm") if own_cell else "3mm"
    design, qname, _ = cat.make_unit_cell(entry_options(record, "catalogue"))
    return design, qname


def derived_params(E_C_GHz, f01_GHz=None, f_r_GHz=None, g_MHz=None, J_c_uA_um2=None, jj_bottom_nm=40,
                   jj_configuration="single"):
    """Junction and dispersive parameters for a qubit with charging energy E_C_GHz at f01_GHz:
    E_J, L_J, E_J/E_C, anharmonicity (numerical levels); junction width/area for J_c; and, given f_r and
    g, the detuning and chi (Koch et al.). Missing inputs leave their outputs out."""
    from SQDMetal.Utilities.SingleQubitCells import SingleQubitCells
    out = {}
    if not f01_GHz:
        return out
    j = SingleQubitCells.junction_for(f01_GHz, E_C_GHz)
    out.update(E_J_GHz=j["E_J_GHz"], E_J_over_E_C=j["E_J_over_E_C"], L_J_nH=j["L_J_nH"], alpha_MHz=j["alpha_MHz"])
    if J_c_uA_um2:
        from SQDMetal.Comps import Junctions
        w, a = Junctions.get_square_JJ_width(J_C_uA_um2=J_c_uA_um2, bottom_layer_thickness_nm=jj_bottom_nm,
                                             target_LJ_nH=[j["L_J_nH"]], configuration=jj_configuration,
                                             rounding=False)
        out.update(jj_width_um=float(np.atleast_1d(w)[0]), jj_area_um2=float(np.atleast_1d(a)[0]))
    if f_r_GHz:
        delta, alpha = f01_GHz - f_r_GHz, j["alpha_MHz"] * 1e-3
        out["delta_GHz"] = delta
        if g_MHz:
            g = g_MHz * 1e-3
            out["chi_MHz"] = g ** 2 / delta * alpha / (delta + alpha) * 1e3
    return out


def _jj_width_um(L_J_nH, J_c_uA_um2, jj_bottom_nm=40, jj_configuration="single"):
    from SQDMetal.Comps import Junctions
    w, a = Junctions.get_square_JJ_width(J_C_uA_um2=J_c_uA_um2, bottom_layer_thickness_nm=jj_bottom_nm,
                                         target_LJ_nH=[L_J_nH], configuration=jj_configuration, rounding=False)
    return float(np.atleast_1d(w)[0]), float(np.atleast_1d(a)[0])


def ec_limits(f01_GHz, min_EJ_EC=None, min_jj_width_um=None, J_c_uA_um2=None, jj_bottom_nm=40,
              jj_configuration="single"):
    """Largest E_C (GHz) a transmon at f01_GHz may have: E_J/E_C >= min_EJ_EC, and a junction no narrower than
    min_jj_width_um at J_c (a larger E_C needs a smaller E_J, i.e. a lower E_J/E_C and a smaller junction).
    Returns dict(ratio=..., jj=...) with the limit from each constraint given (levels solved numerically)."""
    from scipy.optimize import brentq
    from SQDMetal.Utilities.SingleQubitCells import SingleQubitCells
    lo, hi = 0.005, f01_GHz / 3
    junction = lambda ec: SingleQubitCells.junction_for(f01_GHz, ec)
    out = {}
    if min_EJ_EC:
        f = lambda ec: junction(ec)["E_J_over_E_C"] - min_EJ_EC
        if f(lo) < 0:
            raise ValueError(f"E_J/E_C >= {min_EJ_EC} is out of reach at f01 = {f01_GHz} GHz.")
        out["ratio"] = brentq(f, lo, hi, xtol=1e-9) if f(hi) < 0 else hi
    if min_jj_width_um and J_c_uA_um2:
        L_max = brentq(lambda L: _jj_width_um(L, J_c_uA_um2, jj_bottom_nm, jj_configuration)[0] - min_jj_width_um,
                       1e-3, 1e5, xtol=1e-9)
        f = lambda ec: junction(ec)["L_J_nH"] - L_max
        if f(lo) > 0:
            raise ValueError(f"A {min_jj_width_um} um junction is out of reach at f01 = {f01_GHz} GHz.")
        out["jj"] = brentq(f, lo, hi, xtol=1e-9) if f(hi) > 0 else hi
    return out


def design_targets(f_r_GHz, f01_GHz=None, delta_GHz=None, chi_MHz=None, g_MHz=None, E_C_GHz=None,
                   min_EJ_EC=None, min_jj_width_um=None, J_c_uA_um2=None, ec_margin_pct=0.0, jj_bottom_nm=40,
                   jj_configuration="single"):
    """Qubit parameters needed for a target: the readout resonator f_r_GHz; f01_GHz or the detuning
    delta_GHz = f01 - f_r; the dispersive shift chi_MHz or the coupling g_MHz; and E_C_GHz, or (E_C_GHz None)
    the largest E_C the limits allow (min_EJ_EC; min_jj_width_um at J_c_uA_um2), less ec_margin_pct.
    E_J, L_J, E_J/E_C and the anharmonicity come from the numerically solved levels
    (SingleQubitCells.junction_for), g <-> chi from Koch et al., chi = g^2 / delta * alpha / (delta + alpha),
    and C_sigma = e^2 / (2 h E_C) (the catalogue's E_C). Returns a dict; 'violates' lists broken limits."""
    if (f01_GHz is None) == (delta_GHz is None):
        raise ValueError("Give exactly one of f01 and Δ.")
    if (chi_MHz is None) == (g_MHz is None):
        raise ValueError("Give exactly one of χ and g.")
    f01 = f01_GHz if f01_GHz is not None else f_r_GHz + delta_GHz
    if f01 <= 0:
        raise ValueError(f"f01 = {f01:g} GHz: Δ is too negative for f_r = {f_r_GHz:g} GHz.")
    delta = f01 - f_r_GHz
    if abs(delta) < 1e-9:
        raise ValueError("f01 = f_r: the dispersive formulas need a detuning.")
    limits = ec_limits(f01, min_EJ_EC, min_jj_width_um, J_c_uA_um2, jj_bottom_nm, jj_configuration)
    out = dict(f_r_GHz=f_r_GHz, f01_GHz=f01, delta_GHz=delta)
    out.update({f"E_C_limit_{k}_GHz": v for k, v in limits.items()})
    if E_C_GHz is None:
        if not limits:
            raise ValueError("Give E_C, or a limit to take it from (min E_J/E_C, or min JJ width with J_c).")
        binding = min(limits, key=limits.get)
        E_C_GHz = limits[binding] * (1 - ec_margin_pct / 100)
        out["E_C_from"] = {"ratio": "E_J/E_C limit", "jj": "junction-size limit"}[binding] + \
            (f" − {ec_margin_pct:g} %" if ec_margin_pct else "")
    else:
        out["E_C_from"] = "given"
    out["violates"] = [{"ratio": f"E_J/E_C >= {min_EJ_EC}", "jj": f"JJ width >= {min_jj_width_um} um"}[k]
                       for k, v in limits.items() if E_C_GHz > v * (1 + 1e-9)]
    from SQDMetal.Utilities.SingleQubitCells import SingleQubitCells
    j = SingleQubitCells.junction_for(f01, E_C_GHz)
    alpha = j["alpha_MHz"] * 1e-3
    e, h = 1.602176634e-19, 6.62607015e-34
    out.update(E_C_GHz=E_C_GHz, E_J_GHz=j["E_J_GHz"], E_J_over_E_C=j["E_J_over_E_C"], L_J_nH=j["L_J_nH"],
               alpha_MHz=j["alpha_MHz"], C_sigma_fF=e ** 2 / (2 * h * E_C_GHz * 1e9) * 1e15)
    if J_c_uA_um2:
        out["jj_width_um"], out["jj_area_um2"] = _jj_width_um(j["L_J_nH"], J_c_uA_um2, jj_bottom_nm, jj_configuration)
    factor = alpha / (delta * (delta + alpha))           # chi = g^2 * factor (GHz)
    if chi_MHz is not None:
        g2 = chi_MHz * 1e-3 / factor
        if g2 <= 0:
            raise ValueError(f"χ = {chi_MHz:g} MHz has the wrong sign for Δ = {delta:g} GHz and α = {alpha * 1e3:.0f} MHz "
                             f"(χ {'< 0' if factor < 0 else '> 0'} here).")
        out.update(chi_MHz=chi_MHz, g_MHz=np.sqrt(g2) * 1e3)
    else:
        out.update(g_MHz=g_MHz, chi_MHz=(g_MHz * 1e-3) ** 2 * factor * 1e3)
    return out


def g_from_capacitances(caps, f01_GHz, f_r_GHz, C_J_fF=0.0):
    """g/2π (MHz) of entries to a half-wave resonator at f_r_GHz with the qubit at f01_GHz, from their simulated
    capacitances (columns or keys C1_ground_fF, C2_ground_fF, C1_readout_fF, C2_readout_fF, C12_fF; arrays work).
    The same expression QubitCatalogue.params() gets from FloatingTransmonDesigner with every capacitance fixed,
    without the optimiser (so a whole table takes milliseconds). NaN where there is no readout conductor."""
    from SQDMetal.Utilities.QubitDesigner import FloatingTransmonDesigner, ResonatorHalfWave
    res = ResonatorHalfWave(f_r_GHz * 1e9)
    d = FloatingTransmonDesigner(res)
    get = lambda k: np.asarray(caps[k], float) * 1e-15 if k in caps else np.nan
    q1, q2, g1, g2 = get("C1_ground_fF"), get("C2_ground_fF"), get("C1_readout_fF"), get("C2_readout_fF")
    cj = get("C12_fF") + C_J_fF * 1e-15
    with np.errstate(all="ignore"):
        g = np.abs(d._g_hertz(d._eff_Cg(q1, q2, g1, g2), d._eff_Cq(q1, q2, g1, g2) + cj, f01_GHz * 1e9,
                              res.get_res_capacitance(), res.get_res_inductance())) * 1e-6
    return np.where((np.nan_to_num(g1) + np.nan_to_num(g2)) > 0, g, np.nan)


def target_miss(E_C_GHz, g_MHz, target):
    """How far an entry is from design_targets() output: root-sum-square of the relative E_C and g errors (%);
    the g term is left out when g is NaN (no readout conductor)."""
    e = (np.asarray(E_C_GHz, float) / target["E_C_GHz"] - 1) * 100
    g = (np.asarray(g_MHz, float) / target["g_MHz"] - 1) * 100
    return np.sqrt(e ** 2 + np.where(np.isnan(g), 0.0, g ** 2))


_NOT_OPTIONS = QubitCatalogue._META_COLUMNS | set(QubitCatalogue.RESULT_COLUMNS) | {"E_C_MHz", "_label"}


def option_columns(table):
    """Columns of a collected catalogue table that describe a variant: qubit options, cell, mesh and solver
    settings (not results, sources, or the *_um copies of lengths)."""
    return [c for c in table.columns if c not in _NOT_OPTIONS and not c.startswith(("source.", "result."))
            and not c.endswith("_um")]


def _same(table, col, value):
    """Rows of `table` whose `col` equals `value` (lengths compared in um, numbers approximately; a missing
    value only matches missing)."""
    s = table[col]
    if value is None or (isinstance(value, float) and np.isnan(value)) or (isinstance(value, str) and value == ""):
        return s.isna() | (s.astype(str) == "")
    um = QubitCatalogue._to_um(value)
    if um is not None and f"{col}_um" in table:
        return pd.Series(np.isclose(table[f"{col}_um"].astype(float), um), index=table.index)
    if isinstance(value, (int, float, np.number)) and not isinstance(value, bool) and pd.api.types.is_numeric_dtype(s):
        return pd.Series(np.isclose(s.astype(float), float(value)), index=table.index)
    return s.astype(str) == str(value)


def matching_rows(table, ref_key, vary=()):
    """Simulated rows identical to entry `ref_key` in every option and setting except those in `vary`."""
    ref = table.set_index("key").loc[ref_key]
    t = table[table["status"] == "done"]
    for col in option_columns(table):
        if col not in vary:
            t = t[_same(t, col, ref[col])]
    return t


def linked_candidates(table, ref_key, param):
    """Length options that change together with `param` among the entries that otherwise match `ref_key`
    (an exact linear relation, e.g. pocket_width = pad_width + 200 um in a design sweep). They have to be
    allowed to vary (and are interpolated too) when finding a geometry along `param`."""
    out = []
    for col in option_columns(table):
        if col == param or f"{col}_um" not in table:
            continue
        rows = matching_rows(table, ref_key, {param, col}).dropna(subset=[f"{param}_um", f"{col}_um"])
        x, y = rows[f"{param}_um"].to_numpy(float), rows[f"{col}_um"].to_numpy(float)
        if len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
            continue
        k = np.polyfit(x, y, 1)
        if np.max(np.abs(np.polyval(k, x) - y)) < 0.05:
            out.append(col)
    return out


def find_geometry(table, ref_key, param, target_EC_GHz, linked=()):
    """Value of the length option `param` giving E_C = target_EC_GHz, keeping everything else as in entry
    `ref_key`, by linear interpolation of the catalogue's simulated points (repeated geometries averaged).
    Options in `linked` may vary with `param`; each is interpolated linearly against it. Outside the
    simulated range the two nearest points are extrapolated (flagged).
    Returns dict(param, value_um, extrapolated, points (DataFrame param_um/E_C_GHz), linked {name: um}, keys)."""
    col = f"{param}_um"
    if col not in table:
        raise ValueError(f"'{param}' is not a length option of the catalogue.")
    rows = matching_rows(table, ref_key, {param, *linked}).dropna(subset=[col, "E_C_GHz"])
    pts = rows.groupby(col)["E_C_GHz"].mean()
    if len(pts) < 2:
        raise ValueError(f"Need at least two simulated values of {param} with everything else as in {ref_key} "
                         f"(found {len(pts)}). Allow linked options to vary, or simulate more points.")
    x, ec = pts.index.to_numpy(float), pts.to_numpy(float)
    if not (np.all(np.diff(ec) > 0) or np.all(np.diff(ec) < 0)):
        raise ValueError(f"E_C is not monotonic in {param} over the matching entries "
                         f"({', '.join(f'{a:g}: {b * 1e3:.1f}' for a, b in zip(x, ec))} um: MHz).")
    inside = ec.min() <= target_EC_GHz <= ec.max()
    if inside:
        order = np.argsort(ec)
        value = float(np.interp(target_EC_GHz, ec[order], x[order]))
    else:
        i, j = np.argsort(np.abs(ec - target_EC_GHz))[:2]
        value = float(x[i] + (target_EC_GHz - ec[i]) * (x[j] - x[i]) / (ec[j] - ec[i]))
    lk = {}
    for name in linked:
        r = rows.dropna(subset=[f"{name}_um"])
        k = np.polyfit(r[col].astype(float), r[f"{name}_um"].astype(float), 1) if r[col].nunique() > 1 else None
        lk[name] = float(np.polyval(k, value)) if k is not None else float(r[f"{name}_um"].iloc[0])
    return dict(param=param, value_um=value, extrapolated=not inside, linked=lk, keys=list(rows["key"]),
                points=pd.DataFrame({"param_um": x, "E_C_GHz": ec}))


def geometry_outlines(design):
    """(metal, etched) shapely geometries of a design, in design units."""
    from SQDMetal.Utilities.QiskitShapelyRenderer import QiskitShapelyRenderer
    gsdf = QiskitShapelyRenderer(design=design, canvas=None, logger=None).get_net_coordinates(resolution=4)
    return list(gsdf.loc[~gsdf["subtract"], "geometry"]), list(gsdf.loc[gsdf["subtract"], "geometry"])


def _plot_outline(ax, geoms, **kw):
    for g in geoms:
        parts = getattr(g, "geoms", [g])
        for p in parts:
            line = p.exterior if hasattr(p, "exterior") else p
            xs, ys = line.xy
            ax.plot(xs, ys, **kw)
            kw.pop("label", None)


def entry_label(row):
    """Short tag of a catalogue row: the design it belongs to, or where it was imported from."""
    def val(col):
        v = row.get(col)
        return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
    if val("result.design"):
        return val("result.design") + (" *" if str(row.get("result.selected")) == "True" else "")
    if val("source.design"):
        return "/".join(x for x in (val("source.design"), val("source.qubit")) if x)
    return ""


APP_NAME = "SQD Qcat"


def make_icon(size=512):
    """The app icon (a PIL image): "SQD" over a transmon (two pads and a junction) over "Qcat"."""
    from PIL import Image, ImageDraw, ImageFont

    s = size / 512
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # macOS-style rounded square, with a little margin as the system icons have
    d.rounded_rectangle([int(24 * s), int(24 * s), int(488 * s), int(488 * s)], radius=int(100 * s), fill="#17324f")
    bold = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"

    def text(y, txt, px, colour):
        try:
            font = ImageFont.truetype(str(bold), int(px * s))
        except OSError:
            font = ImageFont.load_default()
        w = d.textlength(txt, font=font)
        d.text(((size - w) / 2, y * s), txt, font=font, fill=colour)

    text(52, "SQD", 118, "white")
    # transmon: two gold pads facing each other, joined by a thin junction lead
    gold = "#f2b134"
    d.rounded_rectangle([int(110 * s), int(208 * s), int(402 * s), int(248 * s)], radius=int(8 * s), fill=gold)
    d.rounded_rectangle([int(110 * s), int(284 * s), int(402 * s), int(324 * s)], radius=int(8 * s), fill=gold)
    d.rectangle([int(250 * s), int(248 * s), int(262 * s), int(284 * s)], fill=gold)
    d.rectangle([int(238 * s), int(261 * s), int(274 * s), int(271 * s)], fill="#e8553e")     # the junction
    text(338, "Qcat", 100, "#8fd0ff")
    return img


def _set_mac_app_name(name):
    """Names the app in the macOS menu bar (otherwise 'Python'); must run before the first tk.Tk()."""
    if sys.platform != "darwin":
        return
    try:
        from Foundation import NSBundle
        bundle = NSBundle.mainBundle()
        info = bundle.localizedInfoDictionary() or bundle.infoDictionary()
        if info is not None:
            info["CFBundleName"] = name
    except Exception:
        pass


def _prefs_file():
    return Path.home() / ".config" / "sqdmetal" / "qubit_catalogue_viewer.json"


def _load_prefs():
    try:
        return json.loads(_prefs_file().read_text())
    except Exception:
        return {}


def _save_prefs(**prefs):
    try:
        p = _prefs_file()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({**_load_prefs(), **prefs}, indent=1))
    except Exception:
        pass


def launch(catalogue_dir=None, zoom=None):
    """Opens the viewer in its own process and returns at once (the subprocess.Popen), so a notebook kernel
    stays free. zoom: text scale (e.g. 0.85); None uses the last zoom you set in the viewer."""
    cmd = [sys.executable, "-m", "SQDMetal.Utilities.QubitCatalogueViewer"]
    if catalogue_dir is not None:
        cmd.append(str(catalogue_dir))
    if zoom is not None:
        cmd += ["--zoom", str(zoom)]
    return subprocess.Popen(cmd)


# ---------------------------------------------------------------------- #
# GUI
class QubitCatalogueViewer:
    COLUMNS = [  # (table column, heading, width, format)
        ("key", "key", 110, "{}"),
        ("_label", "design / source", 150, "{}"),
        ("status", "status", 70, "{}"),
        ("E_C_MHz", "E_C (MHz)", 80, "{:.2f}"),
        ("C_sigma_fF", "C_Σ (fF)", 75, "{:.2f}"),
        ("result.g_MHz", "g (MHz)", 70, "{:.1f}"),
        ("_miss", "miss (%)", 65, "{:.1f}"),
        ("_g_t", "g @ target", 75, "{:.1f}"),
        ("pad_gap_um", "pad gap", 65, "{:g}"),
        ("pad_width_um", "pad width", 75, "{:g}"),
        ("pocket_width_um", "pocket w", 70, "{:g}"),
        ("pocket_height_um", "pocket h", 70, "{:g}"),
        ("connection_pads.readout.pad_gap_um", "cpl gap", 60, "{:g}"),
        ("connection_pads.readout.pad_width_um", "cpl width", 70, "{:g}"),
        ("swept", "swept options", 300, "{}"),
    ]
    SCOPES = {"Catalogue options": "catalogue", "Swept only": "swept", "Complete (with class defaults)": "complete"}

    DEFAULT_ZOOM = 0.85
    ZOOM_LIMITS = (0.5, 2.0)
    TK_FONTS = ("TkDefaultFont", "TkTextFont", "TkHeadingFont", "TkMenuFont", "TkFixedFont", "TkCaptionFont",
                "TkSmallCaptionFont", "TkIconFont", "TkTooltipFont")

    def __init__(self, catalogue_dir=None, zoom=None):
        _set_mac_app_name(APP_NAME)
        self.root = tk.Tk(className="Qcat")
        self.root.title(f"{APP_NAME}: qubit catalogue")
        self.root.geometry("1500x950")
        try:
            buf = io.BytesIO()
            make_icon(256).save(buf, format="PNG")
            self._icon = tk.PhotoImage(data=base64.b64encode(buf.getvalue()))
            self.root.iconphoto(True, self._icon)       # window and (macOS) dock icon
        except Exception:
            pass
        self._init_fonts()
        self.zoom = None
        zoom = zoom if zoom is not None else _load_prefs().get("zoom", self.DEFAULT_ZOOM)
        if catalogue_dir is None:
            catalogue_dir = filedialog.askdirectory(title="Qubit catalogue folder")
            if not catalogue_dir:
                self.root.destroy()
                raise SystemExit("No catalogue folder chosen.")
        self.cat = QubitCatalogue(catalogue_dir)
        self.table = pd.DataFrame()
        self.current = None              # selected key
        self.pinned = []                 # keys overlaid on the geometry plot
        self._cells = {}                 # key -> (design, qubit name), built on demand
        self._outlines = {}              # key -> (metal, etched) geometries, for overlays
        self._sort = ("created", True)
        self.target = None               # design_targets() output, once calculated
        self._build_ui()
        self.set_zoom(zoom, redraw=False, save=False)
        self.reload()

    # ------------------------------------------------------------------ #
    def _init_fonts(self):
        # base sizes (points) of Tk's named fonts, which ttk widgets use; zoom scales these
        self._font_base = {}
        for name in self.TK_FONTS:
            try:
                self._font_base[name] = abs(tkfont.nametofont(name).actual()["size"]) or 12
            except tk.TclError:
                pass
        family = {"darwin": "Menlo", "win32": "Consolas"}.get(sys.platform, "DejaVu Sans Mono")
        self.mono = tkfont.Font(family=family, size=11)
        self._font_base["mono"] = 11

    def set_zoom(self, zoom, redraw=True, save=True):
        """Scales all text (widgets and plots) by zoom (1 = the system size)."""
        zoom = round(min(max(float(zoom), self.ZOOM_LIMITS[0]), self.ZOOM_LIMITS[1]), 2)
        if zoom == self.zoom:
            return
        self.zoom = zoom
        for name, size in self._font_base.items():
            font = self.mono if name == "mono" else tkfont.nametofont(name)
            font.configure(size=max(6, round(size * zoom)))
        line = tkfont.nametofont("TkDefaultFont").metrics("linespace")
        style = ttk.Style(self.root)
        style.configure("Treeview", rowheight=int(line * 1.25) + 2)
        style.configure("Treeview.Heading", font="TkHeadingFont")
        for col, _, width, _ in self.COLUMNS:
            self.tree.column(col, width=int(width * zoom))
        self.params.column("#0", width=int(270 * zoom))
        self.params.column("value", width=int(280 * zoom))
        self.find_msg.configure(wraplength=int(820 * zoom))
        self.t_msg.configure(wraplength=int(300 * zoom))
        self.t_tree.column("#0", width=int(280 * zoom))
        self.t_tree.column("value", width=int(170 * zoom))
        matplotlib.rcParams["font.size"] = 10 * zoom
        self._fs = lambda pt: pt * zoom / self.DEFAULT_ZOOM      # explicit plot font sizes follow the zoom
        if save:
            _save_prefs(zoom=zoom)
        if redraw and self.current:
            self.show_geometry(self.current)
            self.show_sim(self.current)
            i = self.tabs.index("current")
            if i == 2:
                self.show_plot()
        self._set_status(f"Zoom {zoom * 100:.0f} %  (View menu, or {self._accel_label}+ = / - / 0)")

    def _build_menu(self):
        r = self.root
        mod, self._accel_label = ("Command", "Cmd") if sys.platform == "darwin" else ("Control", "Ctrl")
        bar = tk.Menu(r)
        view = tk.Menu(bar, tearoff=0)
        view.add_command(label="Zoom in", accelerator=f"{self._accel_label}+=",
                         command=lambda: self.set_zoom(self.zoom + 0.1))
        view.add_command(label="Zoom out", accelerator=f"{self._accel_label}+-",
                         command=lambda: self.set_zoom(self.zoom - 0.1))
        view.add_command(label="Default size", accelerator=f"{self._accel_label}+0",
                         command=lambda: self.set_zoom(self.DEFAULT_ZOOM))
        view.add_separator()
        view.add_command(label="Reload catalogue", command=self.reload)
        bar.add_cascade(label="View", menu=view)
        r.config(menu=bar)
        for keys, step in ((("equal", "plus"), 0.1), (("minus",), -0.1)):
            for k in keys:
                r.bind_all(f"<{mod}-{k}>", lambda e, s=step: self.set_zoom(self.zoom + s))
        r.bind_all(f"<{mod}-0>", lambda e: self.set_zoom(self.DEFAULT_ZOOM))

    def _build_ui(self):
        r = self.root
        self._build_menu()
        top = ttk.Frame(r, padding=4)
        top.pack(fill="x")
        ttk.Label(top, text=str(self.cat.dir), foreground="gray").pack(side="left")
        ttk.Button(top, text="Reload", command=self.reload).pack(side="right")
        ttk.Button(top, text="Open folder", command=lambda: self._open(self.cat.dir)).pack(side="right")
        ttk.Button(top, text="Restore archived ...", command=self.restore_dialog).pack(side="right", padx=(0, 12))
        ttk.Button(top, text="Archive selected", command=self.archive_selected).pack(side="right")

        main = ttk.PanedWindow(r, orient="horizontal")
        main.pack(fill="both", expand=True)

        # ---- left: filters + table
        left = ttk.Frame(main, padding=4)
        main.add(left, weight=2)
        flt = ttk.Frame(left)
        flt.pack(fill="x")
        ttk.Label(flt, text="Search").pack(side="left")
        self.search = tk.StringVar()
        self.search.trace_add("write", lambda *a: self.refresh_table())
        ttk.Entry(flt, textvariable=self.search, width=24).pack(side="left", padx=4)
        ttk.Label(flt, text="Design").pack(side="left")
        self.tag = tk.StringVar(value="All")
        self.tag_box = ttk.Combobox(flt, textvariable=self.tag, width=22, state="readonly")
        self.tag_box.bind("<<ComboboxSelected>>", lambda e: self.refresh_table())
        self.tag_box.pack(side="left", padx=4)
        self.done_only = tk.BooleanVar(value=True)
        ttk.Checkbutton(flt, text="simulated only", variable=self.done_only,
                        command=self.refresh_table).pack(side="left", padx=4)
        self.count = ttk.Label(flt, foreground="gray")
        self.count.pack(side="right")

        tv_frame = ttk.Frame(left)
        tv_frame.pack(fill="both", expand=True, pady=(4, 0))
        cols = [c[0] for c in self.COLUMNS]
        self.tree = ttk.Treeview(tv_frame, columns=cols, show="headings", selectmode="extended")
        for col, head, width, _ in self.COLUMNS:
            self.tree.heading(col, text=head, command=lambda c=col: self.sort_by(c))
            self.tree.column(col, width=width, anchor="w" if col in ("key", "_label", "status", "swept") else "e",
                             stretch=col == "swept")
        ys = ttk.Scrollbar(tv_frame, orient="vertical", command=self.tree.yview)
        xs = ttk.Scrollbar(tv_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        tv_frame.rowconfigure(0, weight=1)
        tv_frame.columnconfigure(0, weight=1)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        ttk.Label(left, text="Shift/Cmd-click selects several entries (for archiving). Uncheck 'simulated only' "
                             "to see unfinished entries.", foreground="gray").pack(fill="x")

        # ---- right: plots (top) + parameters/options (bottom)
        right = ttk.PanedWindow(main, orient="vertical")
        main.add(right, weight=3)
        tabs = ttk.Notebook(right)
        right.add(tabs, weight=3)

        geo = ttk.Frame(tabs)
        tabs.add(geo, text="Geometry")
        bar = ttk.Frame(geo)
        bar.pack(fill="x")
        self.whole_cell = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="whole unit cell", variable=self.whole_cell,
                        command=lambda: self.show_geometry(self.current)).pack(side="left")
        ttk.Button(bar, text="Pin for overlay", command=self.pin).pack(side="left", padx=(12, 2))
        ttk.Button(bar, text="Clear overlay", command=self.clear_pins).pack(side="left")
        self.geo_msg = ttk.Label(bar, foreground="gray")
        self.geo_msg.pack(side="left", padx=8)
        self.geo_fig = Figure(figsize=(6, 5), dpi=100)
        self.geo_canvas = FigureCanvasTkAgg(self.geo_fig, master=geo)
        NavigationToolbar2Tk(self.geo_canvas, geo).update()
        self.geo_canvas.get_tk_widget().pack(fill="both", expand=True)

        sim = ttk.Frame(tabs)
        tabs.add(sim, text="Simulation")
        self.sim_fig = Figure(figsize=(6, 5), dpi=100)
        self.sim_canvas = FigureCanvasTkAgg(self.sim_fig, master=sim)
        self.sim_canvas.get_tk_widget().pack(fill="both", expand=True)
        sbar = ttk.Frame(sim)
        sbar.pack(fill="x")
        ttk.Button(sbar, text="Open entry folder",
                   command=lambda: self.current and self._open(self.cat._folder(self.current))).pack(side="left")
        ttk.Button(sbar, text="Show Palace log", command=self.show_log).pack(side="left", padx=4)

        plot = ttk.Frame(tabs)
        tabs.add(plot, text="Catalogue plot")
        pbar = ttk.Frame(plot)
        pbar.pack(fill="x")
        self.px, self.py, self.pc = tk.StringVar(value="pad_width_um"), tk.StringVar(value="E_C_MHz"), tk.StringVar(value="pad_gap_um")
        self.plot_boxes = []
        for lbl, var in (("x", self.px), ("y", self.py), ("colour", self.pc)):
            ttk.Label(pbar, text=lbl).pack(side="left", padx=(6, 2))
            cb = ttk.Combobox(pbar, textvariable=var, width=30, state="readonly")
            cb.bind("<<ComboboxSelected>>", lambda e: self.show_plot())
            cb.pack(side="left")
            self.plot_boxes.append(cb)
        ttk.Label(pbar, text="(filtered rows; click a point to select it)", foreground="gray").pack(side="left", padx=6)
        self.plot_fig = Figure(figsize=(6, 5), dpi=100)
        self.plot_canvas = FigureCanvasTkAgg(self.plot_fig, master=plot)
        NavigationToolbar2Tk(self.plot_canvas, plot).update()
        self.plot_canvas.get_tk_widget().pack(fill="both", expand=True)
        self.plot_canvas.mpl_connect("pick_event", self._on_pick)
        tabs.bind("<<NotebookTabChanged>>", self._on_tab)
        self.tabs = tabs

        # ---- find a geometry for a target E_C
        fnd = ttk.Frame(tabs, padding=4)
        tabs.add(fnd, text="Find geometry for E_C")
        ctl = ttk.Frame(fnd)
        ctl.pack(fill="x")
        self.find_ref = ttk.Label(ctl, text="reference: (select an entry)", foreground="gray")
        self.find_ref.grid(row=0, column=0, columnspan=6, sticky="w")
        ttk.Label(ctl, text="target E_C (MHz)").grid(row=1, column=0, sticky="w")
        self.find_ec = tk.StringVar(value="")
        e = ttk.Entry(ctl, textvariable=self.find_ec, width=8)
        e.grid(row=1, column=1, sticky="w", padx=4)
        e.bind("<Return>", lambda ev: self.find())
        ttk.Label(ctl, text="by changing").grid(row=1, column=2, sticky="w")
        self.find_param = tk.StringVar(value="pad_width")
        self.find_param_box = ttk.Combobox(ctl, textvariable=self.find_param, width=34, state="readonly")
        self.find_param_box.bind("<<ComboboxSelected>>", lambda e: self.detect_linked())
        self.find_param_box.grid(row=1, column=3, sticky="w", padx=4)
        ttk.Button(ctl, text="Find", command=self.find).grid(row=1, column=4, padx=4)
        ttk.Label(ctl, text="linked options\n(vary with it,\ninterpolated too)").grid(row=2, column=0, sticky="nw", pady=4)
        self.linked_box = tk.Listbox(ctl, selectmode="multiple", height=4, exportselection=False, width=40)
        self.linked_box.grid(row=2, column=1, columnspan=3, sticky="we", pady=4)
        ttk.Button(ctl, text="Auto-detect", command=self.detect_linked).grid(row=2, column=4, sticky="n", pady=4)
        self.find_msg = ttk.Label(fnd, text="Holds every other option, the cell, mesh and solver settings at the "
                                            "reference entry's values and interpolates E_C along the chosen option.",
                                  foreground="gray", wraplength=700, justify="left")
        self.find_msg.pack(fill="x", pady=4)
        fp = ttk.PanedWindow(fnd, orient="horizontal")
        fp.pack(fill="both", expand=True)
        ff = ttk.Frame(fp)
        fp.add(ff, weight=1)
        self.find_fig = Figure(figsize=(4, 3.5), dpi=100)
        self.find_canvas = FigureCanvasTkAgg(self.find_fig, master=ff)
        self.find_canvas.get_tk_widget().pack(fill="both", expand=True)
        fo = ttk.Frame(fp)
        fp.add(fo, weight=1)
        ttk.Button(fo, text="Copy options", command=lambda: self._copy(
            self.find_text.get("1.0", "end").rstrip() + "\n", "Copied the found geometry")).pack(anchor="e")
        self.find_text = tk.Text(fo, wrap="none", font=self.mono, height=10, width=44)
        self.find_text.pack(fill="both", expand=True)
        self._build_targets_tab(tabs)

        bottom = ttk.PanedWindow(right, orient="horizontal")
        right.add(bottom, weight=2)

        # parameters
        pf = ttk.Frame(bottom, padding=4)
        bottom.add(pf, weight=1)
        inp = ttk.Frame(pf)
        inp.pack(fill="x")
        self.inputs = {}
        for name, lbl, default in (("f01", "f01 (GHz)", "4.0"), ("f_r", "f_r (GHz)", "7.0"), ("C_J", "C_J (fF)", "0"),
                                   ("J_c", "J_c (uA/um²)", "0.25")):
            ttk.Label(inp, text=lbl).pack(side="left", padx=(4, 1))
            v = tk.StringVar(value=default)
            e = ttk.Entry(inp, textvariable=v, width=6)
            e.pack(side="left")
            e.bind("<Return>", lambda ev: self.show_params(self.current))
            self.inputs[name] = v
        ttk.Button(inp, text="Update", command=lambda: self.show_params(self.current)).pack(side="left", padx=4)
        self.params = ttk.Treeview(pf, columns=("value",), show="tree headings")
        self.params.heading("#0", text="quantity")
        self.params.heading("value", text="value")
        self.params.column("#0", width=230)
        self.params.column("value", width=240, anchor="e")
        self.params.pack(fill="both", expand=True, pady=(4, 0))
        self.params.bind("<Double-1>", self._copy_param)

        # options
        of = ttk.Frame(bottom, padding=4)
        bottom.add(of, weight=1)
        obar = ttk.Frame(of)
        obar.pack(fill="x")
        self.scope = tk.StringVar(value="Catalogue options")
        sc = ttk.Combobox(obar, textvariable=self.scope, values=list(self.SCOPES), width=28, state="readonly")
        sc.bind("<<ComboboxSelected>>", lambda e: self.show_options(self.current))
        sc.pack(side="left")
        self.fmt = tk.StringVar(value="Python")
        for f in ("Python", "JSON"):
            ttk.Radiobutton(obar, text=f, value=f, variable=self.fmt,
                            command=lambda: self.show_options(self.current)).pack(side="left", padx=2)
        ttk.Button(obar, text="Copy", command=self.copy_options).pack(side="right")
        self.opt_text = tk.Text(of, wrap="none", font=self.mono, height=12, width=50)
        self.opt_text.pack(fill="both", expand=True, pady=(4, 0))
        self.status = ttk.Label(r, anchor="w", padding=(6, 2))
        self.status.pack(fill="x")
        # the table's columns ask for more width than the window has: split the window explicitly
        r.update_idletasks()
        main.sashpos(0, int(0.42 * r.winfo_width()))
        right.sashpos(0, int(0.55 * r.winfo_height()))

    # ------------------------------------------------------------------ #
    def reload(self):
        self._set_status("Reading catalogue ...")
        try:
            C_J = float(self.inputs["C_J"].get() or 0)
        except ValueError:
            C_J = 0.0
        t = self.cat.collect(C_J_fF=C_J)
        if not t.empty:
            t["E_C_MHz"] = t["E_C_GHz"] * 1e3 if "E_C_GHz" in t else np.nan
            t["_label"] = [entry_label(row) for row in t.to_dict("records")]
        self.table = t
        tags = sorted({x.rstrip(" *") for x in t.get("_label", []) if x})
        self.tag_box["values"] = ["All", "(untagged)"] + tags
        numeric = sorted(c for c in t.columns if pd.api.types.is_numeric_dtype(t[c]) and t[c].notna().any())
        for cb in self.plot_boxes:
            cb["values"] = numeric
        self._cells.clear()
        self._outlines.clear()
        self.pinned = [k for k in self.pinned if k in set(t.get("key", []))]
        if self.target is not None:
            self.rank_targets()          # also refreshes the table
        else:
            self.refresh_table()
        if self.tabs.index("current") == 3:
            self.update_find_ref()
        self._set_status(f"{len(t)} entries ({int((t['status'] == 'done').sum()) if len(t) else 0} simulated)")

    def filtered(self):
        t = self.table
        if t.empty:
            return t
        if self.done_only.get():
            t = t[t["status"] == "done"]
        tag = self.tag.get()
        if tag == "(untagged)":
            t = t[t["_label"] == ""]
        elif tag not in ("All", ""):
            t = t[t["_label"].str.rstrip(" *") == tag]
        q = self.search.get().strip().lower()
        if q:
            hay = (t["key"].astype(str) + " " + t["_label"] + " " + t["swept"].astype(str)).str.lower()
            t = t[hay.str.contains(q, regex=False)]
        col, desc = self._sort
        if col in t:
            t = t.sort_values(col, ascending=not desc, na_position="last", kind="mergesort")
        return t

    def refresh_table(self):
        self.tree.delete(*self.tree.get_children())
        t = self.filtered()
        for row in t.to_dict("records"):
            vals = []
            for col, _, _, fmt in self.COLUMNS:
                v = row.get(col)
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    vals.append("")
                elif col == "swept":
                    vals.append(", ".join(f"{k}={x}" for k, x in json.loads(v).items()) if v else "")
                else:
                    try:
                        vals.append(fmt.format(v))
                    except (ValueError, TypeError):
                        vals.append(str(v))
            self.tree.insert("", "end", iid=row["key"], values=vals)
        self.count.configure(text=f"{len(t)} shown")
        if self.current in self.tree.get_children():
            self.tree.selection_set(self.current)
            self.tree.see(self.current)
        if self.tabs.index("current") == 2:
            self.show_plot()

    def sort_by(self, col):
        desc = not self._sort[1] if self._sort[0] == col else False
        self._sort = (col, desc)
        self.refresh_table()

    # ------------------------------------------------------------------ #
    def _on_select(self, event=None):
        sel = self.tree.selection()
        if not sel:
            return
        focus = self.tree.focus()
        self.select(focus if focus in sel else sel[0])
        if len(sel) > 1:
            self._set_status(f"{len(sel)} entries selected")

    def _on_tab(self, event=None):
        i = self.tabs.index("current")
        if i == 2:
            self.show_plot()
        elif i == 3:
            self.update_find_ref()

    def select(self, key):
        if key is None or key == self.current:
            return
        self.current = key
        self.show_params(key)
        self.show_options(key)
        self.show_sim(key)
        self.show_geometry(key)
        if self.tabs.index("current") == 2:
            self.show_plot()
        elif self.tabs.index("current") == 3:
            self.update_find_ref()

    def record(self, key):
        return self.cat._record(key)

    def _cell(self, key):
        if key not in self._cells:
            self._set_status(f"Building {key} ...")
            self.root.config(cursor="watch")
            self.root.update_idletasks()
            if len(self._cells) > 30:
                self._cells.pop(next(iter(self._cells)))
            self._cells[key] = build_cell(self.record(key))
            self.root.config(cursor="")
        return self._cells[key]

    PIN_COLOURS = ["#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]

    def pin(self):
        if self.current and self.current not in self.pinned:
            self.pinned.append(self.current)
            self.pinned = self.pinned[-len(self.PIN_COLOURS):]
            self.show_geometry(self.current)
            self.show_params(self.current)
            self._set_status(f"Pinned {self.current}: select other entries to compare against it")

    def clear_pins(self):
        self.pinned = []
        self.show_geometry(self.current)
        self.show_params(self.current)

    def show_geometry(self, key):
        self.geo_fig.clear()
        if key is None:
            self.geo_canvas.draw_idle()
            return
        ax = self.geo_fig.add_subplot(111)
        try:
            design, qname = self._cell(key)
            from SQDMetal.Utilities.QUtilities import QUtilities
            QUtilities.plot_all_components(design, ax=ax)
            ax.set_facecolor("#f3d9a4")
            ax.set_aspect("equal")
            x0, y0, x1, y1 = design.components[qname].qgeometry_bounds()
            # overlays: outlines of the pinned entries (metal solid, etched dashed); both cells are centred
            # on the qubit, so they line up
            for c, pk in zip(self.PIN_COLOURS, self.pinned):
                if pk == key or not self.cat._folder(pk).exists():
                    continue
                if pk not in self._outlines:
                    d, qn = self._cell(pk)
                    self._outlines[pk] = (geometry_outlines(d), d.components[qn].qgeometry_bounds())
                (metal, etched), b = self._outlines[pk]
                _plot_outline(ax, metal, color=c, lw=1.3, label=pk)
                _plot_outline(ax, etched, color=c, lw=1.0, ls="--")
                x0, y0, x1, y1 = min(x0, b[0]), min(y0, b[1]), max(x1, b[2]), max(y1, b[3])
            if any(pk != key for pk in self.pinned):
                ax.legend(fontsize=self._fs(8), loc="upper right", title="pinned (metal —, etched --)", title_fontsize=self._fs(8))
            if not self.whole_cell.get():
                m = 0.08 * max(x1 - x0, y1 - y0)
                ax.set_xlim(x0 - m, x1 + m)
                ax.set_ylim(y0 - m, y1 + m)
            ax.set_xlabel("x (mm)")
            ax.set_ylabel("y (mm)")
            cell = self.record(key)["spec"]["cell"]
            ax.set_title(f"{key}  ({cell.get('qubit_class', '')}, cell builder: {cell.get('builder', 'default')})",
                         fontsize=self._fs(9))
            self.geo_msg.configure(text="metal: blue, etched: tan" +
                                   (f"; overlay: {', '.join(self.pinned)}" if self.pinned else ""))
            self._set_status(f"{key}")
        except Exception as err:
            ax.text(0.5, 0.5, f"cannot build the geometry:\n{err}", ha="center", va="center", wrap=True,
                    transform=ax.transAxes)
            self._set_status(f"{key}: {err}")
        finally:
            self.root.config(cursor="")
        self.geo_fig.tight_layout()
        self.geo_canvas.draw_idle()

    def show_sim(self, key):
        self.sim_fig.clear()
        folder = self.cat._folder(key)
        imgs = [(p, t) for p, t in ((folder / "conductors.png", "conductors"),
                                    (folder / "outputFiles" / "mesh.png", "mesh")) if p.exists()]
        if not imgs:
            ax = self.sim_fig.add_subplot(111)
            ax.text(0.5, 0.5, "no conductor / mesh images stored for this entry", ha="center", va="center")
            ax.axis("off")
        import matplotlib.image as mpimg
        for i, (p, title) in enumerate(imgs):
            ax = self.sim_fig.add_subplot(1, len(imgs), i + 1)
            ax.imshow(mpimg.imread(str(p)))
            ax.set_title(title, fontsize=self._fs(9))
            ax.axis("off")
        self.sim_fig.tight_layout()
        self.sim_canvas.draw_idle()

    def show_log(self):
        if not self.current:
            return
        log = self.cat._folder(self.current) / "outputFiles" / "out.log"
        win = tk.Toplevel(self.root)
        win.title(f"Palace log: {self.current}")
        txt = tk.Text(win, wrap="none", font=self.mono, width=120, height=45)
        txt.pack(fill="both", expand=True)
        txt.insert("1.0", log.read_text(errors="replace") if log.exists() else "no out.log stored")
        txt.see("end")

    def _float(self, name):
        try:
            v = float(self.inputs[name].get())
            return v if v > 0 else None
        except ValueError:
            return None

    def show_params(self, key):
        p = self.params
        p.delete(*p.get_children())
        if key is None:
            return
        rec = self.record(key)
        row = self.table.set_index("key").loc[key].to_dict() if key in set(self.table["key"]) else {}
        results = rec.get("results", {})
        # default f01 / f_r from the entry's stored results, if it has them (not once targets are set)
        for name, keys in [] if self.target is not None else (("f01", ("f01_target_GHz", "f_q_GHz", "f01_GHz")), ("f_r", ("f_r_GHz",))):
            for k in keys:
                if results.get(k):
                    self.inputs[name].set(f"{float(results[k]):g}")
                    break

        def group(title, items, open_=True):
            gid = p.insert("", "end", text=title, open=open_)
            for k, v in items:
                if isinstance(v, (float, np.floating)):
                    v = f"{v:.6g}"
                p.insert(gid, "end", text=k, values=(v,))

        if rec and self.cat.status(key) == "done":
            C_J = self._float("C_J") or 0.0
            f01, f_r = self._float("f01"), self._float("f_r")
            try:
                sim = self.cat.params(key, f_q_GHz=f01, f_r_GHz=f_r, C_J_fF=C_J) if f01 and f_r else \
                    self.cat.params(key, C_J_fF=C_J)
            except Exception as err:
                sim = self.cat.params(key, C_J_fF=C_J)
                self._set_status(f"g not computed: {err}")
            group("Simulated (capacitance)", [("E_C (MHz)", sim["E_C_GHz"] * 1e3)] +
                  [(k.replace("_fF", " (fF)"), v) for k, v in sim.items() if k.endswith("_fF")])
            g = sim.get("g_MHz")
            try:
                d = derived_params(sim["E_C_GHz"], f01, f_r, g, self._float("J_c"))
            except Exception as err:
                d = {"error": str(err)}
            names = dict(E_J_GHz="E_J (GHz)", E_J_over_E_C="E_J/E_C", L_J_nH="L_J (nH)", alpha_MHz="anharmonicity (MHz)",
                         jj_width_um="JJ width (um, square)", jj_area_um2="JJ area (um²)", delta_GHz="Δ = f01 − f_r (GHz)",
                         chi_MHz="χ (MHz, Koch)")
            items = ([("g/2π (MHz)", g)] if g else []) + [(names.get(k, k), v) for k, v in d.items()]
            if not g and f01 and f_r:
                items.insert(0, ("g/2π (MHz)", "no readout conductor in this cell"))
            group(f"Derived at f01 = {f01} GHz, f_r = {f_r} GHz", items)
            if self.target is not None:
                T = self.target
                ec, ec_t = sim["E_C_GHz"] * 1e3, T["E_C_GHz"] * 1e3
                vs = [("E_C (MHz): this / target", f"{ec:.2f} / {ec_t:.2f}  ({(ec / ec_t - 1) * 100:+.1f} %)")]
                g_t = float(g_from_capacitances(sim, T["f01_GHz"], T["f_r_GHz"], C_J))
                if np.isfinite(g_t):
                    vs.append((f"g (MHz) at the target f01, f_r: this / target",
                               f"{g_t:.1f} / {T['g_MHz']:.1f}  ({(g_t / T['g_MHz'] - 1) * 100:+.1f} %)"))
                vs.append(("miss (%)", float(target_miss(sim["E_C_GHz"], g_t, T))))
                group("vs. targets", vs)
        else:
            group("Simulated", [("status", self.cat.status(key))])
        # differences from the pinned entries (options as simulated, and E_C)
        mine = _flatten(_plain(entry_options(rec, "catalogue")))
        tbl = self.table.set_index("key") if not self.table.empty else None
        for pk in self.pinned:
            if pk == key or not self.cat._folder(pk).exists():
                continue
            other = _flatten(_plain(entry_options(self.record(pk), "catalogue")))
            diff = [(n, f"{mine.get(n, '(default)')}  vs  {other.get(n, '(default)')}")
                    for n in sorted(set(mine) | set(other)) if str(mine.get(n)) != str(other.get(n))]
            if tbl is not None and pk in tbl.index and key in tbl.index:
                a, b = tbl.loc[key, "E_C_MHz"], tbl.loc[pk, "E_C_MHz"]
                if pd.notna(a) and pd.notna(b):
                    diff.insert(0, ("E_C (MHz)", f"{a:.2f}  vs  {b:.2f}"))
            group(f"Differs from pinned {pk} (this vs pinned)", diff or [("", "same options")])
        if results:
            group("Stored results", sorted(_flatten(results).items()))
        if rec.get("source"):
            group("Source", sorted(_flatten(rec["source"]).items()), open_=False)
        spec = rec["spec"]
        group("Cell", sorted(spec["cell"].items()), open_=False)
        group("Mesh / solver", sorted([(f"mesh.{k}", v) for k, v in spec["mesh"].items()] +
                                      [(f"sim.{k}", v) for k, v in spec["sim"].items()] +
                                      [("mode", spec.get("mode", ""))]), open_=False)
        group("Entry", [("key", key), ("created", rec.get("created", "")), ("sqdmetal git", rec.get("sqdmetal_git", "")),
                        ("folder", str(self.cat._folder(key)))], open_=False)

    def _copy_param(self, event):
        item = self.params.identify_row(event.y)
        if item and self.params.item(item, "values"):
            self._copy(str(self.params.item(item, "values")[0]), f"Copied {self.params.item(item, 'text')}")

    def options_text(self, key):
        rec = self.record(key)
        scope = self.SCOPES[self.scope.get()]
        opts = _plain(entry_options(rec, scope))
        cls = rec["spec"]["cell"].get("qubit_class", "TransmonTaperedInsets")
        if self.fmt.get() == "JSON":
            return json.dumps(opts, indent=2)
        note = {"catalogue": f"# {cls} options of catalogue entry {key}; options not listed are {cls}'s defaults",
                "swept": f"# Swept options of catalogue entry {key} (on top of the catalogue's base options)",
                "complete": f"# All {cls} options of catalogue entry {key}"}[scope]
        return f"{note}\n# (add pos_x, pos_y, orientation for your design)\nqubit_options = {options_to_code(opts)}\n"

    def show_options(self, key):
        self.opt_text.delete("1.0", "end")
        if key is None:
            return
        try:
            self.opt_text.insert("1.0", self.options_text(key))
        except Exception as err:
            self.opt_text.insert("1.0", f"# cannot list the options: {err}")

    def copy_options(self):
        if self.current:
            self._copy(self.opt_text.get("1.0", "end").rstrip() + "\n", f"Copied the options of {self.current}")

    def show_plot(self):
        self.plot_fig.clear()
        ax = self.plot_fig.add_subplot(111)
        t = self.filtered()
        x, y, c = self.px.get(), self.py.get(), self.pc.get()
        if t.empty or x not in t or y not in t:
            ax.text(0.5, 0.5, "choose numeric columns for x and y", ha="center", va="center", transform=ax.transAxes)
            self.plot_canvas.draw_idle()
            return
        t = t[t[x].notna() & t[y].notna()]
        self._plot_keys = list(t["key"])
        kw = dict(s=30, picker=5)
        if c in t and t[c].notna().any():
            sc = ax.scatter(t[x], t[y], c=t[c], cmap="viridis", **kw)
            self.plot_fig.colorbar(sc, ax=ax, label={"_g_t": "g at target (MHz)", "_miss": "miss (%)"}.get(c, c))
        else:
            ax.scatter(t[x], t[y], **kw)
        if self.current in self._plot_keys:
            r = t[t["key"] == self.current].iloc[0]
            ax.plot(r[x], r[y], "o", ms=14, mfc="none", mec="r", mew=2)
        if self.target is not None:      # target lines
            T = self.target
            for col, line in ((x, ax.axvline), (y, ax.axhline)):
                val = {"E_C_MHz": T["E_C_GHz"] * 1e3, "E_C_GHz": T["E_C_GHz"], "_g_t": T["g_MHz"],
                       "result.g_MHz": T["g_MHz"], "C_sigma_fF": T["C_sigma_fF"]}.get(col)
                if val is not None:
                    line(val, color="r", ls="--", lw=1)
        names = {"_g_t": "g at the target f01, f_r (MHz)", "_miss": "miss from targets (%)"}
        ax.set(xlabel=names.get(x, x), ylabel=names.get(y, y))
        ax.grid(alpha=0.3)
        self.plot_fig.tight_layout()
        self.plot_canvas.draw_idle()

    def _on_pick(self, event):
        if getattr(event, "ind", None) is not None and len(event.ind):
            key = self._plot_keys[event.ind[0]]
            self.tree.selection_set(key)
            self.tree.see(key)

    # ------------------------------------------------------------------ #
    # Archive
    def archive_selected(self):
        keys = list(self.tree.selection())
        if not keys:
            return
        import time
        # an unfinished entry whose log changed in the last 2 minutes may be running in a notebook right now
        busy = [k for k in keys if self.cat.status(k) != "done" and any(
            p.exists() and time.time() - p.stat().st_mtime < 120
            for p in (self.cat._folder(k) / "outputFiles" / "out.log", self.cat._folder(k)))]
        tags = {k: self.table.set_index("key").loc[k, "_label"] for k in keys if k in set(self.table["key"])}
        lines = [f"{k}  ({self.cat.status(k)}{', ' + tags[k] if tags.get(k) else ''})" for k in keys[:15]]
        msg = (f"Move {len(keys)} entr{'y' if len(keys) == 1 else 'ies'} to {self.cat.dir / 'archive'}?\n\n" +
               "\n".join(lines) + ("\n..." if len(keys) > 15 else "") +
               "\n\nNothing is deleted; use 'Restore archived ...' to bring them back.")
        if busy:
            msg += f"\n\nWARNING: {', '.join(busy)} changed in the last 2 minutes and may still be simulating."
        if not messagebox.askyesno("Archive entries", msg, icon="warning" if busy else "question"):
            return
        done, errors = [], []
        for k in keys:
            try:
                self.cat.archive(k)
                done.append(k)
            except Exception as err:
                errors.append(f"{k}: {err}")
        if self.current in done:
            self.current = None
        self.pinned = [k for k in self.pinned if k not in done]
        self.reload()
        if errors:
            messagebox.showerror("Archive entries", "\n".join(errors))
        self._set_status(f"Archived {len(done)} entr{'y' if len(done) == 1 else 'ies'}")

    def restore_dialog(self):
        keys = self.cat.archived_keys()
        if not keys:
            messagebox.showinfo("Restore archived entries", "The archive is empty.")
            return
        win = tk.Toplevel(self.root)
        win.title("Restore archived entries")
        ttk.Label(win, text="Select the entries to move back into the catalogue:", padding=6).pack(anchor="w")
        lb = tk.Listbox(win, selectmode="extended", width=90, height=min(20, len(keys)))
        for k in keys:
            try:
                with open(self.cat.dir / "archive" / f"cell_{k}" / "variant.json") as f:
                    v = json.load(f)["spec"].get("variant", {})
                done = (self.cat.dir / "archive" / f"cell_{k}" / "outputFiles" / "terminal-C.csv").exists()
                lb.insert("end", f"{k}  {'done    ' if done else 'no results'}  {json.dumps(_flatten(v))[:120]}")
            except Exception:
                lb.insert("end", k)
        lb.pack(fill="both", expand=True, padx=6)

        def restore():
            chosen = [keys[i] for i in lb.curselection()]
            errors = []
            for k in chosen:
                try:
                    self.cat.restore(k)
                except Exception as err:
                    errors.append(f"{k}: {err}")
            win.destroy()
            self.reload()
            if errors:
                messagebox.showerror("Restore", "\n".join(errors))
            self._set_status(f"Restored {len(chosen) - len(errors)} entries")
        ttk.Button(win, text="Restore selected", command=restore).pack(pady=6)

    # ------------------------------------------------------------------ #
    # Targets: the qubit parameters a design needs, and how close the catalogue entries are
    TARGET_FIELDS = [  # (name, label, unit, default)
        ("f_r", "f_r", "GHz", "6.5"),
        ("f01", "f01", "GHz", "3.0"),
        ("delta", "Δ = f01 − f_r", "GHz", "-3.5"),
        ("chi", "χ", "MHz", "-0.35"),
        ("g", "g/2π", "MHz", "170"),
        ("E_C", "E_C", "MHz", "145"),
        ("min_EJ_EC", "min E_J/E_C", "", "60"),
        ("min_jj", "min JJ width", "um", "0.2"),
        ("J_c", "J_c", "uA/um²", "0.25"),
        ("margin", "margin below the limit", "%", "1"),
    ]

    def _build_targets_tab(self, tabs):
        tg = ttk.Frame(tabs, padding=6)
        tabs.add(tg, text="Targets")
        saved = _load_prefs().get("targets", {})
        pane = ttk.PanedWindow(tg, orient="horizontal")
        pane.pack(fill="both", expand=True)
        form = ttk.Frame(pane, padding=(0, 0, 8, 0))
        pane.add(form, weight=0)
        self.tv = {n: tk.StringVar(value=str(saved.get(n, d))) for n, _, _, d in self.TARGET_FIELDS}
        self.t_mode = {k: tk.StringVar(value=saved.get(f"mode_{k}", d))
                       for k, d in (("freq", "f01"), ("coupling", "chi"), ("ec", "limit"))}
        labels = {n: (lbl, unit) for n, lbl, unit, _ in self.TARGET_FIELDS}
        row = [0]

        def heading(text):
            ttk.Label(form, text=text, font="TkHeadingFont").grid(row=row[0], column=0, columnspan=3, sticky="w",
                                                                   pady=(8 if row[0] else 0, 2))
            row[0] += 1

        def field(name, mode=None, value=None, text=None):
            lbl, unit = labels[name]
            if mode:
                ttk.Radiobutton(form, text=text or lbl, value=value, variable=self.t_mode[mode]).grid(
                    row=row[0], column=0, sticky="w")
            else:
                ttk.Label(form, text=lbl).grid(row=row[0], column=0, sticky="w", padx=(20, 0))
            if name:
                e = ttk.Entry(form, textvariable=self.tv[name], width=8)
                e.grid(row=row[0], column=1, sticky="w", padx=4, pady=1)
                e.bind("<Return>", lambda ev: self.calc_targets())
                ttk.Label(form, text=unit, foreground="gray").grid(row=row[0], column=2, sticky="w")
            row[0] += 1

        heading("Readout resonator")
        field("f_r")
        heading("Qubit frequency (one of)")
        field("f01", "freq", "f01")
        field("delta", "freq", "delta")
        heading("Coupling (one of)")
        field("chi", "coupling", "chi", "χ (dispersive shift)")
        field("g", "coupling", "g")
        heading("Charging energy")
        ttk.Radiobutton(form, text="largest the limits allow", value="limit", variable=self.t_mode["ec"]).grid(
            row=row[0], column=0, columnspan=3, sticky="w")
        row[0] += 1
        field("E_C", "ec", "fixed", "fixed E_C")
        heading("Limits (leave empty to ignore)")
        for n in ("min_EJ_EC", "min_jj", "J_c", "margin"):
            field(n)
        buttons = ttk.Frame(form)
        buttons.grid(row=row[0], column=0, columnspan=3, sticky="we", pady=(10, 2))
        row[0] += 1
        ttk.Button(buttons, text="Calculate", command=self.calc_targets).pack(fill="x")
        ttk.Button(buttons, text="Rank catalogue entries", command=lambda: self.rank_targets(resort=True)).pack(fill="x")
        ttk.Button(buttons, text="Find a geometry for this E_C", command=self.target_to_find).pack(fill="x")
        ttk.Button(buttons, text="Copy results", command=self.copy_targets).pack(fill="x")
        self.t_msg = ttk.Label(form, foreground="gray", wraplength=260, justify="left",
                               text="Calculate fills in f01, f_r and J_c below, ranks the catalogue by how close each "
                                    "entry's E_C and g are (miss %), and marks the targets on the catalogue plot.")
        self.t_msg.grid(row=row[0], column=0, columnspan=3, sticky="we", pady=4)

        out = ttk.PanedWindow(pane, orient="vertical")
        pane.add(out, weight=1)
        rf = ttk.Frame(out)
        out.add(rf, weight=1)
        self.t_tree = ttk.Treeview(rf, columns=("value",), show="tree headings", height=12)
        self.t_tree.heading("#0", text="needed")
        self.t_tree.heading("value", text="value")
        self.t_tree.column("#0", width=260)
        self.t_tree.column("value", width=160, anchor="e")
        self.t_tree.pack(fill="both", expand=True)
        self.t_tree.bind("<Double-1>", lambda ev: self._copy_tree_value(self.t_tree, ev))
        pf = ttk.Frame(out)
        out.add(pf, weight=1)
        self.t_fig = Figure(figsize=(6, 2.6), dpi=100)
        self.t_canvas = FigureCanvasTkAgg(self.t_fig, master=pf)
        self.t_canvas.get_tk_widget().pack(fill="both", expand=True)

    def _target_inputs(self):
        def num(name, required=True):
            s = self.tv[name].get().strip()
            if not s:
                if required:
                    raise ValueError(f"Enter {self.TARGET_FIELDS[[n for n, *_ in self.TARGET_FIELDS].index(name)][1]}.")
                return None
            try:
                return float(s)
            except ValueError:
                raise ValueError(f"'{s}' is not a number.")
        kw = dict(f_r_GHz=num("f_r"))
        kw["f01_GHz" if self.t_mode["freq"].get() == "f01" else "delta_GHz"] = num(self.t_mode["freq"].get())
        kw["chi_MHz" if self.t_mode["coupling"].get() == "chi" else "g_MHz"] = num(self.t_mode["coupling"].get())
        if self.t_mode["ec"].get() == "fixed":
            kw["E_C_GHz"] = num("E_C") * 1e-3
        kw.update(min_EJ_EC=num("min_EJ_EC", False), min_jj_width_um=num("min_jj", False),
                  J_c_uA_um2=num("J_c", False), ec_margin_pct=num("margin", False) or 0.0)
        return kw

    def calc_targets(self):
        try:
            kw = self._target_inputs()
            t = design_targets(**kw)
        except Exception as err:
            self.t_msg.configure(text=str(err), foreground="#b00020")
            return
        self.target, self._target_kw = t, kw
        _save_prefs(targets={**{n: v.get() for n, v in self.tv.items()},
                             **{f"mode_{k}": v.get() for k, v in self.t_mode.items()}})
        # the parameters panel shows the entries at the target frequencies and J_c
        self.inputs["f01"].set(f"{t['f01_GHz']:g}")
        self.inputs["f_r"].set(f"{t['f_r_GHz']:g}")
        if kw.get("J_c_uA_um2"):
            self.inputs["J_c"].set(f"{kw['J_c_uA_um2']:g}")
        tree = self.t_tree
        tree.delete(*tree.get_children())

        def group(title, items):
            gid = tree.insert("", "end", text=title, open=True)
            for k, v in items:
                tree.insert(gid, "end", text=k, values=(f"{v:.6g}" if isinstance(v, (float, np.floating)) else v,))

        group("Qubit", [("f01 (GHz)", t["f01_GHz"]), ("Δ = f01 − f_r (GHz)", t["delta_GHz"]),
                        ("E_C (MHz)", t["E_C_GHz"] * 1e3), ("E_C from", t["E_C_from"]),
                        ("C_Σ (fF)", t["C_sigma_fF"]), ("anharmonicity α (MHz)", t["alpha_MHz"])])
        group("Junction", [("E_J (GHz)", t["E_J_GHz"]), ("E_J/E_C", t["E_J_over_E_C"]), ("L_J (nH)", t["L_J_nH"])] +
              ([("JJ width (um, square)", t["jj_width_um"]), ("JJ area (um²)", t["jj_area_um2"])]
               if "jj_width_um" in t else []))
        group("Readout", [("g/2π (MHz)", t["g_MHz"]), ("χ (MHz, Koch)", t["chi_MHz"]), ("f_r (GHz)", t["f_r_GHz"])])
        limits = [(f"largest E_C for {lbl} (MHz)", t[k] * 1e3) for k, lbl in
                  (("E_C_limit_ratio_GHz", f"E_J/E_C ≥ {kw['min_EJ_EC']:g}" if kw["min_EJ_EC"] else ""),
                   ("E_C_limit_jj_GHz", f"JJ ≥ {kw['min_jj_width_um']:g} um" if kw["min_jj_width_um"] else ""))
                  if k in t]
        if limits:
            group("Limits", limits)
        self._plot_targets()
        if t["violates"]:
            self.t_msg.configure(foreground="#b06000",
                                 text="This E_C breaks: " + ", ".join(t["violates"]) + ". Lower E_C, or relax the limit.")
        else:
            self.t_msg.configure(foreground="black",
                                 text=f"Need E_C = {t['E_C_GHz'] * 1e3:.2f} MHz and g = {t['g_MHz']:.1f} MHz. The catalogue "
                                      "is ranked by miss (%), the root-sum-square of the E_C and g errors.")
        self.rank_targets(resort=True)
        if self.current:
            self.show_params(self.current)

    def _plot_targets(self):
        from SQDMetal.Utilities.SingleQubitCells import SingleQubitCells
        t, kw = self.target, self._target_kw
        self.t_fig.clear()
        axs = self.t_fig.subplots(1, 2)
        ec0, f01 = t["E_C_GHz"], t["f01_GHz"]
        ecs = np.linspace(0.6 * ec0, min(1.6 * ec0, f01 / 3), 40)
        js = []
        for ec in ecs:
            try:
                js.append(SingleQubitCells.junction_for(f01, ec))
            except ValueError:
                js.append(dict(E_J_over_E_C=np.nan, L_J_nH=np.nan))
        axs[0].plot(ecs * 1e3, [j["E_J_over_E_C"] for j in js])
        if kw["min_EJ_EC"]:
            axs[0].axhline(kw["min_EJ_EC"], color="r", ls="--", lw=1)
        axs[0].set(xlabel="E_C (MHz)", ylabel="E_J / E_C", title=f"f01 = {f01:g} GHz")
        if kw["J_c_uA_um2"]:
            w = [_jj_width_um(j["L_J_nH"], kw["J_c_uA_um2"])[0] * 1e3 if np.isfinite(j["L_J_nH"]) else np.nan for j in js]
            axs[1].plot(ecs * 1e3, w)
            if kw["min_jj_width_um"]:
                axs[1].axhline(kw["min_jj_width_um"] * 1e3, color="r", ls="--", lw=1)
            axs[1].set(xlabel="E_C (MHz)", ylabel="JJ width (nm)", title=f"J_c = {kw['J_c_uA_um2']:g} uA/um²")
        else:
            axs[1].plot(ecs * 1e3, [j["L_J_nH"] for j in js])
            axs[1].set(xlabel="E_C (MHz)", ylabel="L_J (nH)")
        for ax in axs:
            ax.axvline(ec0 * 1e3, color="k", lw=0.8)
            ax.grid(alpha=0.3)
        self.t_fig.tight_layout()
        self.t_canvas.draw_idle()

    def rank_targets(self, resort=False):
        """Adds g at the target frequencies (g @ target) and the miss (%) to every simulated entry."""
        if self.target is None:
            if resort:
                self.calc_targets()
            return
        t = self.table
        if t.empty or "E_C_GHz" not in t:
            return
        C_J = self._float("C_J") or 0.0
        t["_g_t"] = g_from_capacitances(t, self.target["f01_GHz"], self.target["f_r_GHz"], C_J)
        t["_miss"] = target_miss(t["E_C_GHz"], t["_g_t"], self.target)
        for cb in self.plot_boxes:
            cb["values"] = sorted(set(cb["values"]) | {"_g_t", "_miss"})
        if resort:
            self._sort = ("_miss", False)
        self.refresh_table()
        best = t.loc[t["_miss"].idxmin()] if t["_miss"].notna().any() else None
        if best is not None and resort:
            self._set_status(f"Closest entry: {best['key']} {best['_label']} (E_C {best['E_C_MHz']:.1f} MHz, "
                             f"g {best['_g_t']:.1f} MHz, miss {best['_miss']:.1f} %)")

    def target_to_find(self):
        if self.target is None:
            self.calc_targets()
            if self.target is None:
                return
        self.find_ec.set(f"{self.target['E_C_GHz'] * 1e3:.2f}")
        self.tabs.select(3)
        if self.current is None:
            self.find_msg.configure(text="Select a reference entry in the table (e.g. the closest one: sort by "
                                         "miss), then press Find.", foreground="#b06000")

    def copy_targets(self):
        lines = []
        for gid in self.t_tree.get_children():
            lines.append(f"# {self.t_tree.item(gid, 'text')}")
            lines += [f"{self.t_tree.item(i, 'text')}: {self.t_tree.item(i, 'values')[0]}"
                      for i in self.t_tree.get_children(gid)]
        if lines:
            self._copy("\n".join(lines) + "\n", "Copied the target parameters")

    def _copy_tree_value(self, tree, event):
        item = tree.identify_row(event.y)
        if item and tree.item(item, "values"):
            self._copy(str(tree.item(item, "values")[0]), f"Copied {tree.item(item, 'text')}")

    # ------------------------------------------------------------------ #
    # Find a geometry for a target E_C
    def update_find_ref(self):
        key = self.current
        if key is None or self.table.empty or key not in set(self.table["key"]):
            self.find_ref.configure(text="reference: (select a simulated entry)")
            return
        row = self.table.set_index("key").loc[key]
        self.find_ref.configure(text=f"reference: {key} {row['_label']}  (E_C = {row['E_C_MHz']:.2f} MHz)"
                                if pd.notna(row.get("E_C_MHz")) else f"reference: {key} (not simulated)")
        params = sorted(c[:-3] for c in self.table.columns if c.endswith("_um") and pd.notna(row.get(c))
                        and c[:-3] in option_columns(self.table))
        self.find_param_box["values"] = params
        if self.find_param.get() not in params and params:
            self.find_param.set("pad_width" if "pad_width" in params else params[0])
        if not self.find_ec.get() and pd.notna(row.get("E_C_MHz")):
            self.find_ec.set(f"{row['E_C_MHz']:.1f}")
        self.detect_linked()

    def detect_linked(self):
        key, param = self.current, self.find_param.get()
        self.linked_box.delete(0, "end")
        if key is None or self.table.empty or f"{param}_um" not in self.table:
            return
        opts = [c for c in option_columns(self.table) if f"{c}_um" in self.table and c != param]
        auto = set(linked_candidates(self.table, key, param))
        for i, c in enumerate(sorted(opts, key=lambda c: (c not in auto, c))):
            self.linked_box.insert("end", c)
            if c in auto:
                self.linked_box.selection_set(i)

    def find(self):
        self.find_fig.clear()
        self.find_text.delete("1.0", "end")
        key, param = self.current, self.find_param.get()
        try:
            if key is None:
                raise ValueError("Select a reference entry first.")
            target = float(self.find_ec.get()) * 1e-3
            linked = [self.linked_box.get(i) for i in self.linked_box.curselection()]
            res = find_geometry(self.table, key, param, target, linked)
        except Exception as err:
            self.find_msg.configure(text=str(err), foreground="#b00020")
            self.find_canvas.draw_idle()
            return
        v = res["value_um"]
        self.find_msg.configure(
            foreground="#b06000" if res["extrapolated"] else "black",
            text=f"{param} = {v:.1f} um for E_C = {target * 1e3:.2f} MHz, from {len(res['points'])} simulated values "
                 f"({len(res['keys'])} entries)" + "".join(f"; {n} = {u:.1f} um" for n, u in res["linked"].items()) +
                 ("\nOUTSIDE the simulated range: extrapolated from the two nearest points; simulate it to check."
                  if res["extrapolated"] else "\nInterpolated: simulate it (e.g. in a design-sweep notebook) to confirm."))
        ax = self.find_fig.add_subplot(111)
        pts = res["points"]
        ax.plot(pts["param_um"], pts["E_C_GHz"] * 1e3, "o-", label="catalogue")
        ax.axhline(target * 1e3, color="r", ls="--", lw=1)
        ax.plot([v], [target * 1e3], "r*", ms=14, label="found")
        ax.set(xlabel=f"{param} (um)", ylabel="E_C (MHz)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=self._fs(8))
        self.find_fig.tight_layout()
        self.find_canvas.draw_idle()
        opts = Dict(_plain(entry_options(self.record(key), "catalogue")))
        QubitCatalogue._set_dotted(opts, param, f"{v:.1f}um")
        for n, u in res["linked"].items():
            QubitCatalogue._set_dotted(opts, n, f"{u:.1f}um")
        cls = self.record(key)["spec"]["cell"].get("qubit_class", "TransmonTaperedInsets")
        self.find_text.insert("1.0", f"# {cls} options: entry {key} with {param} for E_C = {target * 1e3:.2f} MHz "
                                     f"({'extrapolated' if res['extrapolated'] else 'interpolated'}, not simulated)\n"
                                     f"qubit_options = {options_to_code(_plain(opts))}\n")

    # ------------------------------------------------------------------ #
    def _copy(self, text, msg):
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.root.update()
        self._set_status(msg)

    def _set_status(self, text):
        self.status.configure(text=text)
        self.root.update_idletasks()

    @staticmethod
    def _open(path):
        opener = {"darwin": ["open"], "win32": ["explorer"]}.get(sys.platform, ["xdg-open"])
        try:
            subprocess.Popen(opener + [str(path)])
        except Exception as err:
            messagebox.showerror("Open folder", str(err))

    def run(self):
        self.root.mainloop()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Browse a QubitCatalogue.")
    ap.add_argument("catalogue_dir", nargs="?", help="catalogue folder (asks if not given)")
    ap.add_argument("--zoom", type=float, default=None,
                    help=f"text scale (default: the last one set in the viewer, else {QubitCatalogueViewer.DEFAULT_ZOOM})")
    args = ap.parse_args(argv)
    QubitCatalogueViewer(args.catalogue_dir, zoom=args.zoom).run()


if __name__ == "__main__":
    main()
