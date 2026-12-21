import unittest

import numpy as np
import pandas as pd
from qiskit_metal import Dict

from SQDMetal.Comps.Qubits import TransmonTaperedInsets
from SQDMetal.Utilities.QubitCatalogueViewer import (build_cell, derived_params, design_targets, entry_label,
                                                     entry_options, g_from_capacitances, target_miss,
                                                     find_geometry, geometry_outlines, linked_candidates,
                                                     launch, make_icon, matching_rows, option_columns,
                                                     options_to_code, qubit_class)


def record(builder="default"):
    qubit = Dict(pad_gap="85.0um", pad_width="1200.0um", pocket_width="1400.0um",
                 connection_pads=Dict(readout=Dict(pad_gap="5.0um", pad_width="370.0um", cpw_width="10um",
                                                   cpw_gap="6um")))
    return dict(spec=dict(qubit=qubit, variant=Dict(pad_width="1200.0um"),
                          cell=dict(qubit_class="TransmonTaperedInsets", readout_pin="readout",
                                    stub_length="300um", cpw_width="", cpw_gap="", cell_size="3mm",
                                    builder=builder),
                          mesh={}, sim={}, mode="simPC"))


class TestQubitCatalogueViewer(unittest.TestCase):
    def test_options_to_code_round_trip(self):
        opts = Dict(pad_gap="85.0um", fillet_resolution=16, connection_pads=Dict(readout=Dict(pad_gap="5um"), b=Dict()))
        code = options_to_code(opts)
        self.assertEqual(eval(code, {"Dict": Dict}), opts)
        self.assertIn('pad_gap="85.0um"', code)

    def test_entry_options_scopes(self):
        rec = record()
        self.assertEqual(dict(entry_options(rec, "swept")), {"pad_width": "1200.0um"})
        cat = entry_options(rec, "catalogue")
        self.assertEqual(cat.connection_pads.readout.pad_width, "370.0um")
        full = entry_options(rec, "complete")
        self.assertEqual(full.pad_gap, "85.0um")                                # entry value wins
        self.assertEqual(full.taper_height, TransmonTaperedInsets.default_options.taper_height)   # class default
        self.assertEqual(list(full.connection_pads), ["readout"])               # only the real pads
        self.assertEqual(full.connection_pads.readout.pad_height,
                         TransmonTaperedInsets.default_options._default_connection_pads.pad_height)
        for k in ("pos_x", "pos_y", "orientation", "_default_connection_pads"):
            self.assertNotIn(k, full)
        with self.assertRaises(ValueError):
            entry_options(rec, "nope")

    def test_build_cell(self):
        design, q = build_cell(record())
        self.assertIn(q, design.components)
        self.assertIn("stub", design.components)
        design, q = build_cell(record("chip"))          # imported from a chip: the qubit alone
        self.assertNotIn("stub", design.components)

    def test_qubit_class(self):
        self.assertIs(qubit_class("TransmonTaperedInsets"), TransmonTaperedInsets)
        with self.assertRaises(ValueError):
            qubit_class("NoSuchQubit")

    def test_derived_params(self):
        self.assertEqual(derived_params(0.14), {})
        d = derived_params(0.14, f01_GHz=3.0, f_r_GHz=6.5, g_MHz=170.0, J_c_uA_um2=0.25)
        self.assertGreater(d["E_J_over_E_C"], 50)
        self.assertLess(d["alpha_MHz"], 0)
        self.assertGreater(d["jj_width_um"], 0)
        self.assertAlmostEqual(d["delta_GHz"], -3.5)
        alpha = d["alpha_MHz"] * 1e-3
        self.assertAlmostEqual(d["chi_MHz"], 0.17 ** 2 / -3.5 * alpha / (-3.5 + alpha) * 1e3)

    @staticmethod
    def sweep_table():
        # pad_width sweep with pocket_width = pad_width + 200 (linked), E_C falling with pad_width;
        # plus rows that differ in another option or the mesh (must not be used), and an unfinished one
        rows = []
        for i, (pw, ec) in enumerate([(800, 0.20), (1000, 0.17), (1200, 0.15), (1200, 0.152)]):
            rows.append(dict(key=f"k{i}", pw=pw, ec=ec, gap=85.0, mesh=1e-5, status="done"))
        rows += [dict(key="other_gap", pw=1000, ec=0.10, gap=90.0, mesh=1e-5, status="done"),
                 dict(key="other_mesh", pw=1000, ec=0.10, gap=85.0, mesh=2e-5, status="done"),
                 dict(key="pending", pw=1100, ec=float("nan"), gap=85.0, mesh=1e-5, status="prepared")]
        out = []
        for r in rows:
            out.append({"key": r["key"], "status": r["status"], "swept": "{}",
                        "pad_gap": f"{r['gap']}um", "pad_gap_um": r["gap"],
                        "pad_width": f"{r['pw']}um", "pad_width_um": float(r["pw"]),
                        "pocket_width": f"{r['pw'] + 200}um", "pocket_width_um": float(r["pw"] + 200),
                        "taper_height": "40um", "taper_height_um": 40.0,
                        "mesh.min_size": r["mesh"], "cell.builder": "default",
                        "E_C_GHz": r["ec"], "C_sigma_fF": 100.0, "result.g_MHz": 1.0})
        return pd.DataFrame(out)

    def test_matching_and_linked(self):
        t = self.sweep_table()
        self.assertEqual(set(matching_rows(t, "k0", {"pad_width", "pocket_width"})["key"]), {"k0", "k1", "k2", "k3"})
        self.assertEqual(set(matching_rows(t, "k0", {"pad_width"})["key"]), {"k0"})     # pocket held fixed
        self.assertEqual(linked_candidates(t, "k0", "pad_width"), ["pocket_width"])
        self.assertNotIn("result.g_MHz", option_columns(t))
        self.assertNotIn("pad_width_um", option_columns(t))
        self.assertIn("mesh.min_size", option_columns(t))

    def test_find_geometry(self):
        t = self.sweep_table()
        r = find_geometry(t, "k0", "pad_width", 0.16, linked=["pocket_width"])
        # points: 800 -> 0.20, 1000 -> 0.17, 1200 -> 0.151 (repeats averaged)
        self.assertEqual(len(r["points"]), 3)
        x = 1000 + (0.16 - 0.17) * (1200 - 1000) / (0.151 - 0.17)
        self.assertAlmostEqual(r["value_um"], x, places=6)
        self.assertFalse(r["extrapolated"])
        self.assertAlmostEqual(r["linked"]["pocket_width"], x + 200, places=6)
        self.assertNotIn("other_gap", r["keys"])
        self.assertNotIn("other_mesh", r["keys"])
        r = find_geometry(t, "k0", "pad_width", 0.14, linked=["pocket_width"])
        self.assertTrue(r["extrapolated"])
        self.assertGreater(r["value_um"], 1200)
        with self.assertRaises(ValueError):          # pocket held fixed -> only one point
            find_geometry(t, "k0", "pad_width", 0.16)
        with self.assertRaises(ValueError):
            find_geometry(t, "k0", "nope", 0.16)

    def test_geometry_outlines(self):
        design, q = build_cell(record())
        metal, etched = geometry_outlines(design)
        self.assertTrue(metal and etched)

    def test_entry_label(self):
        self.assertEqual(entry_label({"result.design": "D1", "result.selected": True}), "D1 *")
        self.assertEqual(entry_label({"source.design": "chip", "source.qubit": "Q2", "result.design": float("nan")}), "chip/Q2")
        self.assertEqual(entry_label({}), "")

    def test_make_icon(self):
        img = make_icon(128)
        self.assertEqual(img.size, (128, 128))
        self.assertEqual(img.getpixel((0, 0))[3], 0)            # transparent corner
        self.assertEqual(img.getpixel((64, 30))[3], 255)        # the badge
        self.assertTrue(callable(launch))

    def test_design_targets(self):
        t = design_targets(6.5, f01_GHz=3.0, chi_MHz=-0.35, min_EJ_EC=60, min_jj_width_um=0.2, J_c_uA_um2=0.25,
                           ec_margin_pct=1)
        self.assertAlmostEqual(t["E_C_GHz"], t["E_C_limit_ratio_GHz"] * 0.99)      # E_J/E_C binds here
        self.assertLess(t["E_C_limit_ratio_GHz"], t["E_C_limit_jj_GHz"])
        self.assertFalse(t["violates"])
        self.assertGreater(t["E_J_over_E_C"], 60)
        self.assertGreater(t["jj_width_um"], 0.2)
        # g <-> chi round trip, and delta instead of f01
        back = design_targets(6.5, delta_GHz=-3.5, g_MHz=t["g_MHz"], E_C_GHz=t["E_C_GHz"])
        self.assertAlmostEqual(back["chi_MHz"], -0.35)
        self.assertAlmostEqual(back["E_J_GHz"], t["E_J_GHz"])
        self.assertEqual(design_targets(6.5, f01_GHz=3.0, g_MHz=170, E_C_GHz=0.2, min_EJ_EC=60)["violates"],
                         ["E_J/E_C >= 60"])
        for bad in (dict(f01_GHz=3.0, chi_MHz=0.35, E_C_GHz=0.14),          # wrong sign of chi
                    dict(f01_GHz=3.0, delta_GHz=-3.5, chi_MHz=-0.3, E_C_GHz=0.14),
                    dict(f01_GHz=3.0, chi_MHz=-0.3)):                         # no E_C and no limit
            with self.assertRaises(ValueError):
                design_targets(6.5, **bad)

    def test_g_from_capacitances_and_miss(self):
        caps = dict(C1_ground_fF=[80.0, 80.0], C2_ground_fF=[130.0, 130.0], C12_fF=[60.0, 60.0],
                    C1_readout_fF=[25.0, 0.0], C2_readout_fF=[2.0, 0.0])
        g = g_from_capacitances(caps, 3.0, 6.5)
        self.assertGreater(g[0], 0)
        self.assertTrue(np.isnan(g[1]))                                         # no readout conductor
        self.assertGreater(g_from_capacitances(dict(caps, C1_readout_fF=[30.0, 0.0]), 3.0, 6.5)[0], g[0])
        target = dict(E_C_GHz=0.15, g_MHz=100.0)
        np.testing.assert_allclose(target_miss([0.15, 0.165, 0.15], [100.0, 100.0, np.nan], target), [0, 10, 0])
        self.assertAlmostEqual(float(target_miss(0.165, 110.0, target)), np.hypot(10, 10))


if __name__ == "__main__":
    unittest.main()
