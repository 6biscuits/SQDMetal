import unittest

import numpy as np
import shapely
import qiskit_metal as metal
from qiskit_metal import Dict

from SQDMetal.Comps.Qubits import TransmonTaperedInsets
from SQDMetal.Comps.Junctions import JunctionDolanPinStretch

# pad_gap 39um and taper_height 10um leave 19um between the taper tips (at y = +-9.5um)
QUBIT = Dict(taper_height="10um", taper_width_base="50um", taper_width_top="20um", pad_gap="39um")
JJ = Dict(dist_extend="19um", finger_width="0.4um", squid_width="5.4um", prong_width="1um", stem_width="1um")


def junction(pin="pin_island", **jj):
    """(pad_T, pad_Fork, start, end) of a junction stretched across a TransmonTaperedInsets' gap, in mm."""
    design = metal.designs.DesignPlanar()
    TransmonTaperedInsets(design, "Q1", options=Dict(**QUBIT))
    opts = Dict(**dict(JJ, **jj))
    opts.pin_inputs = Dict(start_pin=Dict(component="Q1", pin=pin))
    j = JunctionDolanPinStretch(design, "JJ", options=opts)
    g = j.qgeometry_table("poly").set_index("name")["geometry"]
    start = np.array(design.components["Q1"].pins[pin]["middle"])
    end = start + np.array(design.components["Q1"].pins[pin]["normal"]) * j.p.dist_extend
    return g["pad1"], g["pad_Fork"], start, end


class TestJunctionDolanPinStretch(unittest.TestCase):

    def test_ends_are_flat_stems_on_the_pins(self):
        # The connector stubs were offset diagonally by half the stem width, leaving a rotated square at each end.
        for pin in ("pin_island", "pin_reservoir"):
            for reverse in (False, True):
                pad_T, pad_Fork, start, end = junction(pin, reverse=reverse)
                metal_ = shapely.union(pad_T, pad_Fork)
                self.assertEqual(pad_T.geom_type, "Polygon")
                self.assertEqual(pad_Fork.geom_type, "Polygon")
                # spans exactly start -> end along the (vertical) junction, nothing beyond
                ys = sorted((start[1], end[1]))
                self.assertAlmostEqual(metal_.bounds[1] * 1e3, ys[0] * 1e3, places=6, msg=(pin, reverse))
                self.assertAlmostEqual(metal_.bounds[3] * 1e3, ys[1] * 1e3, places=6, msg=(pin, reverse))
                # and is just the 1um stem near either end
                for y in ys:
                    near = metal_.intersection(shapely.box(-1, y - 0.0005, 1, y + 0.0005))
                    self.assertAlmostEqual((near.bounds[2] - near.bounds[0]) * 1e3, 1.0, places=6, msg=(pin, reverse))

    def test_x_offset_connectors_join_pins_to_stems(self):
        for reverse in (False, True):
            for dx in ("2um", "-2um"):
                pad_T, pad_Fork, start, end = junction(dist_x_offset=dx, reverse=reverse)
                self.assertEqual(pad_T.geom_type, "Polygon")
                self.assertEqual(pad_Fork.geom_type, "Polygon")
                near_T, near_F = (end, start) if reverse else (start, end)
                # each pad reaches its own pin (a point just inside the gap from it), and not the other one
                inward = np.sign(end[1] - start[1]) * np.array([0, 1e-4])
                self.assertTrue(pad_T.contains(shapely.Point(near_T + (inward if near_T is start else -inward))))
                self.assertTrue(pad_Fork.contains(shapely.Point(near_F + (inward if near_F is start else -inward))))
                self.assertFalse(pad_T.intersects(shapely.Point(near_F)))
                self.assertFalse(pad_Fork.intersects(shapely.Point(near_T)))


if __name__ == "__main__":
    unittest.main()
