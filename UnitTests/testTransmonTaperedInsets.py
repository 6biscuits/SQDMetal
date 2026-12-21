import unittest

import shapely
from shapely.affinity import scale
import qiskit_metal as metal
from qiskit_metal import Dict

from SQDMetal.Comps.Qubits import TransmonTaperedInsets


def pads(**options):
    """(pad_top, pad_bot) shapely polygons of a TransmonTaperedInsets at the origin, in mm."""
    design = metal.designs.DesignPlanar()
    q = TransmonTaperedInsets(design, "Q1", options=Dict(**options))
    g = q.qgeometry_table("poly").set_index("name")["geometry"]
    return g["pad_top"], g["pad_bot"]


def mirror_mismatch_um2(geom, x0=0.0):
    """Area (um^2) by which a geometry differs from its mirror image about the vertical line x = x0."""
    return geom.symmetric_difference(scale(geom, xfact=-1, origin=(x0, 0))).area * 1e6


class TestTransmonTaperedInsets(unittest.TestCase):
    # The tapers of the notebook design family: a short, wide taper and the default 50um pad fillet. Filleting
    # the pad after the taper was added left a ~2um notch on one side of the taper tip.
    TAPER = dict(pad_gap="50um", pad_width="950um", taper_height="20um", taper_width_base="200um",
                 taper_width_top="40um", connection_pads=Dict(readout=Dict(pad_gap="10um", pad_width="370um")))

    def test_pads_mirror_symmetric(self):
        for opts in (self.TAPER, {}, dict(self.TAPER, fillet_radius="20um"),
                     dict(self.TAPER, taper_height="0um"), dict(self.TAPER, inset_width="40um")):
            for pad in pads(**opts):
                self.assertTrue(pad.is_valid)
                self.assertEqual(pad.geom_type, "Polygon")
                self.assertLess(mirror_mismatch_um2(pad), 0.01, msg=str(opts))

    def test_offset_junction_taper_symmetric_about_its_centre(self):
        # taper centres in mm, for pad_width 950um, taper_width_base 200um and junction_x_offset -100um:
        #   False, 'right': pad_width/2 - 2*taper_width_base/3 + junction_x_offset
        #   'left':         -(pad_width/2 - 2*taper_width_base/3 + junction_x_offset)
        for centred, x0 in ((False, 0.475 - 0.200 * 2 / 3 - 0.100),
                            ("right", 0.475 - 0.200 * 2 / 3 - 0.100),
                            ("left", -(0.475 - 0.200 * 2 / 3 - 0.100))):
            opts = dict(self.TAPER, junction_centered=centred, junction_x_offset="-100um")
            for pad in pads(**opts):
                self.assertTrue(pad.is_valid)
                taper = pad.intersection(shapely.geometry.box(x0 - 0.15, -0.025, x0 + 0.15, 0.025))
                self.assertLess(mirror_mismatch_um2(taper, x0), 0.01, msg=str(centred))

    def test_taper_adds_no_metal_outside_gap(self):
        # The taper's 1um overlap strip under its base stuck out past the pad's rounded end as a sliver when the
        # taper sat near the pad end. Outside the gap between the pads, a tapered pad must equal the untapered one.
        for opts in ({}, self.TAPER, dict(junction_centered="left"), dict(self.TAPER, junction_centered="left"),
                     dict(self.TAPER, junction_centered=False), dict(self.TAPER, junction_centered="left",
                     junction_x_offset="50um"), dict(self.TAPER, junction_centered=False, junction_x_offset="50um")):
            gap = shapely.geometry.box(-1, -0.025 if "pad_gap" in opts else -0.05,
                                       1, 0.025 if "pad_gap" in opts else 0.05)
            for pad, bare in zip(pads(**opts), pads(**dict(opts, taper_height="0um"))):
                # the sliver was ~44um^2; allow for the pads' polygonised arcs
                self.assertLess(pad.difference(gap).symmetric_difference(bare).area * 1e6, 0.1, msg=str(opts))

    # Side connection pads (loc_W=+-1) have rounded corners and their wire runs along the pad's edge;
    # a wire starting at the pad's end met only the rounded corner (a single point of contact).
    SIDE_PAD = Dict(loc_W="1", loc_H="1", pad_width="150um", pad_height="30um", pad_gap="20um",
                    cpw_width="10um", cpw_gap="6um", fillet_radius_inner="10um", fillet_radius_outer="0um")

    def connection_pad(self, **pad):
        design = metal.designs.DesignPlanar()
        q = TransmonTaperedInsets(design, "Q1", options=Dict(connection_pads=Dict(bus=Dict(**pad))))
        polys = q.qgeometry_table("poly").set_index("name")["geometry"]
        paths = q.qgeometry_table("path").set_index("name")
        return q, polys["bus_connector_pad"], paths.loc["bus_wire"]

    def test_connection_pad_wire_joins_pad(self):
        for orientation in (0, 90, 180):
            for loc in (("1", "1"), ("-1", "1"), ("1", "-1"), ("0", "1")):
                pad_opts = dict(self.SIDE_PAD, loc_W=loc[0], loc_H=loc[1])
                design = metal.designs.DesignPlanar()
                q = TransmonTaperedInsets(design, "Q1", options=Dict(
                    orientation=orientation, connection_pads=Dict(bus=Dict(**pad_opts))))
                pad = q.qgeometry_table("poly").set_index("name")["geometry"]["bus_connector_pad"]
                wire = q.qgeometry_table("path").set_index("name").loc["bus_wire"]
                # the wire's whole start face (cpw_width wide) must lie on pad metal
                (x0, y0), (x1, y1) = wire.geometry.coords[:2]
                length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
                nx, ny = -(y1 - y0) / length * wire.width / 2, (x1 - x0) / length * wire.width / 2
                face = shapely.geometry.LineString([(x0 + nx, y0 + ny), (x0 - nx, y0 - ny)])
                self.assertAlmostEqual(face.intersection(pad.buffer(1e-9)).length * 1e3, 10.0, places=3,
                                       msg=f"orientation={orientation}, loc={loc}")

    def test_connection_pad_length(self):
        q, _, _ = self.connection_pad(**self.SIDE_PAD)
        # side pad: 10um from the wire's centre line (5um up) to the pad's (15um), then the 140um of
        # pad beyond the 10um the wire runs into it
        self.assertAlmostEqual(q.get_connection_pad_length_mm("bus") * 1e3, 150.0, places=6)
        q, _, _ = self.connection_pad(**dict(self.SIDE_PAD, loc_W="0"))
        # centre pad: half the height, then one arm
        self.assertAlmostEqual(q.get_connection_pad_length_mm("bus") * 1e3, 90.0, places=6)


if __name__ == "__main__":
    unittest.main()
