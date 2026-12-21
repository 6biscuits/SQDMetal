import unittest

import qiskit_metal as metal
from qiskit_metal import Dict

from SQDMetal.Comps.Qubits import TransmonTaperedInsets
from SQDMetal.Comps.Junctions import JunctionDolanPinStretch
from SQDMetal.Utilities.PVD_Shadows import PVD_Shadows


def squid_design(layer, phi):
    """A Dolan SQUID on layer 2 across a transmon's 19um gap (the junction runs along y), with a two-step
    evaporation (at angle_phi = +-phi) set on the given layer."""
    design = metal.designs.DesignPlanar()
    TransmonTaperedInsets(design, "Q0", options=Dict(taper_height="10um", taper_width_base="50um",
                                                     taper_width_top="20um", pad_gap="39um", orientation=180))
    JunctionDolanPinStretch(design, "Q0_JJ", options=Dict(
        pin_inputs=Dict(start_pin=Dict(component="Q0", pin="pin_island")), dist_extend="19um",
        finger_width="0.4um", t_pad_width="0.385um", squid_width="5.4um", prong_width="1um", stem_width="1um",
        layer=2))
    design.chips["main"]["evaporations"] = Dict(**{f"layer{layer}": Dict(
        bottom_layer="330nm", top_layer="200nm", undercut="500nm",
        pvd1=Dict(angle_phi=str(phi), angle_theta="37", metal_thickness="40nm"),
        pvd2=Dict(angle_phi=str(phi - 180), angle_theta="37", metal_thickness="80nm"))})
    return design


class TestShadowLargestInterior(unittest.TestCase):
    def test_squid_loop_area(self):
        _, loop = PVD_Shadows(squid_design(layer=2, phi=90)).get_shadow_largest_interior_for_component("Q0_JJ")
        self.assertGreater(loop.area * 1e12, 5)     # um^2; inside the 5.4um-wide loop

    def test_no_evaporation_on_layer_is_a_clear_error(self):
        # With no evaporation profile for the junction's layer, only the (open) mask was used and the method
        # failed with "'NoneType' object has no attribute 'exterior'".
        pvd = PVD_Shadows(squid_design(layer=1, phi=90))
        with self.assertRaisesRegex(ValueError, "layer 2, which has no evaporation profile"):
            pvd.get_shadow_largest_interior_for_component("Q0_JJ")

    def test_open_shadows_are_a_clear_error(self):
        # evaporating across the junction (along x) does not close the loop
        pvd = PVD_Shadows(squid_design(layer=2, phi=180))
        with self.assertRaisesRegex(ValueError, "enclose no area"):
            pvd.get_shadow_largest_interior_for_component("Q0_JJ")


if __name__ == "__main__":
    unittest.main()
