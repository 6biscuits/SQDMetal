import unittest

import numpy as np

from SQDMetal.Utilities.QubitDesigner import JosephsonJunctionDesigner


class TestJosephsonJunctionDesigner(unittest.TestCase):
    def setUp(self):
        self.jjd = JosephsonJunctionDesigner(Tc=1.2, R_ratio=1.1, t_bottom=30e-9, n_sidewalls=2)
        self.jj = (200e-9, 150e-9)
        self.squid = [(200e-9, 150e-9), (100e-9, 150e-9)]

    def test_areas(self):
        self.assertAlmostEqual(self.jjd.get_area(self.jj, False), 200e-9*150e-9, delta=1e-24)
        self.assertAlmostEqual(self.jjd.get_area(self.jj, True), 150e-9*(200e-9+60e-9), delta=1e-24)
        self.assertAlmostEqual(self.jjd.get_area(self.squid, False), 300e-9*150e-9, delta=1e-24)
        self.assertAlmostEqual(self.jjd.get_asymmetry(self.squid, False), 1/3)

    def test_Jc_R_RT_roundtrip(self):
        for geom in (self.jj, self.squid):
            for sw in (True, False):
                Jc = self.jjd.get_Jc(8e3, geom, sw)
                self.assertAlmostEqual(self.jjd.get_R_RT(Jc, geom, sw) / 8e3, 1.0, places=12)
        #Sidewalls increase the area and hence reduce Jc
        self.assertLess(self.jjd.get_Jc(8e3, self.jj, True), self.jjd.get_Jc(8e3, self.jj, False))

    def test_ambegaokar_baratoff(self):
        #~140 GHz.kOhm rule of thumb for Al (Tc=1.2 K)
        jjd = JosephsonJunctionDesigner()
        self.assertAlmostEqual(jjd.get_EJ_from_R_RT(10e3) * 10e3 / 1e9 / 1e3, 142.6, delta=1.0)
        self.assertAlmostEqual(jjd.get_R_RT_from_EJ(jjd.get_EJ_from_R_RT(7e3)) / 7e3, 1.0, places=12)

    def test_EJ_from_qubit(self):
        EJ, EC = 15e9, 250e6
        f = self.jjd.get_qubit_freq(EJ, EC)
        self.assertAlmostEqual(self.jjd.get_EJ(f, EC) / EJ, 1.0, places=12)
        #SQUID: flux-tuned frequency maps back to EJ_sum
        f = self.jjd.get_qubit_freq(EJ, EC, flux=0.3, d=0.2)
        self.assertAlmostEqual(self.jjd.get_EJ(f, EC, flux=0.3, d=0.2) / EJ, 1.0, places=12)
        self.assertAlmostEqual(self.jjd.get_flux_factor(0.5, 0.2), 0.2)

    def test_LJ_and_EC(self):
        Ic = 30e-9
        EJ = self.jjd.get_EJ_from_Ic(Ic)
        self.assertAlmostEqual(self.jjd.get_LJ(EJ) / (2.067833848e-15/(2*np.pi*Ic)), 1.0, places=8)
        self.assertAlmostEqual(self.jjd.get_EC(77.5e-15) / 1e6, 250.0, delta=1.0)
        self.assertAlmostEqual(self.jjd.get_required_area(EJ, 1e6) / (Ic/1e6), 1.0, places=12)

    def test_characterise(self):
        res = self.jjd.characterise(8e3, self.squid, EC=250e6, print_results=False)
        self.assertIn("asymmetry", res)
        self.assertAlmostEqual(res["fQubit_Hz"], self.jjd.get_qubit_freq(res["EJ_Hz"], 250e6))


if __name__ == '__main__':
    unittest.main()
