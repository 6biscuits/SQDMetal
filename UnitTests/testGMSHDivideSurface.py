import unittest

import shapely

from SQDMetal.PALACE.Utilities.GMSH_Geometry_Builder import GMSH_Geometry_Builder


def divide(area, metals, gaps=(), areas=None):
    # _divide_surface_with_area uses no GMSH or builder state
    builder = GMSH_Geometry_Builder.__new__(GMSH_Geometry_Builder)
    return builder._divide_surface_with_area(area, list(metals), list(gaps), [] if areas is None else areas)


class TestDivideSurfaceWithArea(unittest.TestCase):
    # a U: two arms (x 0-1 and 2-3) joined along the bottom (y 0-1), up to y = 3
    U = shapely.box(0, 0, 3, 3).difference(shapely.box(1, 1, 2, 3))

    def assert_pieces_are_polygons(self, pieces_list):
        for pieces in pieces_list:
            for name, piece in pieces.items():
                self.assertEqual(piece.geom_type, "Polygon", name)
                self.assertGreater(2 * piece.area / piece.length, 1e-7, name)     # no zero-width slivers

    def test_touching_edge_leaves_no_lines(self):
        # The area overlaps the left arm and touches the right arm along its edge (x = 2): the intersection is a
        # polygon plus a line, which GMSH could not draw ("'GeometryCollection' object has no attribute 'exterior'").
        area = shapely.box(0.5, 1.5, 2, 2.5)
        metals, _, areas = divide(area, [{"metal_0": self.U}])
        self.assert_pieces_are_polygons(metals)
        self.assertEqual(areas, [["metal_0i"]])
        self.assertAlmostEqual(sum(p.area for p in metals[0].values()), self.U.area)

    def test_near_coincident_edge_leaves_no_sliver(self):
        # the area covers a square up to 1e-11 short of its right edge: the cut left a 1e-11-wide sliver there
        # (its area, 1e-11, passed the area cutoff), which GMSH failed on ("Could not create line")
        square = shapely.box(0, 0, 1, 1)
        metals, _, areas = divide(shapely.box(-1, -1, 1 - 1e-11, 2), [{"metal_0": square}])
        self.assert_pieces_are_polygons(metals)
        self.assertEqual(list(metals[0]), ["metal_0i"])

    def test_second_area_splitting_a_piece_of_the_first(self):
        # the first area's piece is cut again by a second area: the first area then holds both parts of it
        metals, gaps, areas = divide(shapely.box(-1, 0.5, 4, 3), [{"metal_0": self.U}])
        metals, gaps, areas = divide(shapely.box(-1, 2, 4, 4), metals, gaps, areas)
        self.assert_pieces_are_polygons(metals)
        first, second = areas
        self.assertAlmostEqual(sum(metals[0][n].area for n in first), self.U.intersection(shapely.box(-1, 0.5, 4, 3)).area)
        self.assertAlmostEqual(sum(metals[0][n].area for n in second), self.U.intersection(shapely.box(-1, 2, 4, 4)).area)


if __name__ == "__main__":
    unittest.main()
