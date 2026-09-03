import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from backend.Data2D import Data2D
from backend.graph_2d import grid_graph, knn_graph


class DICData2DTests(unittest.TestCase):
    def setUp(self):
        rows, columns = np.indices((4, 4), dtype=float)
        strain = np.zeros((4, 4), dtype=float)
        strain[1, 1] = 0.006
        strain[1, 2] = 0.008
        strain[2, 2] = 0.010
        self.source = {"X": columns, "Y": rows, "eyy": strain}

    def test_dic_grid_uses_physical_coordinates_and_threshold(self):
        dic = Data2D.from_dic(self.source)

        points = dic.build_dic_grid(5e-3)

        np.testing.assert_array_equal(
            points, np.array([[1.0, 1.0], [2.0, 1.0], [2.0, 2.0]])
        )
        np.testing.assert_array_equal(
            dic.results["grid_indices"], np.array([[1, 1], [1, 2], [2, 2]])
        )
        np.testing.assert_allclose(dic.results["grid_values"], [0.006, 0.008, 0.010])

    def test_dic_graph_follows_lattice_connectivity(self):
        dic = Data2D.from_dic(self.source)
        dic.build_dic_grid(5e-3)

        edges = dic.get_graph(connectivity=4)
        degree = dic.graph_centrality("degree", percentile=100)

        self.assertEqual(edges.shape, (4, 2))
        np.testing.assert_array_equal(degree, [0.0, 1.0, 0.0])

    def test_repeated_mesh_coordinates_are_not_treated_as_invalid(self):
        dic = Data2D.from_dic(self.source)

        self.assertTrue(np.all(dic["dic_valid_mask"]))

    def test_dominant_coordinate_sentinel_is_treated_as_invalid(self):
        rows, columns = np.indices((10, 10), dtype=float)
        physical_x = columns + rows * 0.01
        physical_y = rows + columns * 0.01
        physical_x[:6] = 999.0
        physical_y[:6] = -999.0
        source = {"X": physical_x, "Y": physical_y, "eyy": np.ones((10, 10))}

        dic = Data2D.from_dic(source)

        self.assertEqual(np.count_nonzero(dic["dic_valid_mask"]), 40)


class GraphGenerationTests(unittest.TestCase):
    def test_grid_graph_supports_four_and_eight_connectivity(self):
        mask = np.array([[True, True], [False, True]])

        _, edges_4 = grid_graph(mask, connectivity=4)
        _, edges_8 = grid_graph(mask, connectivity=8)

        self.assertEqual(edges_4.shape, (4, 2))
        self.assertEqual(edges_8.shape, (6, 2))

    def test_knn_graph_limits_k_and_can_reject_long_edges(self):
        points = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])

        edges = knn_graph(points, k=8)
        no_edges = knn_graph(points, k=1, max_distance=0.5)

        self.assertEqual(edges.shape, (6, 2))
        self.assertEqual(no_edges.shape, (0, 2))


if __name__ == "__main__":
    unittest.main()
