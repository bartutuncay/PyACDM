import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).parents[1]))

from demo_normal_crack_spacing import (
    build_point_records,
    calculate_stress_field,
    calculate_stress_transfer,
    displacement_geometry,
    latin_hypercube_nodes,
    load_dic,
    populate_eikonal_fields,
    sample_eikonal_crack_spacing,
    save_results,
    single_source_eikonal_to_cracks,
)


class DisplacementGeometryTests(unittest.TestCase):
    def test_positions_displacements_magnitudes_and_normals_are_stored(self):
        x = np.array([[1.0, 2.0]])
        y = np.array([[3.0, 4.0]])
        u = np.array([[3.0, 0.0]])
        v = np.array([[4.0, 0.0]])

        result = displacement_geometry(x, y, u, v)

        np.testing.assert_allclose(result["original_position"], [[[1, 3], [2, 4]]])
        np.testing.assert_allclose(result["displacement"], [[[3, 4], [0, 0]]])
        np.testing.assert_allclose(result["displacement_magnitude"], [[5, 0]])
        np.testing.assert_allclose(result["normal"], [[[0.6, 0.8], [0, 0]]])
        np.testing.assert_allclose(result["modified_position"], [[[4, 7], [2, 4]]])

    def test_stress_exists_only_in_valid_intact_material(self):
        strain = np.array([[0.1, 0.2, -0.3], [0.4, 0.5, 0.6]])
        valid = np.array([[True, True, True], [True, False, True]])
        cracks = np.array([[1, 0, 0], [0, 0, 2]])

        stress = calculate_stress_field(strain, valid, cracks, youngs_modulus=10.0)

        np.testing.assert_allclose(stress, [[0.0, 2.0, 0.0], [4.0, 0.0, 0.0]])

    def test_stress_transfer_is_zero_at_cracks_and_one_at_midspan(self):
        distance_a = np.array([[np.nan, 1.0, 2.0, 3.0, np.nan]])
        distance_b = np.array([[np.nan, 3.0, 2.0, 1.0, np.nan]])
        valid = np.ones((1, 5), dtype=bool)
        cracks = np.array([[1, 0, 0, 0, 2]])

        transfer = calculate_stress_transfer(
            distance_a, distance_b, valid, cracks
        )

        np.testing.assert_allclose(transfer, [[0.0, 0.75, 1.0, 0.75, 0.0]])


class SampledEikonalTests(unittest.TestCase):
    def setUp(self):
        rows, columns = np.indices((5, 5), dtype=float)
        self.positions = np.stack((columns, rows), axis=-1)
        self.normals = np.zeros((5, 5, 2), dtype=float)
        self.normals[..., 0] = 1.0
        self.valid = np.ones((5, 5), dtype=bool)
        self.labels = np.zeros((5, 5), dtype=np.int32)
        self.labels[:, 0] = 1
        self.labels[:, 4] = 2
        self.material_ids = np.arange(25, dtype=np.int64).reshape(5, 5) + 100

    def test_single_source_reaches_bracketing_cracks(self):
        result = single_source_eikonal_to_cracks(
            (2, 2),
            self.valid,
            self.labels,
            self.positions,
            self.normals[2, 2],
        )

        self.assertIsNotNone(result)
        self.assertEqual((result.crack_a, result.crack_b), (1, 2))
        self.assertAlmostEqual(result.distance_a, 2.0)
        self.assertAlmostEqual(result.distance_b, 2.0)
        self.assertAlmostEqual(result.spacing, 4.0)

    def test_single_source_can_ignore_normal_side_constraint(self):
        result = single_source_eikonal_to_cracks(
            (2, 2),
            self.valid,
            self.labels,
            self.positions,
            np.array([0.0, 1.0]),
            require_bracketing=False,
        )

        self.assertIsNotNone(result)
        self.assertEqual((result.crack_a, result.crack_b), (1, 2))
        self.assertAlmostEqual(result.spacing, 4.0)

    def test_lhs_samples_populate_spacing_between_cracks(self):
        samples = sample_eikonal_crack_spacing(
            self.valid,
            self.labels,
            self.normals,
            self.positions,
            sample_count=8,
            random_seed=3,
        )
        fields = populate_eikonal_fields(
            self.valid,
            self.labels,
            self.positions,
            samples,
            neighbours=4,
        )

        material = self.labels == 0
        self.assertEqual(len(samples["grid_indices"]), 8)
        np.testing.assert_allclose(fields["spacing"][material], 4.0)
        self.assertTrue(np.all(np.isnan(fields["spacing"][~material])))
        np.testing.assert_array_equal(
            fields["crack_pairs"][material],
            np.tile([1, 2], (np.count_nonzero(material), 1)),
        )

    def test_point_records_store_dense_eikonal_and_stress_fields(self):
        dic = {
            "valid": self.valid,
            "material_id": self.material_ids,
            "source_row": np.indices((5, 5))[0],
            "source_column": np.indices((5, 5))[1],
        }
        geometry = {
            "original_position": self.positions,
            "displacement": self.normals,
            "displacement_magnitude": np.ones((5, 5)),
            "normal": self.normals,
            "modified_position": self.positions + self.normals,
        }
        samples = sample_eikonal_crack_spacing(
            self.valid,
            self.labels,
            self.normals,
            geometry["modified_position"],
            sample_count=8,
        )
        fields = populate_eikonal_fields(
            self.valid,
            self.labels,
            geometry["modified_position"],
            samples,
            neighbours=4,
        )
        transfer = calculate_stress_transfer(
            fields["distance_a"],
            fields["distance_b"],
            self.valid,
            self.labels,
        )
        stress = calculate_stress_field(
            np.full((5, 5), 0.1),
            self.valid,
            self.labels,
            youngs_modulus=10.0,
            transfer=transfer,
        )
        records = build_point_records(
            dic, geometry, self.labels, fields, stress, transfer
        )

        cracked = records["crack_label"] > 0
        self.assertTrue(np.all(np.isnan(records["crack_spacing"][cracked])))
        np.testing.assert_allclose(records["crack_spacing"][~cracked], 4.0)
        np.testing.assert_allclose(
            records["modified_x"], records["original_x"] + records["displacement_u"]
        )
        self.assertTrue(np.all(records["stress"][cracked] == 0.0))
        self.assertTrue(np.all(records["stress"][~cracked] > 0.0))
        self.assertTrue(np.all(records["stress"][~cracked] <= 1.0))

    def test_saved_results_include_samples_and_dense_fields(self):
        samples = sample_eikonal_crack_spacing(
            self.valid,
            self.labels,
            self.normals,
            self.positions,
            sample_count=8,
        )
        fields = populate_eikonal_fields(
            self.valid, self.labels, self.positions, samples, neighbours=4
        )
        transfer = calculate_stress_transfer(
            fields["distance_a"],
            fields["distance_b"],
            self.valid,
            self.labels,
        )
        stress = calculate_stress_field(
            np.ones((5, 5)), self.valid, self.labels, transfer=transfer
        )
        dic = {
            "valid": self.valid,
            "material_id": self.material_ids,
            "source_row": np.indices((5, 5))[0],
            "source_column": np.indices((5, 5))[1],
        }
        geometry = {
            "original_position": self.positions,
            "displacement": self.normals,
            "displacement_magnitude": np.ones((5, 5)),
            "normal": self.normals,
            "modified_position": self.positions,
        }
        results = {
            "valid": self.valid,
            "cracks": self.labels,
            "crack_spacing": fields["spacing"],
            "distance_a": fields["distance_a"],
            "distance_b": fields["distance_b"],
            "crack_pairs": fields["crack_pairs"],
            "stress_transfer": transfer,
            "stress": stress,
            "youngs_modulus": None,
            "eikonal_samples": samples,
            "points": build_point_records(
                dic,
                geometry,
                self.labels,
                fields,
                stress,
                transfer,
            ),
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "spacing.npz"
            save_results(output, results)
            with np.load(output, allow_pickle=False) as saved:
                self.assertEqual(saved["points"].shape, (25,))
                self.assertEqual(saved["lhs_grid_indices"].shape, (8, 2))
                np.testing.assert_allclose(saved["lhs_spacing"], 4.0)
                np.testing.assert_allclose(
                    saved["crack_spacing"], fields["spacing"], equal_nan=True
                )
                np.testing.assert_allclose(saved["stress"], results["stress"])

    def test_lhs_nodes_are_unique_valid_material_nodes(self):
        material = self.valid & (self.labels == 0)
        nodes = latin_hypercube_nodes(material, self.positions, 12, random_seed=2)

        self.assertEqual(len(np.unique(nodes, axis=0)), 12)
        self.assertTrue(np.all(material[nodes[:, 0], nodes[:, 1]]))


class BundledDataTests(unittest.TestCase):
    def test_bundled_eth_fields_load_without_scipy(self):
        root = Path(__file__).parents[2]
        data_dir = (
            root
            / "test"
            / "TESTDATA (ETH Zurich)"
            / "Test 1 (concrete - medium scale)"
        )

        dic = load_dic(data_dir / "Medium-08.mat", data_dir / "Medium-02.mat", stride=20)

        self.assertEqual(dic["X"].shape, dic["U"].shape)
        self.assertGreater(np.count_nonzero(dic["valid"]), 100)
        self.assertEqual(dic["material_id"][0, 0], 0)


if __name__ == "__main__":
    unittest.main()
