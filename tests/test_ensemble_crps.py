"""Formula, spatial indexing, temporal averaging, and evaluation integration tests."""
from contextlib import redirect_stdout
import csv
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ensemble_crps as crps
import evaluate_afm_ensemble_criteria as evaluator
from summarize_afm_evaluations import collect_method_rows


class MarginalCrpsTests(unittest.TestCase):
    def test_matches_exact_pairwise_definition(self):
        rng = np.random.default_rng(9)
        x, y = rng.normal(size=(7, 5)), rng.normal(size=5)
        expected = np.abs(x - y).mean(axis=0) - 0.5 * np.abs(x[:, None] - x[None, :]).mean(axis=(0, 1))
        np.testing.assert_allclose(crps.marginal_crps(x, y), expected, atol=1e-14)

    def test_known_empirical_distribution(self):
        np.testing.assert_allclose(crps.marginal_crps([[0, 2], [2, 4]], [1, 3]), [0.5, 0.5])

    def test_deterministic_forecast_reduces_to_absolute_error(self):
        np.testing.assert_equal(crps.marginal_crps([[2, 7, 0]], [3, 2, 0]), [1, 5, 0])

    def test_duplicate_members_leave_empirical_distribution_unchanged(self):
        x, y = np.array([[1, 3], [5, 9], [4, 2]]), np.array([3, 4])
        np.testing.assert_allclose(crps.marginal_crps(x, y), crps.marginal_crps(np.repeat(x, 3, axis=0), y))

    def test_large_common_offset_does_not_change_score(self):
        x, y = np.array([[1, 3], [5, 9], [4, 2]], dtype=float), np.array([3, 4])
        np.testing.assert_equal(crps.marginal_crps(x, y), crps.marginal_crps(x + 1e12, y + 1e12))

    def test_rejects_empty_misaligned_and_nonfinite_data(self):
        for x, y in (([], []), (np.empty((0, 2)), [1, 2]), ([[1, 2]], [1]),
                     ([[np.nan]], [0]), ([[1]], [np.inf])):
            with self.subTest(samples=x), self.assertRaises(ValueError):
                crps.marginal_crps(x, y)

    def test_grid_mapping_preserves_valid_cell_order(self):
        mask = np.array([[False, True, False], [True, False, True]])
        grid = crps.score_grid(np.array([11, 22, 33]), mask)
        np.testing.assert_equal(grid[mask], [11, 22, 33])
        self.assertTrue(np.isnan(grid[~mask]).all())

    def test_products_average_each_location_over_dates(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(crps, "save_crps_map") as render:
            output = Path(directory)
            daily = np.array([[1, 9], [7, 3]])
            mask = np.array([[False, True], [True, False]])
            crps.save_crps_products(output, ["2022-01-01", "2022-01-02"], daily,
                                    [[10, 2], [0, 2]], mask, [23, 24], [120, 121])
            np.testing.assert_equal(np.load(output / "mean_crps_valid.npy"), [4, 6])
            np.testing.assert_equal(np.load(output / "daily_crps_valid.npy"), daily)
            self.assertEqual(render.call_count, 3)
            self.assertTrue(all(call.args[-1] == 10 for call in render.call_args_list))
            with (output / "mean_crps_by_location.csv").open() as handle:
                locations = list(csv.DictReader(handle))
            self.assertEqual((locations[0]["latitude"], locations[0]["longitude"]), ("23.0", "121.0"))
            self.assertEqual(float(locations[1]["mean_crps"]), 6)


class DateSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inference = importlib.import_module("infer_cnn_afm_mlp")

    def test_all_365_dates_include_dry_days_and_exclude_other_years(self):
        dates = np.arange("2021-12-31", "2023-01-02", dtype="datetime64[D]")
        target = np.zeros((len(dates), 3))
        selected = self.inference.select_split_indices(dates, target, "test")
        self.assertEqual(len(selected), 365)
        self.assertEqual(str(dates[selected[0]]), "2022-01-01")
        self.assertEqual(str(dates[selected[-1]]), "2022-12-31")

    def test_heavy_filter_is_explicit(self):
        dates = np.array(["2022-01-01", "2022-01-02"], dtype="datetime64[D]")
        target = np.array([[0, 0], [40, 0]])
        np.testing.assert_equal(self.inference.select_split_indices(dates, target, "test"), [0, 1])
        np.testing.assert_equal(self.inference.select_split_indices(dates, target, "test", "heavy", 30), [1])


class EvaluationIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.arrays, self.inference = self.root / "arrays", self.root / "runs/method/inference"
        self.arrays.mkdir()
        self.mask = np.array([[True, True], [True, False]])
        self.dates = np.array(["2022-01-01", "2022-01-02", "2022-01-03"], dtype="datetime64[D]")
        np.save(self.arrays / "dates.npy", self.dates)
        np.save(self.arrays / "tccip_005_valid_mask.npy", self.mask)
        np.save(self.arrays / "tccip_005_lat.npy", [23, 23.1])
        np.save(self.arrays / "tccip_005_lon.npy", [120, 120.1])
        wrf = np.zeros((3, 2, 2), dtype=np.float32)
        for index, offset in enumerate((2, 10, 4)):
            target = np.array([1, 2, 3], dtype=np.float32)
            day = self.inference / "inference_data" / str(self.dates[index])
            day.mkdir(parents=True)
            np.save(day / "target_valid.npy", target)
            np.save(day / "prediction_samples_valid.npy", np.repeat((target + offset)[None], 3, axis=0))
            wrf[index, self.mask] = target + 1
        np.save(self.arrays / "wrf_regridded_full_grid.npy", wrf)

    def evaluate(self, extra=()):
        with redirect_stdout(io.StringIO()), patch.object(crps, "save_crps_map"), \
                patch.object(evaluator, "save_distribution_plot"), \
                patch.object(evaluator, "save_daily_bar_plot"), \
                patch.object(evaluator, "save_afm_vs_wrf_bar_plot"):
            evaluator.main(["--inference-dir", str(self.inference), "--arrays-dir", str(self.arrays),
                            "--energy-pairs", "20", "--pair-chunk-size", "2", *extra])
        return self.inference / "evaluation_criteria"

    def test_daily_scores_temporal_means_and_raw_wrf(self):
        output = self.evaluate()
        summary = json.loads((output / "summary.json").read_text())
        np.testing.assert_allclose(np.load(output / "crps/mean_crps_valid.npy"), np.repeat(16 / 3, 3))
        self.assertAlmostEqual(summary["mean_daily_energy_score"], 16 / 3)
        self.assertEqual(summary["median_daily_energy_score"], 4)
        self.assertEqual(summary["mean_daily_wrf_energy_score"], 1)
        self.assertEqual(summary["mean_daily_wrf_crps"], 1)
        self.assertFalse(summary["complete_test_year"])
        self.assertEqual(summary["expected_test_dates"], 365)
        with (output / "daily_criteria.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 3)
        self.assertEqual([float(row["energy_score"]) for row in rows], [2, 10, 4])

    def test_reuse_still_recomputes_crps_and_updates_maps(self):
        output = self.evaluate()
        np.save(output / "crps/mean_crps_valid.npy", [-999, -999, -999])
        self.evaluate(["--reuse-afm-criteria"])
        np.testing.assert_allclose(np.load(output / "crps/mean_crps_valid.npy"), np.repeat(16 / 3, 3))

    def test_deduplicates_legacy_and_current_date_directories(self):
        duplicate = self.inference / "2022-01-01"
        duplicate.mkdir()
        (duplicate / "prediction_samples_valid.npy").touch()
        directories = evaluator.locate_day_directories(self.inference)
        self.assertEqual(len(directories), 3)
        self.assertEqual(directories[0].parent.name, "inference_data")

    def test_default_evaluation_excludes_non_test_dates(self):
        non_test = self.inference / "inference_data/2021-12-31"
        non_test.mkdir()
        (non_test / "prediction_samples_valid.npy").touch()
        output = self.evaluate()
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(summary["test_dates"], 3)
        self.assertEqual(summary["evaluation_split"], "test")

    def test_method_summary_explicitly_excludes_partial_year_by_default(self):
        self.evaluate()
        with redirect_stdout(io.StringIO()):
            self.assertEqual(collect_method_rows(self.root / "runs"), [])
        rows = collect_method_rows(self.root / "runs", include_partial=True)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["method"], "raw_WRF")
        self.assertEqual(rows[1]["method"], "method")
        self.assertAlmostEqual(rows[1]["mean_energy_score"], 16 / 3)

    def test_method_summary_rejects_different_dates(self):
        output = self.evaluate()
        summary = json.loads((output / "summary.json").read_text())
        summary["evaluation_dates"] = ["2022-02-01", "2022-02-02", "2022-02-03"]
        other = self.root / "runs/other/inference/evaluation_criteria"
        other.mkdir(parents=True)
        (other / "summary.json").write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, "different dates"):
            collect_method_rows(self.root / "runs", include_partial=True)

    def test_full_calendar_pipeline_and_method_average(self):
        calendar = np.arange("2022-01-01", "2023-01-01", dtype="datetime64[D]")
        target = np.array([1, 2, 3], dtype=np.float32)
        offsets = np.resize([2, 10, 4], len(calendar))
        np.save(self.arrays / "dates.npy", calendar)
        wrf = np.zeros((len(calendar), 2, 2), dtype=np.float32)
        wrf[:, self.mask] = target + 1
        np.save(self.arrays / "wrf_regridded_full_grid.npy", wrf)
        for date, offset in zip(calendar, offsets):
            day = self.inference / "inference_data" / str(date)
            day.mkdir(exist_ok=True)
            np.save(day / "target_valid.npy", target)
            np.save(day / "prediction_samples_valid.npy", np.repeat((target + offset)[None], 3, axis=0))
        output = self.evaluate()
        summary = json.loads((output / "summary.json").read_text())
        self.assertTrue(summary["complete_test_year"])
        self.assertEqual(summary["test_dates"], 365)
        self.assertEqual(np.load(output / "crps/daily_crps_valid.npy").shape, (365, 3))
        self.assertAlmostEqual(summary["mean_daily_energy_score"], float(offsets.mean()))
        rows = collect_method_rows(self.root / "runs")
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[1]["complete_2022"])
        self.assertAlmostEqual(rows[1]["mean_crps"], float(offsets.mean()))


if __name__ == "__main__":
    unittest.main()
