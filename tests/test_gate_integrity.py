"""Regression tests for missing or invalid quality evidence. NumPy only."""
import unittest
import numpy as np
from gate import edge_localization_error_px, evaluate_stage1, evaluate_stage2_neural


class Integrity(unittest.TestCase):
  def setUp(self):
    self.ref = np.full((2, 16, 16, 3), 0.2, dtype=np.float32)
    self.ref[:, :, 8:] = 0.8
    self.roi = np.ones(self.ref.shape[:-1], dtype=bool)
    self.geom = self.roi.astype(np.int32)
    self.geom[:, :, 8:] = 2

  def score(self):
    return evaluate_stage2_neural(self.ref.copy(), self.ref, self.ref * .5,
                                  self.roi, self.geom, 1, (2,))

  def test_valid(self):
    self.assertTrue(self.score()["passed"])

  def test_missing_edges(self):
    pred = self.ref.copy()
    pred[1] = .5
    self.assertGreater(edge_localization_error_px(pred, self.ref, self.roi), 1)
    self.roi[:] = False
    self.assertGreater(edge_localization_error_px(pred, self.ref, self.roi), 1)

  def test_missing_boundary(self):
    self.geom[:] = 1
    res = self.score()
    self.assertFalse(res["passed"])
    self.assertIsNone(res["roi_occ_mismatch"])

  def test_empty_frame(self):
    self.roi[0] = False
    self.assertFalse(self.score()["passed"])

  def test_nan(self):
    self.ref[0,0,0,0] = np.nan
    with self.assertRaises(ValueError):
      self.score()

  def test_scaled_normals(self):
    a = np.zeros_like(self.ref)
    a[..., 0] = 1
    b = a.copy()
    b[..., 1] = 1
    depth = np.ones_like(self.geom, dtype=float)
    res = evaluate_stage1("cartpole", depth, depth, a, b, self.geom, self.geom)
    self.assertAlmostEqual(res["normal_deg"], 45, places=4)
    self.assertFalse(res["passed"])
    with self.assertRaises(ValueError):
      evaluate_stage1("cartpole", depth, depth, a, b, self.geom, self.geom, self.ref)

  def test_foreground_depth(self):
    depth = np.ones_like(self.geom, dtype=float)
    depth[0,0,0] = np.nan
    with self.assertRaises(ValueError):
      evaluate_stage1("cartpole", depth, depth, self.ref, self.ref, self.geom, self.geom)

  def test_odd_resolution(self):
    from gate import compute_msssim_batch
    x = np.ones((1, 33, 37, 3), dtype=np.float32) * .6
    self.assertAlmostEqual(compute_msssim_batch(x,x), 1, places=5)

  def test_empty_foreground_in_one_view(self):
    self.geom[1] = -1
    depth = np.ones_like(self.geom, dtype=float)
    with self.assertRaisesRegex(ValueError, "foreground"):
      evaluate_stage1("cartpole", depth, depth, self.ref, self.ref, self.geom, self.geom)

  def test_full_submission(self):
    from gate import check_heldout_frames
    frames = np.arange(64 * 12, dtype=np.float32).reshape(64, 2, 2, 3) / 768
    check_heldout_frames(frames)
    with self.assertRaises(ValueError):
      check_heldout_frames(frames[:-1])
    frames[-1] = frames[0]
    with self.assertRaisesRegex(ValueError, "Identical"):
      check_heldout_frames(frames)
