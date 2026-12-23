import unittest

import numpy as np

from src.detection.video_processor import (
    build_feature_vector,
    calculate_joint_angle,
    compute_live_spatial_features,
)


class VideoProcessorTests(unittest.TestCase):
    def test_joint_angle_handles_right_angle(self) -> None:
        angle = calculate_joint_angle(
            np.array([1.0, 0.0]),
            np.array([0.0, 0.0]),
            np.array([0.0, 1.0]),
        )
        self.assertAlmostEqual(angle, 90.0)

    def test_stationary_history_has_zero_distance_and_full_stationary_ratio(self) -> None:
        history = [[20.0, 30.0, 10.0, 100.0] for _ in range(5)]
        distance, stationary_ratio = compute_live_spatial_features(history)
        self.assertEqual(distance, 0.0)
        self.assertEqual(stationary_ratio, 1.0)

    def test_feature_vector_uses_the_model_feature_order(self) -> None:
        values = {
            "normalized_distance": 0.4,
            "stationary_ratio": 0.7,
            "left_elbow_angle": 90.0,
            "right_elbow_angle": 80.0,
            "pose_confidence": 0.9,
        }
        vector = build_feature_vector(
            values,
            ["right_elbow_angle", "normalized_distance"],
        )
        self.assertEqual(
            list(vector.columns),
            ["right_elbow_angle", "normalized_distance"],
        )
        self.assertEqual(vector.iloc[0].tolist(), [80.0, 0.4])

    def test_feature_vector_rejects_unknown_model_features(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported features"):
            build_feature_vector({"normalized_distance": 0.2}, ["unknown_feature"])


if __name__ == "__main__":
    unittest.main()
