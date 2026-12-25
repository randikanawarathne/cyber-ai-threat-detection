import tempfile
import unittest
from pathlib import Path

import detector


class DetectorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.model = detector.train(model_path=Path(cls.tmp.name) / "model.joblib")
        cls.df = detector.load_features(detector.DATA_PATH)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def write(self, df):
        path = Path(self.tmp.name) / "logs.csv"
        df.to_csv(path, index=False)
        return path

    def test_detection_finds_held_out_threats(self):
        _, X_test, _, y_test = detector.split(self.df)
        flagged = detector.detect(self.model, self.write(X_test[y_test == 1]))
        self.assertGreaterEqual(len(flagged) / y_test.sum(), 0.8)

    def test_column_order_does_not_change_the_result(self):
        normal = detector.detect(self.model, self.write(self.df))
        reordered = detector.detect(self.model, self.write(self.df[self.df.columns[::-1]]))
        self.assertEqual(list(normal["threat_probability"]), list(reordered["threat_probability"]))

    def test_missing_column_is_reported(self):
        with self.assertRaisesRegex(ValueError, "src_bytes"):
            detector.detect(self.model, self.write(self.df.drop(columns="src_bytes")))


if __name__ == "__main__":
    unittest.main()
