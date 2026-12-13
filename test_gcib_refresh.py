"""Regression checks for the rolling predictor and its recorded comparisons."""
import copy
import json
from pathlib import Path
import unittest

from check_gcib_refresh import check


class RefreshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((Path(__file__).parent/'docs/GCIBM_REFRESH.json').read_text())

    def test_induced_signal(self):
        induced = check(self.data)
        self.assertEqual(len(induced), 30)
        self.assertEqual(induced,self.data['induced'])

    def test_detect_stage_mismatch(self):
        bad = copy.deepcopy(self.data)
        bad['positive'][0]['16'][4]['stage_gap'] = .01
        with self.assertRaisesRegex(ValueError,'replay'):
            check(bad)

    def test_detect_reference_dependency(self):
        bad = copy.deepcopy(self.data)
        bad['standalone']['0'] = bad['positive'][0]['0']
        with self.assertRaisesRegex(ValueError,'scoring'):
            check(bad)

    def test_detect_wrong_angular_response(self):
        bad = copy.deepcopy(self.data)
        bad['negative']['16'][6]['modes'][2] *= -1
        with self.assertRaisesRegex(ValueError,'P2'):
            check(bad)


if __name__ == '__main__':
    unittest.main()
