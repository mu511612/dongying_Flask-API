"""四站配置一致性测试：n_static == 1 + 井数，且每口井都能映射到生产/注入类型。"""
import unittest
from config.regions import REGION_CFG, REGIONS_CONFIG, well_type


class TestData(unittest.TestCase):
    """四站配置一致性测试（n_static 与井位/井型映射）。"""
    def test_mapping(self):
        """对 ONE/DF/FS/JH：n_static = 1(T_inj) + 井数；所有井 well_type 非 None。"""
        for r, c in REGION_CFG.items():
            self.assertEqual(c["n_static"], 1 + len(REGIONS_CONFIG[r]["wells"]))
            self.assertTrue(all(well_type(r, w) for w in REGIONS_CONFIG[r]["wells"]))
