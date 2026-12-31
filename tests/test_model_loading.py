"""模型加载测试：四站均可加载，网格 4096 点，速度模型存在。"""
import unittest
from surrogate.model_registry import load_region


class TestLoading(unittest.TestCase):
    """四站模型资产加载测试。"""
    def test_all(self):
        """逐地区 load_region：grid_data 长度 4096 且 velocity_model 非 None。"""
        for r in ("ONE", "DF", "FS", "JH"):
            m = load_region(r)
            self.assertEqual(len(m.grid_data), 4096)
            self.assertIsNotNone(m.velocity_model)
