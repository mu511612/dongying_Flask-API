"""请求校验纯函数测试：validate_prediction_request(None) 应返回错误信息。"""
import unittest
from api.schemas import validate_prediction_request


class TestAPI(unittest.TestCase):
    """validate_prediction_request 非法输入校验测试。"""
    def test_invalid(self):
        """请求体不是 JSON 对象（None）时应返回错误（解析结果为空）。"""
        self.assertIsNotNone(validate_prediction_request(None)[1])
