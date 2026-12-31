"""模型权重加载辅助。"""
import torch


def load_weights(model, path):
    """strict 加载纯 state_dict（CPU, weights_only=True）并把模型切到 eval 模式。"""
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    return model
