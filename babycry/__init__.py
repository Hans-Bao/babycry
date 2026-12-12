"""babycry - 宝宝哭声/叫声含义识别（独立应用，可作为 BabyLens 组件安装）。"""
from .analyzer import analyze, analyze_file, Analyzer

__version__ = "0.1.0"
__all__ = ["analyze", "analyze_file", "Analyzer", "__version__"]
