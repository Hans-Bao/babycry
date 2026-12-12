# BabyLens 组件安装能力（参考实现）

`plugin_host.py` 是给 BabyLens 用的单文件组件宿主，只依赖 Python 标准库。复制到 BabyLens 后即可安装和调用 babycry 这类组件：

```python
from plugin_host import PluginHost

host = PluginHost("~/.babylens")
host.install("git+https://github.com/<你的账号>/babycry.git")   # 或本地路径、wheel、PyPI 包名
if host.find("audio.cry.meaning"):
    result = host.analyze_audio("babycry", "/path/to/cry.wav",
                                context={"minutes_since_feed": 150, "age_weeks": 8})
```

设计要点：
- **松耦合**：BabyLens 只认 `babylens-plugin.json` 清单和 JSON 输出，不 import 组件代码。
- **隔离**：每个组件用 `pip install --target` 装在 `~/.babylens/plugins/<id>/`，以子进程运行。
- **按能力发现**：`find("audio.cry.detect")`，BabyLens 可以在没装组件时隐藏相关入口。

如果 BabyLens 不是 Python（例如手机 App 或 Web），改用 HTTP 方式：在设备或服务器上运行
`babycry serve --port 8765`，然后 `POST /v1/analyze`（请求体为 WAV，上下文放在查询参数里）。
