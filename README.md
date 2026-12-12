# babycry · 宝宝哭声识别

独立的小应用：录一段 3–10 秒的声音，告诉你**宝宝是不是在哭**，以及**可能的原因**（饿了 / 胀气需要拍嗝 /
肚子不舒服 / 不舒服需要安抚 / 困了 / 需要换尿布）和照护建议。它可以单独使用，也可以作为 BabyLens 的组件安装。

> ⚠️ 先说结论（详见 [reports/validation_report.md](reports/validation_report.md)）：
> - **"是不是在哭"已经通过公开数据验证**（ESC-50 留出测试 AUC 0.98，召回约 92%，误报约 8%）。
> - **"为什么哭"仅凭声音无法通过验证**：在公开的 Donate-a-Cry 数据上按宝宝分组测试，平衡准确率约 0.25，
>   随机猜测为 0.20，置换检验 p≈0.17，差异不显著。所以原因判断**主要依靠照护记录**（距上次喂奶、清醒时长、
>   换尿布时间），声学模型只作为实验性参考，结果里会标明 `meaning_model_validated: false`。

## 上手

```bash
pip install .                       # 只依赖 numpy、scipy
babycry analyze 录音.wav
babycry analyze 录音.wav --feed-min 170 --age-weeks 8     # 带上照护记录，结果更有用
babycry analyze 录音.wav --json                            # 机器可读
babycry serve --port 8765                                  # HTTP 服务
```

```
检测到宝宝哭声（概率 97%）
可能原因（置信度：中）：
  1. 饿了  41%
     · 检查距上次喂奶的时间
     · 观察是否有觅食反射（转头、张嘴）
     · 尝试喂奶
  2. ...
  依据：距上次喂奶已 170 分钟，饿的可能性较大
```

Python 中：

```python
from babycry import analyze
r = analyze("录音.wav", context={"minutes_since_feed": 170, "minutes_awake": 40, "age_weeks": 8})
r["is_crying"], r["predictions"][0]["title"], r["confidence"]
```

支持的上下文字段：`minutes_since_feed`、`minutes_awake`、`minutes_since_diaper`、`age_weeks`，都可选。

## 作为 BabyLens 组件

- 包内的 [`babycry/babylens-plugin.json`](babycry/babylens-plugin.json) 是组件清单：声明能力
  （`audio.cry.detect`、`audio.cry.meaning`）、输入格式和三种入口（Python 函数、CLI、HTTP）。
- [`integrations/babylens/plugin_host.py`](integrations/babylens/plugin_host.py) 是给 BabyLens 用的
  单文件组件宿主（仅标准库）：`install()` 用 pip 装到隔离目录 → 校验清单 → `analyze_audio()` 以子进程调用。
  BabyLens 不需要 import babycry 的任何代码。
- 非 Python 的 BabyLens（App / Web）：调用 `POST /v1/analyze`，请求体为 WAV，上下文放在查询参数里。

## HTTP API

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/v1/analyze?minutes_since_feed=120&age_weeks=8` | 请求体为 WAV，返回 JSON |
| GET | `/v1/health` | 健康检查 |
| GET | `/v1/manifest` | 组件清单 |

返回示例（节选）：

```json
{"schema_version": "1.0", "status": "ok", "is_crying": true, "cry_probability": 0.97,
 "confidence": "medium", "meaning_model_validated": false,
 "meaning_sources": ["acoustic(experimental)", "care_context"],
 "predictions": [{"label": "hungry", "title": "饿了", "probability": 0.41, "advice": ["..."]}],
 "context_reasons": ["距上次喂奶已 170 分钟，饿的可能性较大"], "disclaimer": "..."}
```

`status` 取值：`ok` / `no_cry_detected` / `too_short` / `error`。

## 测试与验证

```bash
pip install -e .[dev]
pytest                                  # 单元测试（合成信号、契约、宿主安装），无需下载数据
bash scripts/download_data.sh           # 下载公开数据（约 230 MB）
pytest                                  # 额外运行 13 项公开数据验证
python scripts/train_and_validate.py    # 重新训练随包模型并生成验证报告
```

公开数据验证（`tests/test_public_datasets.py`）检查：
- 哭声检测在未见过的录音和未见过的宝宝上的 AUC、召回、误报，以及没有某类环境声被系统性误判；
- 随机划分会因同一宝宝的录音泄漏而虚高结果（这正是网上部分高准确率宣称的来源）；
- 随包含义模型的"已验证"标记必须与分组交叉验证 + 置换检验的结果一致，防止对外夸大。

## 数据与许可

- [Donate-a-Cry corpus](https://github.com/gveres/donateacry-corpus)：ODbL 1.0 / DbCL 1.0，标签由家长自行标注。
- [ESC-50](https://github.com/karolpiczak/ESC-50)：CC BY-NC 3.0（非商业）。随包检测模型用到了它，
  **商用前需替换为可商用的负样本数据重新训练**。
