# Gongchepu OMR · 工尺谱识别

从三栏竖排印刷谱的 PDF、PNG 或 JPEG 中离线识别唱词、谱字、板眼、气口和腔法，输出 **KunquWiki v0.4 工尺谱 JSON**。

适合每栏约 18 格、宽高比接近 1664 × 2440 的完整单页。请先校正方向，将双页扫描拆成单页。手抄谱和其他版式的识别效果尚未验证。

[快速开始](#快速开始) · [命令行与唱词表](docs/usage.md) · [校对指南](docs/workflow.md) · [识别原理与评测](docs/model.md)

## 快速开始

### 安装

使用 Python 3.10 至 3.12，建议在独立虚拟环境中安装。已在 Linux x86-64、Python 3.10、CPU 环境下测试。

在源码目录运行以下命令。若已下载 [Release](https://github.com/panzeyu2013/GongchepuOMR/releases) 中的 wheel，可将第一条命令替换为 `python -m pip install ./gongchepu_omr-0.2.1-py3-none-any.whl`。

```bash
python -m pip install .
gongchepu-omr --version
```

### 准备唱词

安装包已包含谱字识别模型。唱词可以自动识别，也可以直接提供逐格文字。

- **自动识字**　单独下载 [PP-OCRv6_medium_rec](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec/tree/main) 的 `inference.json`、`inference.pdiparams` 和 `inference.yml`，放在同一目录。程序默认读取 `~/.paddlex/official_models/PP-OCRv6_medium_rec/`。如使用其他目录，设置下方环境变量。程序不会自动下载模型。
- **已有唱词**　按[唱词表格式](docs/usage.md#可选的人工唱词表)准备 UTF-8 CSV，识别时加上 `--ocr words.csv` 即可跳过 OCR 模型加载。

```bash
export GONGCHEPU_OCR_MODEL_DIR="$HOME/models/PP-OCRv6_medium_rec"
```

### 识别一份谱

以下命令分别读取整份 PDF、合订本第 2 至 4 页和一张原页码为 2 的扫描图。PDF 页码从 1 开始，范围包含首尾。

```bash
gongchepu-omr input.pdf -o omr.json
gongchepu-omr input.pdf --range 2 4 -o part.json
gongchepu-omr page.png --page 2 -o page.json
```

省略 `-o` 时输出到标准输出。以下示例展示正文结构。

```json
{
  "schemaVersion": "0.4",
  "gongche": ["【試唱】", "甲{上1尺/}乙[3]"]
}
```

`甲{上1尺/}` 表示唱字与旁谱组，`乙[3]` 表示独立字旁记号。详见[谱文规则](docs/usage.md#读懂-v04-正文)。

## Python 接口

```python
from gongchepu_omr import Recognizer

reader = Recognizer()
doc = reader.pages("input.pdf")
print(doc["gongche"][0])
```

用 `reader.read("input.pdf", page=2)` 读取单页，或用 `reader.pages("input.pdf", range(2, 5))` 读取连续页。

## 校对与交付

程序生成工尺谱机器稿。建议保留 `omr.json`，对照原页校读后另存 `verified.json`。优先检查漏栏、长腔截断、独立板眼、气口归属和唱白分段。

| 任务 | 指南 |
|---|---|
| 选择主校本、组织校读、验收归档 | [从底本到定稿](docs/workflow.md) |
| 组织 AI 独立读图、处理分歧 | [AI 校读与主审裁决](docs/review.md) |
| 校对已有简谱、核对工尺转谱 | [简谱逐音校对](docs/jianpu.md) |
| 向 KunquWiki 送审并核实公开结果 | [可选的站点发布流程](docs/publishing.md) |

AI 校读、原生简谱识别和站点操作需要另行安排。命令行不会推算时值或调高，也不会上传文件。

[更新记录](CHANGELOG.md) · [构建与分发检查](docs/release.md)
