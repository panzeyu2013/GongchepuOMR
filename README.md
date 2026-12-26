# 工尺谱识别 · Gongchepu OMR

从竖排扫描 PDF、PNG 或 JPEG 识别唱词与旁谱，直接生成一份 **KunquWiki v0.4 工尺正文 JSON**。安装包包含自训谱字模型。自动识字需要另行准备本地 OCR 模型，也可直接提供唱词表。

[输入与谱文规则](docs/usage.md) · [方案 A 与 AI 审稿](docs/review.md) · [模型与评测范围](docs/model.md) · [构建与检查](docs/release.md)

## 安装

建议使用 Python 3.10 至 3.12 的独立环境。已在 Linux x86-64、Python 3.10、CPU 上测试。在源码目录运行 `python -m pip install .`，或安装本地 wheel。

```bash
python -m pip install ./gongchepu_omr-0.2.0-py3-none-any.whl
gongchepu-omr --version
```

## 准备唱词

自动识字使用 [PP-OCRv6_medium_rec](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec/tree/main)。程序只读取本地文件，不会自动下载。已有 PaddleX 缓存时，默认从 `~/.paddlex/official_models/PP-OCRv6_medium_rec/` 加载。

手动安装时，将 `inference.json`、`inference.pdiparams`、`inference.yml` 放在仓库外的同一目录，再设置环境变量。

```bash
export GONGCHEPU_OCR_MODEL_DIR="$HOME/models/PP-OCRv6_medium_rec"
```

已有[唱词表](docs/usage.md)时可跳过模型准备，运行 `gongchepu-omr input.pdf --ocr words.csv -o notation.json`。

## 从 PDF 识别

每次处理一份底本。整折已单独存成 PDF 时可直接运行第一条命令。若输入是合订本，按 PDF 实际页码选择范围，起止页都包含在内。

```bash
gongchepu-omr input.pdf -o notation.json
gongchepu-omr input.pdf --range 2 4 -o part.json
gongchepu-omr page.png --page 2 -o page.json
```

省略 `-o` 时输出到标准输出。示意如下。

```json
{
  "schemaVersion": "0.4",
  "gongche": ["【試唱】", "甲{上1尺/}乙[3]"]
}
```

## 从机器稿到校读稿

将首次输出保留为 `omr.json`。按[AI 审稿流程与任务指令](docs/review.md)从原页独立清点，组织两名读者盲读，最后由主审回图裁决。校读通过后另存 `verified.json`，审稿证据单独留档。命令行工具只生成机器稿。

## Python

```python
from gongchepu_omr import Recognizer

reader = Recognizer()
doc = reader.pages("input.pdf")
print(doc["gongche"][0])
```

`reader.read("input.pdf", page=2)` 读取一页。`reader.pages("input.pdf", range(2, 5))` 读取连续页。已有逐格唱词时，可用 `--ocr words.csv` 或 Python 的 `lyrics` 参数替代自动识字。

## 适用范围

模型适用于三栏竖排印刷版面，每栏通常 18 格。请提供方向正确的完整单页，宽高比接近 1664 × 2440。手稿、双页合照和其他版式尚未验证。

请对照原图复核繁简异体、念白分段、曲牌和角色，以及同音记号次序、气口、小谱字与栏尾。程序不推算时值、调高或简谱校订。仓库不含曲谱或训练材料。
