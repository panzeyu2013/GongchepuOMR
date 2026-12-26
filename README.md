# 工尺谱识别 · Gongchepu OMR

Gongchepu OMR 按字位读取竖排工尺旁谱，将谱字、板眼、气口和腔法与外部唱词对齐。命令行和 Python 接口均输出一份 **KunquWiki v0.4 工尺正文**。

[输入与谱文规则](docs/usage.md) · [模型与评测范围](docs/model.md) · [构建与检查](docs/release.md)

## 安装

从 [Releases](https://github.com/panzeyu2013/GongchepuOMR/releases/latest) 下载含模型的 wheel。在 Python 3.10 至 3.12 的独立环境中安装。已在 Linux x86-64、Python 3.10、CPU 上测试。

```bash
python -m pip install ./gongchepu_omr-0.1.0-py3-none-any.whl
gongchepu-omr --version
```

从源码安装可在仓库根目录运行 `python -m pip install .`。安装依赖后可离线识别。

## 识别一个字位

准备扫描 PDF 和 UTF-8 唱词表 `words.csv`。例中选择第 2 页、右起第 1 栏、上起第 3 格，示例文字请替换成原字。

```csv
page,col,row,ocr
2,1,3,甲
```

```bash
gongchepu-omr input.pdf --cell 2 1 3 --ocr words.csv -o notation.json
```

输出示意

```json
{
  "schemaVersion": "0.4",
  "gongche": ["甲{上1尺/}"]
}
```

省略 `-o` 时，标准输出为完整 JSON。整页识别需为有谱或独立板眼的字位提供唱词。缺字会列出位置，便于回图补录。用 `segment` 标明分段，分页和分栏不自动断段。

## 识别多页

```bash
gongchepu-omr input.pdf --range 2 4 --ocr words.csv -o notation.json
gongchepu-omr page.png --page 2 --ocr words.csv -o page.json
```

```python
from pathlib import Path
from gongchepu_omr import Recognizer, read_lyrics

reader = Recognizer()
lyrics = read_lyrics(Path("words.csv"))
doc = reader.pages("input.pdf", range(2, 5), lyrics=lyrics)
print(doc["gongche"][0])
```

## 适用范围

使用方向正确的完整竖页，宽高比接近 1664 × 2440。模型适用于三栏印刷版面，每栏通常 18 格。手稿、双页合照及其他版式尚未验证。

唱词由使用者提供。自动转录须对照原图校读，尤其是同音记号先后、小谱字与跨字腔法。程序不推算时值、调高或简谱校订。分发包提供推理代码和权重，不含曲谱与训练材料。
