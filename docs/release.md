# 构建与检查

[返回首页](../README.md) · [模型说明](model.md)

从干净的 Git 副本运行。仓库只分发识别程序、模型参数、说明与合成测试。原始扫描、谱文、OCR 表、训练材料、识别结果和校读网页留在仓库之外。测试会在临时目录生成空白图、几何图形和临时 PDF。

## 验证源码

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m gongchepu_omr --help
```

## 构建分发文件

```bash
python -m pip install build
python -m build
python scripts/check_dist.py
(cd dist && sha256sum --check SHA256SUMS)
```

检查脚本要求 `dist/` 中只有一个版本的 wheel 和源码包。脚本逐一对比程序、模型、配置、测试与文档，遇到包内多余文件或缺少文件会报错。Python 3.10 使用 `tomli` 读取打包配置，安装 `build` 时会一并安装。更换模型时同步核对 `pyproject.toml` 中的资源清单。

## 验证安装包

在另一个干净的 Python 环境中安装生成的 wheel，然后在仓库以外运行以下命令。将路径变量设为本地副本的实际路径。

```bash
REPO="$HOME/projects/gongchepu-omr"
python -m pip install "$REPO"/dist/*.whl
python -m pip check
gongchepu-omr --version
python -m unittest discover -s "$REPO/tests" -v
```

wheel 适合直接安装，源码包包含测试和说明。两者均需另行安装第三方 Python 依赖。版本号维护在 `src/gongchepu_omr/__init__.py`，发布时同步更新 README 中的安装示例和更新记录。

项目代码和自训权重尚未指定公开授权条款。外部 OCR 模型由使用者单独安装，仓库和两个发行包均排除其权重、推理图和字表。未在此项目中为原始训练材料或第三方依赖授予额外许可。对外开放下载前，维护者需确认分发范围和授权。
