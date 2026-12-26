"""Audit both archives against the local package and write a release checksum file."""

import hashlib
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

try:
    import tomllib
except ImportError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
PACKAGE = "gongchepu_omr"


def require(ok, details):
    if not ok:
        raise SystemExit(f"检查失败 {details}")


def expected():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assets = config["tool"]["setuptools"]["package-data"]
    package = {
        path.relative_to(ROOT / "src").as_posix(): path
        for path in (ROOT / "src" / PACKAGE).rglob("*.py")
    }
    items = [
        f"{module.replace('.', '/')}/{name}" for module, names in assets.items() for name in names
    ]
    require(sum(p.endswith(".npz") for p in items) == 17, "模型权重文件数量")
    require(sum(p.endswith(".json") for p in items) == 6, "参数文件数量")
    for name in items:
        path = PurePosixPath(name)
        require(
            "ocr_model" not in path.parts
            and path.suffix in {".npz", ".json"}
            and path.name != "inference.json",
            f"不能分发外部模型文件 {name}",
        )
    package.update({p: ROOT / "src" / p for p in items})
    for path in package.values():
        require(path.is_file() and not path.is_symlink(), path)
    return package


def wheel_files(path, package):
    meta = {"METADATA", "WHEEL", "RECORD", "entry_points.txt", "top_level.txt"}
    with zipfile.ZipFile(path) as z:
        found = set()
        for name in z.namelist():
            parts = PurePosixPath(name).parts
            if len(parts) == 2 and parts[0].endswith(".dist-info") and parts[1] in meta:
                continue
            require(name in package and name not in found, name)
            require(z.read(name) == package[name].read_bytes(), name)
            found.add(name)
        require(set(package) == found, set(package) - found)


def source_files(path, package):
    contents = {"src/" + k: v for k, v in package.items()}
    for pattern in (
        "README.md",
        "CHANGELOG.md",
        "MANIFEST.in",
        "pyproject.toml",
        "docs/*.md",
        "scripts/check_dist.py",
        "tests/test_*.py",
    ):
        for file in ROOT.glob(pattern):
            contents[file.relative_to(ROOT).as_posix()] = file
    generated = {"PKG-INFO", "setup.cfg"} | {
        "src/gongchepu_omr.egg-info/" + n
        for n in (
            "PKG-INFO",
            "SOURCES.txt",
            "dependency_links.txt",
            "entry_points.txt",
            "requires.txt",
            "top_level.txt",
        )
    }
    with tarfile.open(path, mode="r:gz") as tar:
        found = set()
        for entry in tar:
            item = PurePosixPath(entry.name)
            require(
                item.parts[0] == path.name.removesuffix(".tar.gz") and ".." not in item.parts,
                entry.name,
            )
            if entry.isdir():
                continue
            require(entry.isfile(), entry.name)
            name = "/".join(item.parts[1:])
            if name in generated:
                continue
            require(name in contents and name not in found, name)
            require(tar.extractfile(entry).read() == contents[name].read_bytes(), name)
            found.add(name)
        require(set(contents) == found, set(contents) - found)


def main():
    wheels = list(DIST.glob("*.whl"))
    sources = list(DIST.glob("*.tar.gz"))
    require(len(wheels) == len(sources) == 1, "dist 下应各有一份 wheel 和源码包")
    wheel, source = wheels[0], sources[0]
    require(
        wheel.name.removesuffix("-py3-none-any.whl") == source.name.removesuffix(".tar.gz"),
        "版本不同",
    )
    package = expected()
    wheel_files(wheel, package)
    source_files(source, package)
    sums = "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in (wheel, source)
    )
    (DIST / "SHA256SUMS").write_text(sums, encoding="ascii")
    print(f"已核对 {len(package)} 个包文件及源码包附带文档和测试")
    print(sums, end="")


if __name__ == "__main__":
    main()
