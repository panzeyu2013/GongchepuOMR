"""Decode user-selected pages. Keep all geometry in the trained scan coordinates."""

from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 1664, 2440


def check_ratio(w, h):
    if w <= 0 or h <= 0 or abs(w * HEIGHT / (h * WIDTH) - 1) > 0.05:
        raise ValueError("请提供完整竖页，宽高比应接近 1664:2440")


def normalize(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim not in (2, 3):
        raise ValueError("请使用 uint8 灰度图或 BGR 彩图")
    h, w = image.shape[:2]
    check_ratio(w, h)
    if image.ndim == 3:
        if image.shape[2] != 3:
            raise ValueError("彩色图像请使用三通道 BGR")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if (w, h) != (WIDTH, HEIGHT):
        method = cv2.INTER_AREA if w > WIDTH else cv2.INTER_LINEAR
        image = cv2.resize(image, (WIDTH, HEIGHT), interpolation=method)
    return image


def decode(data):
    if not data:
        raise ValueError("图像文件为空")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("无法解码图像，请使用 PNG 或 JPEG")
    return image


def pdf_image(document, number):
    import pymupdf

    page = document[number - 1]
    items = page.get_images()
    # Decode the embedded scan without rendering the PDF text layer or resampling it.
    if len(items) == 1 and not page.rotation and items[0][2:4] == (WIDTH, HEIGHT):
        return decode(document.extract_image(items[0][0])["image"])
    w, h = page.rect.width, page.rect.height
    check_ratio(w, h)
    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(WIDTH / w, HEIGHT / h),
        colorspace=pymupdf.csGRAY,
        alpha=False,
        annots=False,
    )
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)


def images(path: Path, numbers=None):
    if isinstance(numbers, range):
        if numbers.step <= 0 or numbers.start < 1 or numbers.start >= numbers.stop:
            raise ValueError("请输入有效的起止页码")
    elif numbers is not None:
        numbers = list(numbers)
        if not numbers or any(not isinstance(n, int) or n < 1 for n in numbers):
            raise ValueError("页码应为从 1 开始的整数")
    if not path.is_file():
        raise ValueError(f"找不到输入文件 {path}")
    if path.suffix.lower() != ".pdf":
        if numbers is None:
            numbers = [1]
        if len(numbers) != 1:
            raise ValueError("单张图片只能指定一个原页码")
        yield numbers[0], decode(path.read_bytes())
        return

    import pymupdf

    try:
        document = pymupdf.open(path)
    except (pymupdf.FileDataError, pymupdf.EmptyFileError) as err:
        raise ValueError("PDF 为空或无法读取") from err
    with document:
        if document.needs_pass:
            raise ValueError("请先提供已解锁的 PDF")
        if numbers is None:
            numbers = range(1, len(document) + 1)
        last = numbers[-1] if isinstance(numbers, range) else max(numbers)
        if last > len(document):
            raise ValueError(f"指定页码超出范围，文件共有 {len(document)} 页")
        for number in numbers:
            yield number, pdf_image(document, number)
