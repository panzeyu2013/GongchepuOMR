"""Bind the current scan and the 54 regular cells to one synchronous prediction."""

from contextlib import contextmanager
from contextvars import ContextVar

from .wide.pages import page_arrays

_current = ContextVar("gongchepu_page")


@contextmanager
def on_page(number, image):
    token = _current.set((number, image, page_arrays(number, image)))
    try:
        yield
    finally:
        _current.reset(token)


def _data(number):
    data = _current.get()
    if data[0] != number:
        raise ValueError("页码与当前图像不一致")
    return data


def scan(number):
    return _data(number)[1]


def page(number):
    return _data(number)[2]


def key(row):
    return int(row["page"]), int(row["col"]), int(row["row"])
