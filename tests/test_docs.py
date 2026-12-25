"""The Python examples of the guides must run."""

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).parent.parent / "docs" / "descriptions"


def python_blocks(page, section=None):
    text = (DOCS / page).read_text(encoding="utf-8")
    if section:
        text = text.split(section)[1]
    for block in re.findall(r"\.\. code:: python\n\n((?:    .*\n|\n)+)", text):
        yield re.sub(r"^    ", "", block, flags=re.MULTILINE)


@pytest.mark.parametrize(
    "page, section",
    [
        ("get_started.rst", "Use TSFEL in a scikit-learn pipeline\n"),
        ("from_tsfresh.rst", None),
        ("feature_catalog.rst", None),
        ("direction_free.rst", None),
        ("personal.rst", None),
    ],
)
def test_examples(page, section):
    namespace = {}
    blocks = [block for block in python_blocks(page, section) if "from tsfresh import" not in block]
    if page == "get_started.rst":
        blocks = blocks[:4]  # the other sections need downloads and folders
    assert blocks
    for block in blocks:
        exec(block, namespace)
