"""Keep frozen source IDs valid across the package move."""

import json
from functools import cache
from hashlib import file_digest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent


@cache
def _relocated_digests():
    return json.loads((PACKAGE / "relocated_source_sha256.json").read_text())


def source_digest(filename):
    relocated = _relocated_digests().get(filename)
    if relocated is None:
        (path,) = PACKAGE.rglob(filename)
    else:
        relative, before, after = relocated
        path = PACKAGE / relative
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    # A frozen ID applies only to the exact source bytes from the package move.
    if relocated is not None and actual == after:
        return before
    return actual
