# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Sync source headers with the single year in LICENSE.txt."""

import re
import sys
import tokenize
from codecs import BOM_UTF8
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

NOTICE = re.compile(
    rb"Copyright \(c\) (\d{4}(?: *- *\d{4})?) the gower-metric developers",
)
MARKER = re.compile(
    r"Copyright\b|COPYRIGHT\b|(?i:©|\(c\)\s*\d{4}|SPDX-|licen[cs]e\s*:|"
    r"licensed under\b|MIT License\b|copyright\s*(?:\d|\(c\)|by\b))",
)
CPP = re.compile(
    rb"\s+|//[^\r\n]*|/\*.*?(?:\*/|\Z)|"
    rb"#[ \t]*(?:pragma[ \t]+once\b|define[ \t]+\w+|if(?:n?def)?\b[^\r\n]*)",
    re.DOTALL,
)


def comments(body: bytes, *, python: bool) -> Iterator[tuple[int, str]]:
    """Read the preamble only, without interpreting strings in code as headers."""
    if python:
        whitespace = (tokenize.ENCODING, tokenize.NL, tokenize.NEWLINE)
        for token in tokenize.tokenize(BytesIO(body).readline):
            if token.type == tokenize.COMMENT:
                yield token.start[0] - 1, token.string
            elif token.type == tokenize.STRING:
                # Check docstrings for notices, not skip directives.
                if claim := MARKER.search(token.string):
                    yield token.start[0] - 1, claim[0]
            elif token.type not in whitespace and token.string not in ("(", ")"):
                break
        return

    end = 0
    while part := CPP.match(body, end):
        end = part.end()
    try:
        header = body[:end].decode()
    except UnicodeDecodeError:
        header = body[:end].decode("latin-1")
    yield from enumerate(header.splitlines())


def update(path: Path, notice: bytes) -> bool:
    """Insert a missing header or update our existing MIT notice."""
    source = path.read_bytes()
    body = source.removeprefix(BOM_UTF8)
    python = path.name.endswith(".py")
    prefix = b"# " if python else b"// "
    spdx = prefix + b"SPDX-License-Identifier: MIT"
    start = 0
    markers = []
    for i, text in comments(body, python=python):
        if "SKIP LICENSE INSERTION" in text:
            return False
        if MARKER.search(text) or "copyright" in text.lower():
            markers.append(i)
        if python and i in (0, 1) and re.match(r"#(?:!|.*?coding[:=])", text):
            start = i + 1

    lines = body.splitlines(keepends=True)
    if markers:
        i = markers[0]
        old = lines[i].rstrip()
        if (
            markers != [i, i + 1]
            or not old.startswith(prefix)
            or not NOTICE.fullmatch(old[len(prefix) :])
            or lines[i + 1].rstrip() != spdx
        ):
            msg = f"{path}: check the existing license header"
            raise SystemExit(msg)
        if old == prefix + notice:
            return False
        lines[i] = lines[i].replace(old, prefix + notice, 1)
    else:
        eol = b"\r\n" if b"\r\n" in body else b"\n"
        if start and not lines[start - 1].endswith(b"\n"):
            lines[start - 1] += eol
        lines.insert(start, prefix + notice + eol + spdx + eol + eol)

    bom = BOM_UTF8 if source.startswith(BOM_UTF8) else b""
    path.write_bytes(bom + b"".join(lines))
    return True


if __name__ == "__main__":
    header = Path("LICENSE.txt").read_bytes().splitlines()[:3]
    notice = NOTICE.fullmatch(header[-1]) if header else None
    if header[:2] != [b"MIT License", b""] or not notice or not notice[1].isdigit():
        msg = "Expected an MIT notice with a single copyright year in LICENSE.txt"
        raise SystemExit(msg)

    changed = False
    for name in sys.argv[1:]:
        changed |= update(Path(name), notice[0])
    sys.exit(changed)
