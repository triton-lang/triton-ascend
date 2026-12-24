"""Index byte ranges only. The runtime JSON remains the source of all coefficients."""
import hashlib
import json
from pathlib import Path
import re
import sys


def generate(source, output):
    raw = source.read_bytes()
    text = raw.decode("utf-8")
    root = json.loads(text)
    decoder = json.JSONDecoder()

    def span(key, expected):
        matches = list(re.finditer(r'"' + key + r'"\s*:\s*', text))
        if len(matches) != 1:
            raise ValueError(f"Expected one {key} in {source}")
        start = matches[0].end()
        value, end = decoder.raw_decode(text, start)
        if value != expected:
            raise ValueError(f"Invalid range for {key}")
        return len(text[:start].encode()), len(text[:end].encode())

    families = root["families"]
    begin, end = span("families", families)
    lines = [
        "// Generated from the packaged reduction JSON. Byte ranges are half-open.",
        f'constexpr char profileDigest[] = "{hashlib.sha256(raw).hexdigest()}";',
        f'constexpr size_t familiesBegin = {begin}, familiesEnd = {end};',
        'constexpr AxisRange axisRanges[] = {',
    ]
    for name in ("tail", "first", "middle"):
        key = name + "_axis"
        start, stop = span(key, families[key])
        lines.append(f'    {{ReductionProfile::{name.title()}, "{key}", {start}, {stop}}},')
    output.write_text("\n".join(lines) + "\n};\n", encoding="utf-8")


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
