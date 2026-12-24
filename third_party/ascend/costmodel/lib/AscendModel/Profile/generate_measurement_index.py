"""Index the packaged JSON text without embedding any measurement values."""
import hashlib
import json
from pathlib import Path
import sys


class Number(str):
    """Keep the original spelling for LLVM's JSON number parser."""


def generate(raw):
    profile = json.loads(raw, parse_float=Number, parse_int=Number)
    measurements = profile["measurements"]
    if type(profile["schema_version"]) is not Number or profile["schema_version"] != "1" or not measurements:
        raise ValueError("Unsupported measurement schema")

    def span(value, kind=str):
        if type(value) is not kind or not value:
            raise ValueError("Unexpected measurement field")
        # Equal strings can share a slice. Escaped strings with no literal
        # representation in the file require the standard JSON reader.
        data = value.encode()
        start = raw.index(data)
        return f"{{{start}, {len(data)}}}"

    rows = []
    for key, entry in measurements.items():
        ranges = [span(key), span(entry["value"], Number)]
        ranges.extend(
            span(entry[name]) for name in ("unit", "cycle_domain", "scope", "source_kind", "source", "confidence"))
        rows.append("    {" + ", ".join(ranges) + "},")
    return [
        f'constexpr char indexedDigest[] = "{hashlib.sha256(raw).hexdigest()}";',
        f'constexpr Slice indexedVersion = {span(profile["profile_version"])};',
        f'constexpr Slice indexedTarget = {span(profile["target"])};',
        "constexpr IndexedMeasurement indexedMeasurements[] = {",
        *rows,
        "};",
    ]


if __name__ == "__main__":
    try:
        lines = generate(Path(sys.argv[1]).read_bytes())
    except (KeyError, TypeError, ValueError, AttributeError):
        # A different layout must still build and use the regular validator.
        lines = [
            'constexpr char indexedDigest[] = "";', "constexpr Slice indexedVersion{}, indexedTarget{};",
            "constexpr IndexedMeasurement indexedMeasurements[1]{};"
        ]
    Path(sys.argv[2]).write_text("\n".join(lines) + "\n", encoding="utf-8")
