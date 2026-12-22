"""Write tolproj's configuration for this location.

Usage: ``python tolproj_config.py <config.d>``

The YAML files of ``<config.d>`` merge in lexical order: mappings merge, and
other values from a later file replace earlier ones. Environment variables in
string values are expanded; an unset variable is an error, because tolproj
runs its ``binaries`` without expanding them. The result is written to
``$TOLPROJ_CONFIG`` unless that file already holds it, so a user who cannot
write the file can still activate the location.
"""

import os
import re
import sys
from pathlib import Path

import yaml

_VARIABLE = re.compile(r"\$(\w+|\{[^}]*\})")


def merge(base, layer):
    """Merge mapping *layer* into *base*; later values win."""
    for key, value in layer.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = value
    return base


def expand(value, key=""):
    """Expand environment variables in the string values of *value*."""
    if isinstance(value, dict):
        return {k: expand(v, f"{key}.{k}" if key else k) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(item, key) for item in value]
    if isinstance(value, str):
        expanded = os.path.expandvars(value)
        if _VARIABLE.search(expanded):
            sys.exit(f"{key}: unset environment variable in {value!r}")
        return expanded
    return value


def main(config_dir):
    """Write the merged and expanded configuration to ``$TOLPROJ_CONFIG``."""
    merged = {}
    for path in sorted(Path(config_dir).glob("*.yaml")):
        merge(merged, yaml.safe_load(path.read_text()) or {})
    output = Path(os.environ["TOLPROJ_CONFIG"])
    text = yaml.safe_dump(expand(merged), sort_keys=False)
    if not output.is_file() or output.read_text() != text:
        output.write_text(text)


if __name__ == "__main__":
    main(sys.argv[1])
