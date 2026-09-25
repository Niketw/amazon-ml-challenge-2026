#!/usr/bin/env python3
"""Persistent libpostal worker, run *inside* WSL (Linux) via wsl.exe.

Loads the libpostal parser/expander models once, then services requests
line-by-line over stdin/stdout as newline-delimited JSON so the Windows-side
pipeline (which cannot import `postal` natively) doesn't pay the multi-second
model load cost per batch.

Protocol (one JSON object per line, UTF-8):
  request:  {"i": <int>, "address": <str>, "country": <str-or-null>}
  response: {"i": <int>, "status": "ok", "components": [[value, label], ...],
             "expansions": [<str>, ...]}
          | {"i": <int>, "status": "error", "error": <str>}

Prints a single line "READY" to stdout once models are loaded, before
servicing any requests.
"""
import json
import sys


def main() -> None:
    from postal.expand import expand_address
    from postal.parser import parse_address

    sys.stdout.write("READY\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            sys.stdout.write(json.dumps({"status": "error", "error": f"bad_request: {exc}"}) + "\n")
            sys.stdout.flush()
            continue

        idx = req.get("i")
        address = req.get("address") or ""
        try:
            components = parse_address(address)
            expansions = expand_address(address)
            resp = {"i": idx, "status": "ok", "components": components, "expansions": expansions}
        except Exception as exc:  # never crash the worker on one bad row
            resp = {"i": idx, "status": "error", "error": str(exc)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
