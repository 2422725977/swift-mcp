#!/usr/bin/env python3
"""Modal CLI wrapper injecting SSL_CERT_FILE into certifi and defaulting to profile 'nnmyhxw'."""

from __future__ import annotations

import os
import sys


def main() -> None:
    os.environ.setdefault("MODAL_PROFILE", "nnmyhxw")
    ca_file = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    if ca_file and os.path.exists(ca_file):
        import certifi

        certifi.where = lambda: ca_file  # type: ignore[assignment]

    from modal.__main__ import main as modal_main

    sys.argv = ["modal", *sys.argv[1:]]
    modal_main()


if __name__ == "__main__":
    main()
