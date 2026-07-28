#!/usr/bin/env python3
"""Validate a release directory."""

from __future__ import annotations

from atomnet_release.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["validate", *__import__("sys").argv[1:]]))
