"""Generate and verify SHA256SUMS manifests inside runs/<run_id>/."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_checksums(run_dir: str | Path) -> Path:
    root = Path(run_dir).resolve()
    out_file = root / "SHA256SUMS"
    lines = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name == "SHA256SUMS":
            continue
        rel = p.relative_to(root).as_posix()
        lines.append(f"{file_sha256(p)}  {rel}")
    out_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_file


def verify_checksums(run_dir: str | Path) -> tuple[bool, list[str]]:
    root = Path(run_dir).resolve()
    sum_file = root / "SHA256SUMS"
    if not sum_file.exists():
        return False, [f"Missing checksum file: {sum_file}"]
    errors: list[str] = []
    entries = [line.strip() for line in sum_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not entries:
        return False, ["SHA256SUMS is empty"]
    for line in entries:
        parts = line.split("  ", maxsplit=1)
        if len(parts) != 2:
            errors.append(f"Malformed line in SHA256SUMS: {line!r}")
            continue
        expected_hash, rel_path = parts
        target = root / rel_path
        if not target.is_file():
            errors.append(f"MISSING: {rel_path}")
            continue
        got_hash = file_sha256(target)
        if got_hash != expected_hash:
            errors.append(f"CORRUPT: {rel_path} (expected {expected_hash}, got {got_hash})")
    return len(errors) == 0, errors


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Generate or verify SHA256SUMS for a run directory")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generate", action="store_true")
    mode.add_argument("--verify", action="store_true")
    p.add_argument("run_dir")
    args = p.parse_args(argv)

    if args.generate:
        out = generate_checksums(args.run_dir)
        print(f"Wrote checksums: {out}")
        return 0

    ok, errors = verify_checksums(args.run_dir)
    if ok:
        print(f"SHA256 VERIFY OK: {args.run_dir}")
        return 0
    for err in errors:
        print(f"ERROR: {err}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
