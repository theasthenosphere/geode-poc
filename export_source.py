"""Build a local source archive from the reviewed release file list."""
import argparse
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

PUBLIC_FILES = (
    "reproducibles_lab/transfer/prepare588.py",
    "reproducibles_lab/transfer/train588.py",
    "reproducibles_lab/transfer/evaluate588.py",
    "reproducibles_lab/transfer/reference.json",
    "reproducibles_lab/transfer/evidence.json",
    "reproducibles_lab/transfer/verify.py",
    "reproducibles_lab/transfer/replicate.py",
    "reproducibles_lab/transfer/requirements.txt",
    "reproducibles_lab/transfer/README.md",
    "reproducibles_lab/transfer/FINDINGS.md",
    "tests/test_transfer_evidence.py",
    ".gitignore",
    "CITATION.cff",
    "LICENSE",
    "README.md",
    "WHITEPAPER.md",
    "docs/benchmark_evidence.md",
    "docs/claim_evidence.md",
    "docs/research/2026-12-29/README.md",
    "docs/research/2026-12-29/observations.json",
    "docs/research/2026-12-29/verify_observations.py",
    "reproducibles_lab/README.md",
    "reproducibles_lab/run.py",
    "reproducibles_lab/results.json",
    "docs/geode_vram_scaling_chart.html",
    "docs/training_efficiency_20261222.md",
    "docs/training_efficiency_20261225.md",
    "export_source.py",
    "geode_poc/__init__.py",
    "geode_poc/checkpoint.py",
    "geode_poc/growth.py",
    "geode_poc/model.py",
    "geode_poc/packed_ternary.py",
    "pyproject.toml",
    "tests/test_geode_poc.py",
    "tests/test_triton_unpack.py",
)

PRIVATE_METADATA = re.compile(
    r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|/(?:home|mnt|media|Users)/"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"
    r"|AKIA[A-Z0-9]{16})\b"
)


def export_source(root: Path, output: Path) -> None:
    """Validate each listed file and exclusively create the local ZIP."""
    root = root.resolve()
    files = {}
    for name in PUBLIC_FILES:
        source = root / name
        if source.resolve() != source or not source.is_file():
            raise ValueError(f"Expected a regular release file: {name}")
        content = source.read_bytes()
        if PRIVATE_METADATA.search(content.decode("utf-8")):
            raise ValueError(f"Possible private metadata in {name}")
        files[name] = content
    with ZipFile(output, mode="x", compression=ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export_source(Path(__file__).resolve().parent, args.output)

