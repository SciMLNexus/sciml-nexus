"""Build all customer distribution artifacts into dist/ with SHA256SUMS.txt."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_python_packages() -> None:
    """Build wheel (.whl) and source tarball (.tar.gz) for sciml-nexus and sciml-nexus-client."""
    subprocess.run(["python", "-m", "build", str(ROOT), "--outdir", str(DIST)], check=True)
    subprocess.run(
        ["python", "-m", "build", str(ROOT / "sdk" / "sciml-nexus-client"), "--outdir", str(DIST)],
        check=True,
    )


def build_weights_bundle(version: str = "0.1.0") -> Path:
    """Package weights/bundle.json, frozen checkpoints, validation JSONs, and modelcards."""
    out = DIST / f"sciml-nexus-weights-{version}.tar.gz"
    with tarfile.open(out, "w:gz") as tf:
        for rel in ("weights/bundle.json", "weights/checkpoints", "validation", "modelcards"):
            p = ROOT / rel
            if p.exists():
                tf.add(p, arcname=rel)
    return out


def build_selfhosted_kit(version: str = "0.1.0") -> Path:
    """Package Docker Compose, Helm, Terraform, Grafana, Caddy, docs, and SBOM into a customer zip."""
    out = DIST / f"sciml-nexus-selfhosted-{version}.zip"
    include_items = [
        "compose.yaml",
        ".env.example",
        "README.md",
        "CHANGELOG.md",
        "THIRD_PARTY_NOTICES",
        "sbom.cdx.json",
        "deploy",
        "docs",
    ]
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in include_items:
            p = ROOT / rel
            if p.is_file():
                zf.write(p, arcname=f"sciml-nexus-{version}/{rel}")
            elif p.is_dir():
                for child in sorted(p.rglob("*")):
                    if child.is_file():
                        zf.write(child, arcname=f"sciml-nexus-{version}/{child.relative_to(ROOT).as_posix()}")
    return out


def export_docker_tar_gz(image: str = "sciml-nexus:0.1.0", version: str = "0.1.0") -> Path:
    """Export built Docker image into a gzip-compressed OCI archive for offline delivery."""
    raw_tar = DIST / f"sciml-nexus-image-{version}.tar"
    gz_tar = DIST / f"sciml-nexus-image-{version}.tar.gz"
    subprocess.run(["docker", "save", "-o", str(raw_tar), image], check=True)
    with raw_tar.open("rb") as src, gzip.open(gz_tar, "wb", compresslevel=6) as dst:
        shutil.copyfileobj(src, dst, length=1 << 20)
    raw_tar.unlink(missing_ok=True)
    return gz_tar


def write_checksums() -> Path:
    sums_path = DIST / "SHA256SUMS.txt"
    lines = []
    for f in sorted(DIST.iterdir()):
        if f.is_file() and f.name != "SHA256SUMS.txt":
            lines.append(f"{_sha256(f)}  {f.name}")
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Package sciml-nexus release artifacts")
    parser.add_argument("--version", default="0.1.0")
    parser.add_argument("--skip-docker-export", action="store_true")
    parser.add_argument("--skip-weights", action="store_true")
    args = parser.parse_args()

    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir(parents=True, exist_ok=True)

    build_python_packages()
    if not args.skip_weights:
        build_weights_bundle(args.version)
    build_selfhosted_kit(args.version)
    if not args.skip_docker_export:
        export_docker_tar_gz(f"sciml-nexus:{args.version}", args.version)
    sums = write_checksums()
    print(f"Release artifacts ready in {DIST}:")
    print(sums.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
