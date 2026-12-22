"""Stand in for the end of a tutorial's *_verify.R, for tests that make up its output."""
import hashlib
import json
from pathlib import Path


def record_r_versions(folder: Path, seurat: str = "6.0.1") -> None:
    """Write the ``r_versions.json`` that ``tutorials/r_versions.R`` writes beside ``r_*``."""
    files = {p.name: hashlib.md5(p.read_bytes()).hexdigest()
             for p in sorted(folder.glob("r_*")) if p.name != "r_versions.json"}
    versions = {"R": "4.6.1", "Seurat": seurat, "SeuratObject": "5.4.0", "sctransform": "0.4.3"}
    (folder / "r_versions.json").write_text(json.dumps({"versions": versions, "files": files}))
