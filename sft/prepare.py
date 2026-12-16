"""Export verified demonstrations into a standalone local ShareGPT dataset."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from .data import CATALOG, PIN, ROOT, require, rows, sha

EXAMPLES = [ROOT / "sft/examples" / f"{d}.json" for d in ("robotics", "cad")]
INFO = {
    "scientific_repairs": {
        "file_name": "data/train.jsonl",
        "formatting": "sharegpt",
        "columns": {"messages": "conversations", "system": "system"},
        "tags": {
            "role_tag": "from",
            "content_tag": "value",
            "user_tag": "human",
            "assistant_tag": "gpt",
        },
    }
}


def export(paths, dest):
    require(not dest.exists(), "choose a fresh dataset directory")
    manifest = {
        "hf_repository": PIN["hf_repository"],
        "hf_revision": PIN["hf_revision"],
        "records": [],
    }
    samples = []
    seen = set()
    projects = set()
    for path in paths:
        raw = path.read_text(encoding="utf-8")
        record = json.loads(raw)
        batch = list(rows(record))
        key = record["task"], record["patch_sha256"]
        require(key not in seen, "duplicate task and patch")
        seen.add(key)
        projects.add(CATALOG[record["domain"]]["repo"])
        manifest["records"].append(
            {
                "task": record["task"],
                "source": record["source"],
                "base": record["base"],
                "sha256": sha(raw),
                "patch_sha256": record["patch_sha256"],
                "first_row": len(samples),
                "targets": len(batch),
                "checks": record["verification"]["passed"],
            }
        )
        samples.extend(batch)
    require(samples, "no targets")
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in samples)
    manifest.update(rows=len(samples), train_sha256=sha(data))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "dataset"
        (out / "data").mkdir(parents=True)
        (out / "data/train.jsonl").write_text(data, encoding="utf-8")
        for name, obj in [("manifest.json", manifest), ("dataset_info.json", INFO)]:
            (out / name).write_text(json.dumps(obj, indent=2) + "\n")
        for project in sorted(projects):
            shutil.copytree(ROOT / "licenses" / project, out / "licenses" / project)
        for name in ["NOTICE", "LICENSE"]:
            shutil.copyfile(ROOT / name, out / name)
        shutil.copyfile(ROOT / "sft/DATA_CARD.md", out / "README.md")
        out.rename(dest)
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "local-data/sft")
    ap.add_argument(
        "--record",
        type=Path,
        action="append",
        help="explicit verified record, repeat to include several instead of the bundled pair",
    )
    args = ap.parse_args()
    print(json.dumps(export(args.record or EXAMPLES, args.out), indent=2))
