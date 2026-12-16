"""Record a public patch replay or a read-only teacher session, then grade it separately."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from .data import (
    CATALOG,
    PIN,
    ROOT,
    SYSTEM,
    candidate_sha,
    clean,
    observe,
    render,
    require,
    sha,
    validate,
)

# Scripted reads selected with knowledge of each public solution. No model inference.
READS = {
    "robotics": [
        ("control/xferfcn.py", 1228, 1256),
        ("control/xferfcn.py", 1332, 1357),
        ("control/tests/discrete_test.py", 551, 563),
    ],
    "cad": [
        ("src/build123d/objects_part.py", 81, 109),
        ("src/build123d/topology/shape_core.py", 3699, 3712),
        ("tests/test_build_part.py", 72, 82),
        ("tests/test_build_part.py", 133, 145),
    ],
}


def checked_task(domain):
    task = CATALOG[domain]
    folder = ROOT / task["path"]
    require(folder.is_dir(), f"Run python3 harness/install_tasks.py --domain {domain}")
    # This checks the pinned archive inventory and the complete workspace fingerprint.
    subprocess.run(
        [sys.executable, str(ROOT / "harness/install_tasks.py"), "--domain", domain],
        check=True,
        stdout=sys.stderr,
    )
    return folder


def scripted(domain, folder):
    for path, start, end in READS[domain]:
        yield "READ " + json.dumps(dict(path=path, start=start, end=end))
    yield "PATCH\n" + (folder / "solution/fix.patch").read_text()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def teacher(endpoint, model, messages):
    """The caller must opt in to sending the public instruction and source excerpts."""
    url = urlsplit(endpoint)
    require(
        url.scheme == "https"
        or (url.scheme == "http" and url.hostname in ("127.0.0.1", "::1", "localhost")),
        "use HTTPS or loopback",
    )
    require(not url.username and not url.password and not url.query, "use TEACHER_API_KEY")
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("TEACHER_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(
        dict(model=model, messages=[render(m) for m in messages], max_tokens=8192, temperature=0)
    ).encode()
    req = urllib.request.Request(endpoint, data=data, headers=headers)
    with urllib.request.build_opener(NoRedirect()).open(req, timeout=180) as resp:
        choice = json.load(resp)["choices"][0]
    require(choice["finish_reason"] == "stop", "truncated teacher response")
    return choice["message"]["content"]


def collect(domain, folder, producer, next_action):
    task = CATALOG[domain]
    messages = [
        dict(role="system", content=SYSTEM, loss_weight=0),
        dict(role="user", content=clean((folder / "instruction.md").read_text()), loss_weight=0),
    ]
    for step in range(17):
        action = clean(next_action(messages))
        if action.startswith("PATCH\n"):
            messages.append(dict(role="assistant", content=action, loss_weight=1))
            break
        require(step < 16, "teacher exceeded 16 reads")
        observation = observe(folder / "environment/workspace", action)
        call = f"read-{step + 1}"
        messages.append(dict(role="assistant", content=action, call_id=call, loss_weight=1))
        messages.append(dict(role="tool", content=observation, call_id=call, loss_weight=0))
    record = dict(
        task=task["id"],
        domain=domain,
        base=task["base"],
        revision=PIN["hf_revision"],
        source="teacher" if producer else "reference_replay",
        producer=producer or "public solution/fix.patch",
        messages=messages,
        patch_sha256=sha(action[6:]),
    )
    validate(record)
    return record


def verify(record, folder):
    patch = validate(record)
    require("verification" not in record, "expected a fresh candidate")
    workspace = folder / "environment/workspace"
    require(
        record["messages"][1]["content"] == (folder / "instruction.md").read_text(), "wrong prompt"
    )
    for action, result in zip(record["messages"][2:-1:2], record["messages"][3::2], strict=True):
        require(observe(workspace, action["content"]) == result["content"], "stale observation")
    if record["source"] == "reference_replay":
        require(patch == (folder / "solution/fix.patch").read_text(), "not the released patch")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        submission = root / "submission"
        shutil.copytree(workspace, submission, symlinks=True)
        subprocess.run(
            ["git", "apply", "--no-index", "-"],
            cwd=submission,
            input=patch.encode(),
            check=True,
            env={**os.environ, "GIT_CEILING_DIRECTORIES": str(root.resolve())},
        )
        output = root / "verifier"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "harness/evaluate.py"),
                "--task",
                record["domain"],
                "--workspace",
                str(submission),
                "--output",
                str(output),
            ],
            check=True,
        )
        episode = json.loads((output / "episode.json").read_text())
        details = json.loads((output / "details.json").read_text())
        expected = ROOT / "results/validated" / record["task"] / "reference/details.json"
        require(
            details["checks"] == json.loads(expected.read_text())["checks"]
            and all(x is True for x in details["checks"].values()),
            "behavior checks failed",
        )
        require(
            episode["reward"] == 1 and not episode["env_error"] and not episode["error"],
            "only verified successes qualify",
        )
        record["verification"] = dict(
            episode, patch_sha256=sha(patch), candidate_sha256=candidate_sha(record)
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("replay", "teacher", "verify"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--out", type=Path, required=True)
        if name != "verify":
            cmd.add_argument(
                "--domain", required=True, choices=list(READS if name == "replay" else CATALOG)
            )
        if name == "teacher":
            cmd.add_argument("--endpoint", required=True)
            cmd.add_argument("--model", required=True)
        if name == "verify":
            cmd.add_argument("candidate", type=Path)
            cmd.add_argument(
                "--reviewed",
                action="store_true",
                required=True,
                help="I reviewed the source, permissions and patch before execution",
            )
    args = ap.parse_args()
    require(not args.out.exists(), "choose a new output file")
    if args.mode == "verify":
        record = json.loads(args.candidate.read_text())
        verify(record, checked_task(record["domain"]))
    else:
        folder = checked_task(args.domain)
        if args.mode == "replay":
            actions = scripted(args.domain, folder)
            record = collect(args.domain, folder, None, lambda history: next(actions))
        else:
            require(args.model.strip(), "model required")
            record = collect(
                args.domain,
                folder,
                args.model,
                lambda history: teacher(args.endpoint, args.model, history),
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(record, out, ensure_ascii=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
