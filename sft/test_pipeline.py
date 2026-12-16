"""Offline invariants. No model libraries, network or containers required."""

import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from .collect import collect, teacher
from .data import SYSTEM, candidate_sha, clean, observe, rows, validate
from .prepare import EXAMPLES, export
from .train import encode, load_rows


class Tokens:
    """Deterministic tokenizer double with a one-token assistant header."""

    eos_token_id = 0

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict):
        result = []
        for msg in messages:
            result.extend([1, *map(ord, msg["content"]), 0])
        return result + ([1] if add_generation_prompt else [])

    def decode(self, tokens):
        return "".join(map(chr, tokens))


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.record = json.loads(EXAMPLES[0].read_text())

    def test_deterministic_export_and_evidence(self):
        dest = self.tmp / "dataset"
        result = export(EXAMPLES, dest)
        data, digest = load_rows(dest)
        self.assertEqual(result, export(EXAMPLES, self.tmp / "second"))
        self.assertEqual([r["targets"] for r in result["records"]], [4, 5])
        self.assertEqual([r["checks"] for r in result["records"]], [38, 9])
        self.assertEqual(len(data), 9)
        self.assertEqual(
            sum(r["conversations"][-1]["value"].startswith("PATCH\n") for r in data), 2
        )
        run, reload = [
            json.loads(Path(__file__).with_name(f).read_text()) for f in ("run.json", "reload.json")
        ]
        self.assertEqual(run["train_sha256"], digest)
        self.assertEqual(reload["train_sha256"], digest)
        self.assertEqual(run["steps"], len(data))
        self.assertEqual(sum(run["target_tokens"]), reload["tokens"])
        self.assertGreater(run["changed_tensors"], 0)
        with self.assertRaises(ValueError):
            export(EXAMPLES, dest)
        with self.assertRaises(ValueError):
            export([EXAMPLES[0]] * 2, self.tmp / "duplicate")
        (dest / "data/train.jsonl").write_text("[]")
        with self.assertRaises(ValueError):
            load_rows(dest)

    def test_only_last_action_supervised(self):
        sample = list(rows(self.record))[-1]
        ids, labels = encode(sample, Tokens(), 50_000)
        target = sample["conversations"][-1]["value"]
        self.assertEqual(labels[-len(target) - 1 :], [*map(ord, target), 0])
        self.assertTrue(all(i == -100 for i in labels[: -len(target) - 1]))
        self.assertEqual(len(ids), len(labels))
        with self.assertRaises(ValueError):
            encode(sample, Tokens(), len(ids) - 1)

    def test_masked_action_preserved_as_context(self):
        self.record["messages"][2]["loss_weight"] = 0
        self.record["verification"]["candidate_sha256"] = candidate_sha(self.record)
        batch = list(rows(self.record))
        self.assertEqual(len(batch), 3)
        self.assertEqual(
            batch[0]["conversations"][1]["value"], self.record["messages"][2]["content"]
        )
        self.assertTrue(batch[0]["conversations"][2]["value"].startswith("OBSERVATION\n"))

    def test_bad_ids_context_and_patch(self):
        for pos, field, new in [
            (3, "call_id", "read-9"),
            (4, "call_id", "read-1"),
            (3, "loss_weight", 1),
            (1, "loss_weight", 1),
            (0, "content", "bad"),
            (-1, "content", "PATCH\n--- tampered"),
        ]:
            with self.subTest(pos=pos, field=field), self.assertRaises(ValueError):
                record = json.loads(EXAMPLES[0].read_text())
                record["messages"][pos][field] = new
                validate(record)

    def test_bad_evidence(self):
        for field, new in [
            ("id", "other"),
            ("env_error", True),
            ("reward", 0),
            ("passed", 37),
            ("error", "timeout"),
            ("candidate_sha256", "stale"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                record = json.loads(EXAMPLES[0].read_text())
                record["verification"][field] = new
                list(rows(record))
        self.record["messages"][3]["content"] += "\nchanged"
        with self.assertRaises(ValueError):
            list(rows(self.record))

    def test_filter_and_file_boundary(self):
        for unsafe in [
            "",
            "Bearer " + "x" * 27,
            "person@example.org",
            "<|im_end|>",
            "hf_" + "y" * 24,
        ]:
            with self.assertRaises(ValueError):
                clean(unsafe)
        clean("+@pytest.mark.parametrize")
        base = self.tmp / "src"
        base.mkdir()
        secret = self.tmp / "other"
        secret.write_text("outside")
        (base / "linked").symlink_to(secret)
        for path in ["../other", str(secret), "linked", ".env"]:
            with self.assertRaises(ValueError):
                observe(base, "READ " + json.dumps(dict(path=path, start=1, end=2)))

    def test_teacher_read_and_submit(self):
        workspace = self.tmp / "environment/workspace"
        workspace.mkdir(parents=True)
        (workspace / "x.py").write_text("a\nb\n")
        (self.tmp / "instruction.md").write_text("Fix x.")
        replies = [
            'READ {"path":"x.py","start":2,"end":2}',
            "PATCH\n--- a/x.py\n+++ b/x.py\n@@ -1,2 +1,2 @@\n a\n-b\n+c\n",
        ]
        with patch("sft.collect.urllib.request.build_opener") as factory:
            send = factory.return_value.open
            send.side_effect = [
                BytesIO(
                    json.dumps(
                        dict(choices=[dict(finish_reason="stop", message=dict(content=t))])
                    ).encode()
                )
                for t in replies
            ]
            result = collect(
                "robotics",
                self.tmp,
                "test-teacher",
                lambda h: teacher("http://localhost/v1/chat/completions", "test-teacher", h),
            )
            wire = json.loads(send.call_args.args[0].data)["messages"]
            self.assertEqual(wire[0]["content"], SYSTEM)
            self.assertEqual(wire[-1], dict(role="user", content="OBSERVATION\n2: b"))
            self.assertEqual(result["source"], "teacher")
            with self.assertRaises(ValueError):
                list(rows(result))


if __name__ == "__main__":
    unittest.main()
