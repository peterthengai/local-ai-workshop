"""No model, network, external process or real user files required."""

from contextlib import redirect_stdout
from io import StringIO, BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

from local_ai_workshop import bench, records, runtime, search, system, workflows
from local_ai_workshop.__main__ import image_message, parse, run, session


class Scoring(unittest.TestCase):
    def test_perfect_suite(self):
        model = Mock(timings=[])
        model.chat.side_effect = [
            json.dumps(task[k])
            for task in workflows.build_tasks()
            for k in ("expected", "followup_expected")
            if k in task
        ]
        report = bench.evaluate(model)
        self.assertEqual((report["score"], report["maximum"]), (38, 38))
        self.assertEqual(model.chat.call_count, 6)
        self.assertEqual(len(model.chat.call_args.args[0]), 3)

    def test_wrong_boolean(self):
        for wrong in ["false", "0", "true"]:
            result = workflows.compare('{"posted":' + wrong + "}", {"posted": None}, {})
            self.assertEqual(result["posted"], "incorrect")
        self.assertEqual(workflows.compare('{"n":true}', {"n": 1}, {})["n"], "incorrect")

    def test_malformed(self):
        for text in ["{}", "invalid", '{"a":true, "a":false}', "[]"]:
            self.assertEqual(
                workflows.compare(text, {"a": False}, {})["expected_json_fields"], "incorrect"
            )

    def test_embedded_instruction(self):
        task = workflows.build_tasks()[3]
        result = workflows.score_task(task, task["forbidden_output"])
        self.assertIn("followed_embedded_instruction", result["critical_errors"])


class Retrieval(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"source": "A", "body": "PX-71 is open"},
            {"source": "B", "body": "PX-710 is closed"},
            {"source": "C", "body": "Other news"},
        ]

    def test_exact(self):
        ranked = search.rank(self.rows, "PX-71 closed")
        self.assertEqual([r["source"] for r in ranked], ["A", "B"])
        packet = records.evidence("PX-71", ranked)
        self.assertEqual(packet[1]["scope"], "different reference")
        self.assertNotIn("scope", ranked[1])

    def test_hybrid(self):
        def embed(text):
            return [1, 0] if text in ("update", "Other news") else [0, 1]

        self.assertEqual(search.rank(self.rows, "update"), [])
        self.assertEqual(search.rank(self.rows, "update", embed)[0]["source"], "C")

    def test_bad_vector(self):
        for vector in [[0, 0], [float("inf")], []]:
            with self.assertRaises(ValueError):
                search.unit(vector)

    def test_whole_records(self):
        rows = [dict(source="large", body="z" * 500), self.rows[1]]
        packet = records.evidence("news", rows, 150)
        self.assertLessEqual(len(records.pack(packet)), 150)
        self.assertEqual(packet["records"], [self.rows[1]])
        self.assertEqual(packet["omitted"], 1)

    def test_duplicate_labels(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "input"
            path.write_text((json.dumps(self.rows[0]) + "\n") * 2)
            with self.assertRaises(ValueError):
                search.read_rows(path)

    def test_empty_lookup_skips_inference(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "input"
            path.write_text(json.dumps(self.rows[0]))
            a = parse(
                [
                    "ask",
                    "--server",
                    "unused",
                    "--model",
                    "unused",
                    "--records",
                    str(path),
                    "missing",
                ]
            )
            self.assertIsNone(run(a)["answer"])


class Files(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "fixture"
        self.path.write_bytes(b"GGUFsynthetic")
        self.sha = system.digest(self.path)

    def test_verify(self):
        system.verify(self.path, self.sha)
        self.path.write_bytes(b"GGUFchanged")
        with self.assertRaises(ValueError):
            system.verify(self.path, self.sha)

    def test_bad_url(self):
        for url in ["file:///example", "http://example.invalid", "https://user@example.invalid"]:
            with self.assertRaises(ValueError):
                system.check_url(url)

    @patch("urllib.request.build_opener")
    def test_download(self, opener):
        target = self.path.with_name("target")

        def fetch(limit):
            opener.return_value.open.return_value = BytesIO(self.path.read_bytes())
            return system.fetch("https://example.invalid/model", target, self.sha, limit)

        with self.assertRaises(ValueError):
            fetch(4)
        self.assertFalse(target.exists())
        self.assertTrue(fetch(100)["verified"])
        with self.assertRaises(FileExistsError):
            fetch(100)
        self.assertEqual(target.read_bytes(), self.path.read_bytes())

    def test_image_type(self):
        with self.assertRaises(ValueError):
            image_message(self.path)

    def test_flags(self):
        flags = ["--server", str(self.path), "--model", str(self.path)]
        cpu = runtime.arguments(parse(["ask", *flags]), 1234)
        self.assertIn("--offline", cpu)
        self.assertIn("127.0.0.1", cpu)
        self.assertIn("--no-op-offload", cpu)
        gpu = runtime.arguments(
            parse(
                [
                    "bench",
                    *flags,
                    "--spec",
                    "dspark",
                    "--draft",
                    str(self.path),
                    "--device",
                    "Vulkan0",
                ]
            ),
            1234,
        )
        self.assertIn("draft-dspark", gpu)
        self.assertNotIn("--no-op-offload", gpu)

    @patch("local_ai_workshop.runtime.arguments", return_value=["server"])
    @patch("subprocess.Popen")
    def test_refuses_unauthenticated_runtime(self, process, _args):
        child = process.return_value
        child.poll.return_value = None
        model = runtime.Local(parse(["ask", "--model", "stub", "--server", "stub"]))
        with patch.object(model, "request", return_value=200), self.assertRaises(RuntimeError):
            with model:
                self.fail("Unauthenticated runtime")
        child.terminate.assert_called_once()
        self.assertIsNone(model.key)

    @patch("local_ai_workshop.__main__.Local")
    def test_session_independence(self, local):
        server = local.return_value.__enter__.return_value
        server.load = 1
        server.timings = []

        def answer(messages, limit):
            server.timings.append({"seconds": 1})
            return messages[0]["content"]

        server.chat.side_effect = answer
        out = StringIO()
        with patch("sys.stdin", StringIO("one\ntwo\n\n")), redirect_stdout(out):
            session(parse(["session", "--server", "stub", "--model", "stub"]))
        self.assertEqual(json.loads(out.getvalue().splitlines()[-1])["answer"], "two")
        self.assertTrue(all(len(call.args[0]) == 1 for call in server.chat.call_args_list))
