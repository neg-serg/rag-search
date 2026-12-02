import contextlib
import importlib.machinery
import importlib.util
import io
import os
from pathlib import Path
import sqlite3
import struct
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SOURCE = os.environ.get("RAG_SEARCH_BIN", str(ROOT / "rag-search"))


def load_module(overrides=None):
    """Load the extensionless CLI with an isolated environment."""
    loader = importlib.machinery.SourceFileLoader("rag_search_under_test", SOURCE)
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(os.environ, {}, clear=True):
        os.environ["HOME"] = "/tmp/rag-search-test-home"
        if overrides:
            os.environ.update(overrides)
        loader.exec_module(module)
    return module


class RagSearchBehaviorTests(unittest.TestCase):
    def setUp(self):
        self.mod = load_module()

    def test_pack_vec_normalizes(self):
        blob = self.mod.pack_vec([3.0, 4.0])
        x, y = struct.unpack("<2f", blob)
        self.assertAlmostEqual(x, 0.6)
        self.assertAlmostEqual(y, 0.8)

    def test_pack_vec_keeps_zero_vector(self):
        blob = self.mod.pack_vec([0.0, 0.0])
        self.assertEqual(struct.unpack("<2f", blob), (0.0, 0.0))

    def test_unpack_vec_uses_the_declared_dimension(self):
        values = [0.0] * (self.mod.VEC_DIM - 1) + [1.0]
        blob = struct.pack(f"<{self.mod.VEC_DIM}f", *values)
        unpacked = self.mod.unpack_vec(blob)
        self.assertEqual(len(unpacked), self.mod.VEC_DIM)
        self.assertEqual(unpacked[-1], 1.0)

    def test_markdown_preserves_headings_and_fences(self):
        text = "# One\nalpha\n```python\n# not a heading\n\nbody\n```\n# Two\nbeta"
        chunks = self.mod.chunk_markdown(text)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0][0], "One")
        self.assertIn("# not a heading", chunks[0][1])
        self.assertIn("\n\nbody", chunks[0][1])
        self.assertEqual(chunks[1], ("Two", "# Two\nbeta"))

    def test_oversized_markdown_splits_at_paragraph_boundaries(self):
        paragraphs = [f"marker-{i}-" + "x" * 1200 for i in range(4)]
        chunks = self.mod.chunk_markdown("# Big\n" + "\n\n".join(paragraphs))
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(heading == "Big" for heading, _ in chunks))
        for i in range(4):
            self.assertIn(f"marker-{i}-", "".join(content for _, content in chunks))
        self.assertNotIn("```", "")

    def test_cli_search_defaults(self):
        argv = ["rag-search", "search", "query"]
        with mock.patch.object(self.mod.sys, "argv", argv):
            with mock.patch.object(self.mod, "cmd_search", return_value=0) as fn:
                self.assertEqual(self.mod.main(), 0)
        args = fn.call_args.args[0]
        self.assertEqual((args.n, args.llm, args.rerank), (5, False, True))
        self.assertEqual(args.query, "query")

    def test_cli_search_flags(self):
        argv = ["rag-search", "search", "--no-rerank", "--llm", "-n", "8", "q"]
        with mock.patch.object(self.mod.sys, "argv", argv):
            with mock.patch.object(self.mod, "cmd_search", return_value=0) as fn:
                self.assertEqual(self.mod.main(), 0)
        args = fn.call_args.args[0]
        self.assertEqual((args.n, args.llm, args.rerank), (8, True, False))

    def test_cli_without_a_command_prints_help_and_returns_two(self):
        with mock.patch.object(self.mod.sys, "argv", ["rag-search"]):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(self.mod.main(), 2)
        self.assertIn("usage: rag-search", out.getvalue())

    def test_invalid_cli_values_exit_two(self):
        cases = [
            ["rag-search", "reranker", "invalid"],
            ["rag-search", "search", "-n", "invalid", "q"],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                with mock.patch.object(self.mod.sys, "argv", argv):
                    with contextlib.redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit) as raised:
                            self.mod.main()
                self.assertEqual(raised.exception.code, 2)

    def test_path_wins_when_discovering_llama_server(self):
        with mock.patch.object(self.mod.shutil, "which", return_value="/usr/bin/llama-server"):
            self.assertEqual(self.mod.find_llama_server(), "/usr/bin/llama-server")

    def test_healthy_reranker_does_not_spawn(self):
        with mock.patch.object(self.mod, "reranker_status", return_value=True):
            with mock.patch.object(self.mod, "find_llama_server") as discover:
                with mock.patch.object(self.mod.subprocess, "Popen") as popen:
                    self.assertTrue(self.mod.ensure_reranker())
        discover.assert_not_called()
        popen.assert_not_called()

    def test_missing_reranker_binary_returns_false_without_writes(self):
        with mock.patch.object(self.mod, "reranker_status", return_value=False):
            with mock.patch.object(self.mod, "find_llama_server", return_value=None):
                with mock.patch.object(self.mod.os, "makedirs") as makedirs:
                    with mock.patch.object(self.mod.subprocess, "Popen") as popen:
                        self.assertFalse(self.mod.ensure_reranker())
        makedirs.assert_not_called()
        popen.assert_not_called()

    def test_reranker_start_uses_a_detached_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.mod.INDEX_DIR = tmp
            self.mod.RERANK_PORT = 8013
            with mock.patch.object(self.mod, "reranker_status", side_effect=[False, True]):
                with mock.patch.object(self.mod, "find_llama_server", return_value="/bin/llama-server"):
                    with mock.patch.object(self.mod.os.path, "exists", return_value=True):
                        with mock.patch("builtins.open", mock.mock_open()) as opened:
                            with mock.patch.object(self.mod.subprocess, "Popen") as popen:
                                with mock.patch.object(self.mod.time, "sleep"):
                                    self.assertTrue(self.mod.ensure_reranker())
        expected = [
            "/bin/llama-server",
            "--model", self.mod.RERANK_MODEL,
            "--rerank",
            "--port", "8013",
            "--ctx-size", "8192",
            "--no-webui",
        ]
        self.assertEqual(popen.call_args.args[0], expected)
        self.assertTrue(popen.call_args.kwargs["start_new_session"])
        self.assertIs(popen.call_args.kwargs["stdout"], opened.return_value)
        self.assertIs(popen.call_args.kwargs["stderr"], self.mod.subprocess.STDOUT)

    def test_search_maps_reranker_positions_back_to_chunk_rows(self):
        rows = [
            (0, "a.md", "A", "first", b""),
            (1, "b.md", "B", "second", b""),
        ]
        args = mock.Mock(query="q", n=2, llm=False, rerank=True)
        with mock.patch.object(self.mod, "load_index", return_value=(rows, [[1.0, 0.0], [0.5, 0.0]], {})):
            with mock.patch.object(self.mod, "embed", return_value=[[1.0, 0.0]]):
                with mock.patch.object(self.mod, "ensure_reranker", return_value=True):
                    with mock.patch.object(self.mod, "rerank", return_value={0: -1.0, 1: 2.0}) as rerank:
                        with contextlib.redirect_stdout(io.StringIO()) as out:
                            self.assertEqual(self.mod.cmd_search(args), 0)
        rerank.assert_called_once_with("q", ["first", "second"])
        headings = [line for line in out.getvalue().splitlines() if line.startswith("#")]
        self.assertIn("b.md", headings[0])
        self.assertIn("a.md", headings[1])

    def test_reranker_stop_uses_http_and_tolerates_disconnect(self):
        args = mock.Mock(action="stop")
        with mock.patch.object(self.mod, "http_json", side_effect=self.mod.urllib.error.URLError("closed")) as http:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(self.mod.cmd_reranker(args), 0)
        http.assert_called_once_with(f"{self.mod.RERANK_URL}/shutdown", timeout=5)

    def test_db_connect_creates_a_wal_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.mod.INDEX_DIR = os.path.join(tmp, "nested")
            self.mod.INDEX_DB = os.path.join(self.mod.INDEX_DIR, "index.sqlite")
            conn = self.mod.db_connect()
            try:
                self.assertTrue(os.path.isfile(self.mod.INDEX_DB))
                self.assertEqual(conn.execute("PRAGMA journal_mode").fetchone()[0].lower(), "wal")
            finally:
                conn.close()

    def test_empty_meta_means_an_empty_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.mod.INDEX_DIR = tmp
            self.mod.INDEX_DB = os.path.join(tmp, "index.sqlite")
            conn = self.mod.db_connect()
            conn.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
            conn.close()
            self.assertEqual(self.mod.load_index(), (None, None, None))

    def test_index_writes_normalized_rows_and_meta(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes = Path(tmp) / "notes"
            notes.mkdir()
            source = notes / "note.md"
            source.write_text("# Heading\nhello", encoding="utf-8")
            self.mod.NOTES_DIR = str(notes)
            self.mod.INDEX_DIR = str(Path(tmp) / "index")
            self.mod.INDEX_DB = os.path.join(self.mod.INDEX_DIR, "index.sqlite")
            self.mod.VEC_DIM = 2
            with mock.patch.object(self.mod, "collect_files", return_value=[str(source)]):
                with mock.patch.object(self.mod, "embed", return_value=[[3.0, 4.0]]):
                    self.assertIsNone(self.mod.cmd_index(mock.Mock()))
            rows, vecs, meta = self.mod.load_index()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][1:4], ("note.md", "Heading", "# Heading\nhello"))
            self.assertEqual(len(vecs), 1)
            self.assertAlmostEqual(vecs[0][0], 0.6)
            self.assertAlmostEqual(vecs[0][1], 0.8)
            self.assertEqual(meta["embed_model"], self.mod.EMBED_MODEL)
            self.assertEqual(meta["chunks"], "1")
            self.assertEqual(meta["files"], "1")
            self.assertIn("built", meta)

    def test_index_replaces_old_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes = Path(tmp) / "notes"
            notes.mkdir()
            source = notes / "note.md"
            source.write_text("replacement", encoding="utf-8")
            self.mod.NOTES_DIR = str(notes)
            self.mod.INDEX_DIR = str(Path(tmp) / "index")
            self.mod.INDEX_DB = os.path.join(self.mod.INDEX_DIR, "index.sqlite")
            conn = self.mod.db_connect()
            conn.execute("CREATE TABLE chunks(id INTEGER PRIMARY KEY, path TEXT, heading TEXT, content TEXT, vec BLOB)")
            conn.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
            conn.execute("INSERT INTO chunks VALUES(1, 'stale', '', 'stale', x'00')")
            conn.close()
            self.mod.VEC_DIM = 1
            with mock.patch.object(self.mod, "collect_files", return_value=[str(source)]):
                with mock.patch.object(self.mod, "embed", return_value=[[1.0]]):
                    self.mod.cmd_index(mock.Mock())
            conn = sqlite3.connect(self.mod.INDEX_DB)
            try:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0], 1)
                self.assertEqual(conn.execute("SELECT content FROM chunks").fetchone()[0], "replacement")
            finally:
                conn.close()

    def test_index_without_files_returns_one_without_embedding(self):
        with mock.patch.object(self.mod, "collect_files", return_value=[]):
            with mock.patch.object(self.mod, "embed") as embed:
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(self.mod.cmd_index(mock.Mock()), 1)
        embed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
