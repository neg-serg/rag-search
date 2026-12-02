import tempfile
import unittest
from unittest import mock

from test_behavior import load_module


class RagSearchPortabilityTests(unittest.TestCase):
    def test_default_reranker_model_lives_in_the_user_data_dir(self):
        with tempfile.TemporaryDirectory() as home:
            mod = load_module({"HOME": home})
            expected = (
                f"{home}/.local/share/rag-notes/models/"
                "bge-reranker-v2-m3-Q4_K_M.gguf"
            )
            self.assertEqual(mod.RERANK_MODEL, expected)

    def test_host_model_and_port_override_the_generic_defaults(self):
        mod = load_module({
            "RAG_RERANK_MODEL": "/host/models/custom.gguf",
            "RAG_RERANK_PORT": "9013",
        })
        self.assertEqual(mod.RERANK_MODEL, "/host/models/custom.gguf")
        self.assertEqual(mod.RERANK_URL, "http://127.0.0.1:9013")

    def test_explicit_llama_server_wins_over_path_discovery(self):
        mod = load_module({"RAG_LLAMA_SERVER": "/opt/llama-server"})
        with mock.patch.object(mod.shutil, "which", side_effect=AssertionError("PATH was consulted")):
            self.assertEqual(mod.find_llama_server(), "/opt/llama-server")

    def test_missing_server_does_not_search_the_nix_store(self):
        mod = load_module()
        with mock.patch.object(mod.shutil, "which", return_value=None):
            if hasattr(mod, "glob"):
                hits = [
                    "/nix/store/a-llama-cpp/bin/llama-server",
                    "/nix/store/z-llama-cpp/bin/llama-server",
                ]
                with mock.patch.object(mod.glob, "glob", return_value=hits):
                    result = mod.find_llama_server()
            else:
                result = mod.find_llama_server()
        self.assertIsNone(result)

    def test_main_accepts_an_explicit_argument_vector(self):
        mod = load_module()
        with mock.patch.object(mod, "cmd_search", return_value=0) as fn:
            rc = mod.main(["search", "--no-rerank", "--llm", "-n", "8", "query"])
        self.assertEqual(rc, 0)
        args = fn.call_args.args[0]
        self.assertEqual(args.query, "query")
        self.assertEqual((args.n, args.llm, args.rerank), (8, True, False))


if __name__ == "__main__":
    unittest.main()
