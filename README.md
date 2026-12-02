# rag-search

Local vector search over Markdown and text notes. The CLI uses Ollama for
embeddings and optional answers, plus llama.cpp's reranker endpoint when
available. Nothing is sent to a hosted model by the tool itself.

```console
rag-search index                    # rebuild the SQLite/vector index
rag-search search "query"           # cosine search plus optional reranking
rag-search search --llm "query"     # answer over the retrieved chunks
rag-search search -n 8 "query"      # return more hits
rag-search status                   # index and endpoint state
rag-search reranker start|status|stop
```

The index lives at `~/.local/share/rag-notes/index.sqlite`. Markdown chunking
preserves headings and code fences, and stored vectors are normalized float32
values. Tests cover the CLI, chunking, vector/SQLite behavior and reranker
process management with no live model or GPU.

## Configuration

| Variable | Default |
| --- | --- |
| `RAG_OLLAMA_URL` | `http://127.0.0.1:11434` |
| `RAG_EMBED_MODEL` | `qwen3-embedding` |
| `RAG_NOTES_DIR` | `~/notes` |
| `RAG_INDEX_DIR` | `~/.local/share/rag-notes` |
| `RAG_LLM_MODEL` | `qwen3:8b` |
| `RAG_RERANK_MODEL` | `~/.local/share/rag-notes/models/bge-reranker-v2-m3-Q4_K_M.gguf` |
| `RAG_RERANK_PORT` | `8013` |
| `RAG_LLAMA_SERVER` | Explicit `llama-server` path; otherwise search `PATH` |

The generic configuration never scans `/nix/store` for a random llama.cpp
build. A host with a managed model and service should provide
`RAG_RERANK_MODEL` and `RAG_RERANK_PORT` explicitly.

## Build and test

```bash
nix build .#default
nix flake check -L
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
```

The package wrapper uses an absolute Python interpreter, so the installed
command does not need `python3` on `PATH`. It deliberately leaves the caller's
`PATH` otherwise unchanged for `llama-server` discovery.

## Host integration

The host imports the package through its own package set:

```nix
rag-search = final.callPackage (inputs.rag-search + "/package.nix") { };
```

It then links `lib.getExe pkgs.neg.rag-search "rag-search"` as
`~/.local/bin/rag-search`. Host units and model/service options stay in the
host configuration; the standalone repository owns only the CLI and tests.
