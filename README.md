# Local AI Workshop

A Python toolkit for running local GGUF models, finding evidence in small documents and comparing models on the same six requests. The command line runs from a checkout with Python 3.10+ and the standard library. Inference uses a separately installed llama.cpp server.

**Try it without a model.** From the repository root, run

```sh
python -m local_ai_workshop doctor
python -m local_ai_workshop search --records examples/passages.jsonl "PX-72 delivered"
python -m unittest discover -v
```

The first passage concerns PX-72. The delivery notice concerns PX-720. The search result marks the competing reference. All examples and tests use synthetic inputs.

## Run a model

Use a trusted native [llama.cpp](https://github.com/ggml-org/llama.cpp) build and a compatible GGUF file. In these examples, substitute paths for the executable, weights and any companion files. On Windows the executable is typically named `llama-server.exe`. Run directly from the checkout or install the command with `python -m pip install .` and use `local-ai-workshop`. Installation may retrieve build tools.

```sh
python -m local_ai_workshop doctor --server ./llama-server
python -m local_ai_workshop ask --server ./llama-server --model ./model.gguf "What is a checksum?"
python -m local_ai_workshop session --server ./llama-server --model ./model.gguf --device Vulkan0
```

CPU is the default. Choose a device reported by the server. The GPU profile requests full offload. Start with a smaller quantization if it does not fit. Doctor reports resources, not guaranteed model fit. The session accepts one independent prompt per line and exits on a blank line. Model weights stay loaded and repeated prefixes may be reused. Each request starts without chat history. For a single question, omit the prompt from `ask` to read standard input and avoid shell history.

The launcher targets recent llama.cpp builds with `--offline`, `--no-agent`, `--no-ui-mcp-proxy`, `--no-slots` and environment-based API key support. The runner was exercised with build b13409 on Windows. Other builds and operating systems may require testing. Inspect your server's help if startup fails. The default context is 4096 tokens and the startup timeout is 360 seconds. Use `--context`, `--threads` and `--timeout` to adjust them per command.

## Compare inference settings

```sh
python -m local_ai_workshop bench --server ./llama-server --model ./model.gguf --repeat 2
python -m local_ai_workshop bench --server ./llama-server --model ./model.gguf --repeat 2 --no-cache
python -m local_ai_workshop bench --server ./llama-server --model ./model.gguf --device Vulkan0 --spec dspark --draft ./draft.gguf --depth 3
```

Use a draft trained for the exact target and supported by your runtime. The experimental options request DSpark or DFlash2 (`--spec dflash2`). A successful launch alone cannot establish draft acceptance or acceleration. See [the evaluation guide](EVALUATION.md) for scoring, cache comparisons and interpretation.

## Retrieve, ask and transcribe

Passages are UTF-8 JSON Lines with one unique `source` label and a `body` string per line. Split long documents ahead of time. The limits are 2,000 passages, 8,192 characters per passage and 4 MiB per file.

```sh
python -m local_ai_workshop search --records examples/passages.jsonl --server ./llama-server --model ./embedding.gguf --query-prefix "search_query: " --document-prefix "search_document: " "parcel delivery"
python -m local_ai_workshop ask --records examples/passages.jsonl --server ./llama-server --model ./model.gguf "Has PX-72 arrived?"
python -m local_ai_workshop ocr --server ./llama-server --model ./ocr.gguf --projector ./mmproj.gguf ./label.png
```

Search uses lexical ranking alone unless you supply an embedding model. Hybrid mode combines lexical and cosine ranks, with exact mixed letter-number references prioritized. Choose pooling and prefixes appropriate to your embedding model. It encodes passages in memory on every invocation. Ask uses lexical retrieval and supplies up to five whole passages. Adjust `--budget` for the compact JSON character limit. The model's token context is a separate limit. OCR uses a GLM-OCR style transcription prompt and a matching projector. PNG and JPEG files up to 8 MiB are accepted. Treat generated text and transcriptions as unverified.

## Optional structured verification

With a trusted, separate Agent Workshop checkout that provides `check-answer` (0.22 or newer), pass the operator's rules and a separate candidate. This example works in PowerShell and POSIX shells.

```sh
cat examples/answer.json | python -m local_ai_workshop check --workshop ../agent-workshop/aw.py examples/rules.json
```

The net amount is correct. The delivery status is unknown. Expect exit 4 for this example. The command preserves the verifier's status, including 0 for verified claims, 3 for a mismatch and 1 for invalid input. Never let model output choose a program, policy or evidence. No shared assistant database is needed.

## Model files and privacy

Keep weights and data outside the checkout. Follow model licenses and obtain a trusted SHA-256 digest independently. The following examples use placeholders.

```sh
python -m local_ai_workshop verify ./model.gguf --sha256 PUBLISHED_DIGEST
python -m local_ai_workshop fetch ./new-model.gguf --url https://example.invalid/model.gguf --sha256 PUBLISHED_DIGEST --max-gib 8
```

Only `fetch` initiates a remote download in the toolkit. Use a public HTTPS URL without credentials or signed query parameters. It checks the size limit, GGUF header and digest before publishing a new file. The destination folder must exist and support hard links. Existing files are never overwritten. Model shards and authenticated downloads are outside this command's scope.

Inference launches a temporary loopback server with an ephemeral key and checks that unauthenticated requests are rejected. It shuts down the child on normal exit and handled errors. These protections assume a trusted executable, model, machine and local user account. This is not process isolation. Commands print results to standard output. Terminal history, external programs and redirected output can retain data. The toolkit has no telemetry, background service or automatic transcript storage.

## License

[Apache License 2.0](LICENSE) covers this repository. Runtime binaries, weights, datasets and Agent Workshop are distributed separately.
