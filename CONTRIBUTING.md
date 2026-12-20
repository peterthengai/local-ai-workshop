# Contributing

Keep the Python runtime dependency-free. Put model weights, private data, traces and timing reports outside this checkout. Use fictional, minimal examples for tests. Keep the default file allowlist narrow and inspect staged changes before each commit.

Run `python -m unittest discover -v` from the root. Tests use synthetic data, temporary directories and a mocked download. The download test requires a filesystem that supports hard links. The optional style checks are `ruff check .` and `ruff format --check .`.

When reporting an issue, include the command with placeholder paths, the Python and server versions, the backend family, a synthetic input and the expected behavior. Remove credentials, private paths, account details, hardware identifiers and private records. Do not attach full runtime logs. For scoring changes, version the rubric and keep comparisons on the same fixtures.

Contributions are licensed under Apache 2.0.
