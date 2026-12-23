# Security

Report a problem privately through **Security → Report a vulnerability** on this repository.

- Weights are stored as safetensors and settings as JSON. Neither runs code when loaded, and `torch.load` is not used.
- The training text is downloaded at a pinned commit and checked against SHA-256 before use.
- `nawah write` runs locally and opens no network connection.
- Prompts cannot produce the document separator token, so text cannot fake a document boundary.

The model writes fluent text without knowing whether it is true. Do not connect its output to anything that acts on it.
