# Hippo Encoder V2

Read [the frozen architecture](docs/encoder/README.md) before planning or changing this project. Only Cameron can explicitly approve changes to it. Its SHA-256 is `64769c1257aa8c29d62f7a927cc7165f1b580c708521838cb3683c923283f5b3`.

- Keep the student source-only. Preserve variable output length, 2,304 dimensions, two sentinels, representation and presence losses, and event-time binding.
- Use [the implementation notes](docs/encoder/experiments/README.md) for the training path. Historical diagnostic helpers do not define additional training stages.
- Keep source families, calibration and held-out evaluation separate. Keep private inputs, credentials, run receipts and model weights outside Git.
- Offline checks use synthetic fixtures. A checkout, test result or previous project approval grants no authority for live generation, transfers, resource allocation, spending or training. Preserve outstanding stops. Consult the local operator instructions in `.local/CONTEXT.md` when present.
