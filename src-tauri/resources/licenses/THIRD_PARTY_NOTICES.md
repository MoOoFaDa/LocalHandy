# Third-party notices

## TinyASR

TinyASR source code and model files are from [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr), pinned to commit `388ffb2eb7d3ba39d9c6b39272f2d6a47b1dc454`, and are licensed under Apache License 2.0. The license text is included as `TinyASR-LICENSE-APACHE-2.0.txt`. The upstream model card notes training primarily on YODAS v3/ESPnet (CC BY 3.0), with per-source attribution noted in the TinyASR model card.

## Silero VAD

The TinyASR runtime uses the `silero_vad.onnx.gz` model from the pinned [TelegramMessenger/TinyASR model revision](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239). TinyASR identifies Silero VAD as MIT-licensed. The Silero Team's MIT license is included as `Silero-VAD-LICENSE-MIT.txt`.

## Google FLEURS smoke-test audio

The short Persian CI-only test clips come from Google Research's [FLEURS dataset](https://huggingface.co/datasets/google/fleurs), licensed CC BY 4.0. They are downloaded into the GitHub Actions runner's temporary directory and are not included in the application or workflow artifacts. Clip URLs, transcript references, and attribution are documented in `src-tauri/tests/TINYASR_CI_DATA.md`.
