# TinyASR CI smoke-test data and attribution

The manually triggered `LocalHandy Windows x64` workflow downloads all test assets at run time into the runner's temporary directory. It does not commit, cache, or upload the FLEURS audio.

## TinyASR

- Source: [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr)
- Pinned source commit: `388ffb2eb7d3ba39d9c6b39272f2d6a47b1dc454`
- Pinned model repository revision: [`0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239)
- Downloaded model files: `models/en-fa.tzf.gz`, `models/fa.tzf.gz`, and `models/silero_vad.onnx.gz` from that revision. The CI asset script verifies their SHA-256 hashes before use.
- License: Apache-2.0 for TinyASR and its model files; Silero VAD is MIT.

## Persian speech samples

Attribution: Google Research, **FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech**, CC BY 4.0. Please cite Conneau et al. (2022), [arXiv:2205.12446](https://arxiv.org/abs/2205.12446).

- Dataset card/license: [google/fleurs on Hugging Face](https://huggingface.co/datasets/google/fleurs), `CC-BY-4.0`.
- Pinned dataset revision: [`70bb2e84b976b7e960aa89f1c648e09c59f894dd`](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd).
- Exact audio archive URL (streamed by CI): <https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/fa_ir/audio/dev.tar.gz>
- Exact transcript metadata URL: <https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/fa_ir/dev.tsv>

The smoke test extracts only these two 6.48-second `fa_ir` dev utterances from the archive and feeds one to each model:

| WAV member | FLEURS sentence ID | Reference transcript (`raw_transcription`) | Used with |
| --- | ---: | --- | --- |
| `10686253278685371444.wav` | 1652 | دین اصلی مردم مولداوی مسیحیت ارتدکس است | `en-fa.tzf.gz` |
| `5358906310696567170.wav` | 1577 | برایم معنی نداشت مسلماً عادلانه نبود | `fa.tzf.gz` |

FLEURS text is normalized for Persian/Arabic letter variants, joiners, diacritics, digits, and punctuation before word-error-rate comparison. The smoke-test threshold is 0.50 WER; both the reference and TinyASR output are printed in the Actions log.
