# Milestone 1 Benchmark Input Clips — Asset Provenance & Rights

All three MP4 clips in `data/benchmarks/` are trimmed and downscaled to 640 px width from **rights-cleared Creative Commons Attribution (CC BY)** real-human source videos hosted on Wikimedia Commons. Machine-readable metadata and SHA-256 checksums are stored in [`manifest.json`](manifest.json).

| Clip File | Category | Resolution / FPS / Length | Source File (Wikimedia Commons) | Author / Attribution | License | SHA-256 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`clip1_clear_walk.mp4`** | Clear Walk | 640×426 @ 29.97 FPS, 135f (4.50s), trimmed frames `1140..1275` | [File:A-novel-walking-speed-estimation-scheme-and-its-application-to-treadmill-control-for-gait-1743-0003-9-62-S1.ogv](https://commons.wikimedia.org/wiki/File%3AA-novel-walking-speed-estimation-scheme-and-its-application-to-treadmill-control-for-gait-1743-0003-9-62-S1.ogv) | Yoon J, Park H, Damiano D (2012), *Journal of NeuroEngineering and Rehabilitation*, DOI: `10.1186/1743-0003-9-62` (PMC3546912) | [**CC BY 2.0**](https://creativecommons.org/licenses/by/2.0) | `c14a5481299727394d43e407a1eac6f9058bac345c2bd49fa4ac602ccd459593` |
| **`clip2_dynamic_turns.mp4`** | Turns / Dynamic Movement | 640×360 @ 29.97 FPS, 150f (5.00s), frames `0..150` | [File:Boryana Kaleyn 2024 Sofia World Cup turns.webm](https://commons.wikimedia.org/wiki/File%3ABoryana_Kaleyn_2024_Sofia_World_Cup_turns.webm) | FloweringDagwood (Wikimedia Commons, Own work) | [**CC BY 4.0**](https://creativecommons.org/licenses/by/4.0) | `4e8771ce33ea89952bb316e233cd61c44165239a069952cdb296f53b54301f98` |
| **`clip3_fast_occlusion.mp4`** | Fast Motion / Partial Occlusion | 640×360 @ 29.97 FPS, 165f (5.51s), frames `0..165` | [File:Elzhana Taniyeva 2024 Sofia World Cup clubs handling.webm](https://commons.wikimedia.org/wiki/File%3AElzhana_Taniyeva_2024_Sofia_World_Cup_clubs_handling.webm) | FloweringDagwood (Wikimedia Commons, Own work) | [**CC BY 4.0**](https://creativecommons.org/licenses/by/4.0) | `b3d7d827e85f27fece5b4a869962cac0b8a2e7bccc3cc02acde7b1529ce1ec24` |

## Modifications Made Under License Terms
- Trimmed to 4.5–5.5 second segments, resized to 640 px horizontal width, and transcoded to `.mp4` (`mp4v`) via OpenCV for reproducible local CI execution.
- Original authors, source URLs, and license URLs are preserved in both this file and `data/benchmarks/manifest.json`.
- Pose estimation uses MediaPipe BlazePose ONNX (`data/models/pose_estimation_mediapipe_2023mar.onnx`, **Apache 2.0**, SHA-256 `9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f`).
