# M1 Avian / Chicken Real-Video Provenance

All clips in this directory were downloaded from Wikimedia Commons on 2026-12-22, transcoded locally to `<= 640px @ 15 FPS` (`mp4v`), and are **strictly held out from training** (evaluation only). Exact SHA-256 hashes, dimensions, frame counts, and URLs are stored in `manifest.json`.

| File | Category | Frames | License | Source |
|---|---|---:|---|---|
| `real_rooster_clear.mp4` | Clean side-view walking rooster | 42 | CC BY-SA 4.0 | Wikimedia Commons: `A_Rooster.webm` |
| `real_chicken_kanagawa_2025.mp4` | White silkie chicken walking, wing-ruffling (f45), turning + background hen pecking (f67) | 90 | CC BY 4.0 | Wikimedia Commons: `Gallus_gallus_domesticus_-_Kanagawa_2025_2_15.webm` |
| `real_rooster_walking.mp4` | Front rooster standing/walking in foliage | 75 | CC BY-SA 4.0 | Wikimedia Commons: `Rooster_in_viet_nam_walking_nervously..mpg` |
| `real_hen_and_chicks.mp4` | White hen foraging with chicks *(mild title text on early frames)* | 75 | CC BY-SA 4.0 | Wikimedia Commons: `Native_Hen_and_Chicks.webm` |
| `real_cock_and_hens_yard.mp4` | Rooster walking sideways & turning (multi-bird yard) | 75 | CC BY-SA 4.0 | Wikimedia Commons: `Short_video_of_native_cock_and_hens.webm` |
| `real_bird_flapping_plos.mp4` | Flapping-before-flight X-ray side view | 75 | CC BY 4.0 | Wikimedia Commons / PLOS ONE `pone.0153446.s002` |
| `real_hawk_hovering.mp4` | Hovering flight, full wingspan | 75 | CC BY-SA 3.0 | Wikimedia Commons: `Hawk_hovers.ogv` |

Additional repo clip: `../real_avian_kite.mp4` (`CC BY-SA 2.0`).

### Removed Broken / Raw Files (2026-12-22 cleanup)
- `real_chicken_walking_plos.mp4` (257 B, 0 frames) — removed
- `real_bird_flapping_s003.mp4` (257 B, 0 frames) — removed
- `real_chicken_walking_plos_raw.ogv` (raw intermediate download) — removed
- `real_albatross_flapping.mp4` (1 valid frame) & `real_albatross_flapping_raw.webm` — removed

**Privacy & Commercial Note:** `CC BY-SA` media requires ShareAlike attribution if redistributed. These clips are strictly for evaluation/review evidence and are **not** bundled into the customer Python wheel. Partner-supplied private videos must **never** be committed to this repository.
