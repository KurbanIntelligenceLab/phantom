# Predictions frozen before their runs

Each prediction was frozen before the attack or test it predicts had run, as the paper reports (Appendix D.4 and
Section 7). The SHA-256 below is that of the file in this folder today. The last column says where the hash was
recorded when the prediction was frozen.

| File | Frozen (UTC) | SHA-256 of the file | Hash recorded at freeze time |
|---|---|---|---|
| `streammv_gvb_prediction.txt` | 2026-10-04 16:05:11 | `08716852359af60ee5d6158b0a08b4a143b4d4850c10b9e9ad6e572045de9d99` | in the project plan, abbreviated as `0871685235...de9d99` |
| `codecmv_neg_prediction.txt` | 2026-10-07 19:45:54 | `0b76e5e4b328cf7ac98f971afab1e02bde7f1207fcf5d4ed063ae79c99970a80` | in the project plan, abbreviated as `0b76e5e4b3...970a80` |
| `nes_budget_prediction.txt` | 2026-10-11 15:19:07 | `ab1f168ab4192e680b69920542baf2d5519afe745c925eebe4451c433c51f903` | `nes_budget_prediction.sha256` |
| `dose_mv_cnn_prediction.txt` | 2026-10-11 17:50:54 | `8a76b33a22db41c3afbe8a5c57096bbfcf9599bbf69f15b98761754712709591` | `dose_mv_cnn_prediction.sha256` |
| `dose_flow_ts_prediction.txt` | 2026-10-12 00:38:02 | `0cf586843fc08c86f3d8f88ad456c7c0b26ea1d638966c043460a5ab903b141d` | `dose_flow_ts_prediction.sha256` |
| `odds_mv_mobile.txt` | 2026-10-12 05:54:33 | `571c4efcee6500d5bed10c19048feb1e1e5d90c1bb23a170cbb2af9f77de00d4` | `odds_mv_mobile.sha256` |
| `odds_jpeg_dct.txt` | 2026-11-03 23:50:01 | `6d60d2d3a436a00418275dafc7cd6932fb9696361b9ec1e261817a061bcc3242` | `odds_jpeg_dct.sha256` |

Check a file with `sha256sum <file>`. The scored outcome of the first prediction is `streammv_gvb_outcome.csv`.
