# Three new qualitative examples

This archive supplies one photograph for each of the notebook's three scene groups. These are newly collected examples for a separate qualitative run, not the original 29-image Indian-road/PPE video study. The accepted results of a fresh Colab run are now supplied in `results.zip`; no reviewed ground truth or accuracy score is supplied.

Use the bundled `scenes.zip` in the notebook's ZIP-upload step. In local Jupyter, you can instead set `SCENES_ZIP='examples/qualitative/scenes.zip'` in the settings cell before running the full comparison. The archive contains the three scene folders and a credits file; there are no duplicate loose JPEGs in this companion folder.

| Scene | Archive member | Place and visible subject | License |
| --- | --- | --- | --- |
| `ppe` | `ppe/himeji-construction-workers.jpg` | Construction workers at Himeji Castle, Japan; this is not an Indian scene. | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0) |
| `road` | `road/jaipur-motorcycle-traffic.jpg` | Varied motorcycle/scooter traffic in Jaipur, India, with occlusion and different head coverings. | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |
| `desi` | `desi/aronda-rickshaw-cow-night.jpg` | An auto-rickshaw and resting cattle in Aronda, India, at night; the nearby shop is not a clearly visible street-food cart. | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |

Two files are unchanged originals. The Aronda image is Wikimedia's documented 1,920-pixel rendition, downloaded unchanged. See [the complete creator/source/license credits](IMAGE_CREDITS.md) and [the source ledger](source-ledger.json) for canonical pages, creator links, retrieved dates, file hashes, dimensions and modification statements. The ledger's `file.archive_file` is relative to the project root, and `file.archive_member` locates the JPEG inside that ZIP.

Keep the full source credit and an accurate change notice beside every derived figure. The Jaipur and Aronda adapted photographs/figures must retain their [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) share-alike terms. Inference preparation, JPEG re-encoding, resizing and actual prediction overlays are modifications; describe the changes made rather than labeling those outputs as unmodified originals.

Archive SHA-256: `3fa29ccdedf7791fc6930280f1c51d1c8cb370eb2fd388872c793c85e0a204dd`.

## Accepted Colab results

[results.zip](results.zip) contains the actual saved outputs for all three inputs: nine successful model/image records and 32 returned boxes. It preserves all 19 original `out/` and `prep/` file payloads byte-for-byte, with an added README, complete per-file credits, portable source ledger and provenance record. Extract the archive to inspect the exact prepared JPEGs, six hosted VLM response files, three local YOLOE response records, original notebook grids, CSV tables and run manifest. The original grids have no embedded credit banner; the ZIP’s README and `IMAGE_CREDITS.md` give a full credit and change notice for each file. Retain those credits and display the relevant one beside a grid when sharing it. Jaipur and Aronda photograph/grid derivatives remain CC BY-SA 4.0.

The verified runtime was Colab’s Tesla T4 (`cuda:0`), Python 3.13.16, Ultralytics 8.4.228, PyTorch 2.14.1+cu130 and OpenCV 4.14.0. YOLOE used the explicit 26l checkpoint, confidence 0.25 and `imgsz=640`; its corrected run synchronized the active CUDA predictor before and after each timed call. API round trip, service-reported inference and local YOLOE prediction time measure different stages on different hardware. They are not an equal-hardware speed comparison.

The public notebook source SHA-256 is `61d26202cea92181752932dad826dade7ddb0accdb1e896b454c21b53e4bb06b`. Its first 23 cells matched the downloaded executed notebook. The private executed notebook and extra diagnostic cell are not included. Only YOLOE was rerun to correct device metadata and synchronization; the six hosted VLM raw responses were retained without repeat API calls, and all 32 returned boxes matched the initial run.

Results ZIP SHA-256: `3dc01879d2776efe2f78fa8aa789b5f39e627e6b66f57c50f91222647ce6c7cc`.
