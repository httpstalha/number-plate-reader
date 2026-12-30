# number-plate-reader

[![CI](https://github.com/httpstalha/number-plate-reader/actions/workflows/ci.yml/badge.svg)](https://github.com/httpstalha/number-plate-reader/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Offline computer-vision number plate reader for parking and security gates in Pakistan** — reads plates like `LEA-1234` and `ICT-456`, checks them against allow/block lists, and keeps the vehicle entry/exit log, without any cloud service.

Housing societies, plazas and campuses still note vehicle plates in a paper register at the gate: slow, error-prone, and useless when someone asks "ye gaari kab andar aayi thi?" This project replaces that register with a small system that runs fully offline on one laptop. The vision pipeline is written from scratch with **numpy + Pillow only — no OpenCV, no Tesseract, no heavy ML models** — so it is easy to audit, teach and deploy.

## How it works

1. **Synthetic plate generator** — plates are rendered with Pillow in Pakistani formats (`LLL-DDDD`, `LL-DDDD`, `LLL-DDD`, `LL-DDD`) and optionally degraded with seeded noise, rotation, blur, brightness/contrast shifts and cluttered gate backgrounds. No real photos, no external data, fully deterministic per seed.
2. **Hand-written preprocessing** — grayscale conversion, Otsu thresholding (implemented from the histogram), morphological erosion/dilation/opening/closing, and run-length union-find connected-components labelling.
3. **Plate detection + character segmentation** — the plate is located as the largest bright plate-shaped region; characters are segmented by connected-component bounding boxes, the hyphen is recognised by its flat shape, and border/screw-dot/noise components are filtered by size.
4. **Template-matching OCR** — A–Z / 0–9 templates (bold + regular) are rendered in the same font family, normalised to a fixed size, and matched by combined IoU + correlation, giving per-character confidence and top-k candidates.
5. **Format-aware correction** — classic confusions (O/0, I/1, B/8, S/5) are resolved using the letters-block + digits-block structure: a `B`-shaped glyph in the digits block becomes `8`, a `0` in the letters block becomes `O`.
6. **Parsing + Roman Urdu summary** — validated plates get an illustrative registration-city hint from the prefix (LEA → Lahore, ICT → Islamabad, …) and a guard-friendly summary: *"Gaari ki plate LEA-1234 parhi gayi, registration shehar Lahore lagta hai…"*
7. **Gate log** — entry/exit records, already-inside protection, overstay detection, allowlist/blocklist decisions with Roman Urdu messages, CSV import/export with row-level errors, and analytics (entries per hour, peak hour, average stay, most frequent plates).

## Honest evaluation

`python eval/run_eval.py` generates a seeded synthetic set and reads it back:

```text
clean plates: exact-match 40/40 (100.0%), character accuracy 240/240 (100.0%)
augmented plates (noise/rotation/blur/light): exact-match 59/60 (98.3%), character accuracy 352/359 (98.1%)
cluttered gate scenes: exact-match 37/40 (92.5%), character accuracy 225/234 (96.2%)
Overall: exact-match 136/140 (97.1%), character accuracy 817/833 (98.1%)
```

These numbers are **synthetic only** — generated plates in the same font family. They are a regression guard for the pipeline, not a claim about real camera photos; real-world accuracy would need a labelled real dataset and likely a trained detector/OCR model.

## Quickstart

```bash
git clone https://github.com/httpstalha/number-plate-reader.git
cd number-plate-reader
pip install -r requirements.txt
pip install -e .

# Run the test suite, the synthetic evaluation and the data check
python -m pytest -q
python eval/run_eval.py
python scripts/check_data.py
```

### CLI

```bash
number-plate-reader demo --seed 7            # generate a synthetic plate, read it back
number-plate-reader generate --plate LEA-1234 --out plate.png
number-plate-reader read plate.png --verbose # per-character confidence + top-k
number-plate-reader parse LEA-1234
number-plate-reader log                      # sample gate log analytics
```

### API

```bash
uvicorn number_plate_reader.api:app --reload
# open http://127.0.0.1:8000/docs
```

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Service and gate-log status |
| POST | `/parse` | Parse/validate plate text, city hint, Roman Urdu summary |
| POST | `/generate` | Generate a synthetic plate image (base64 PNG) |
| POST | `/read` | Read a plate from a base64 PNG image |
| GET | `/entries?inside_only=true` | Entry/exit records |
| POST | `/entries` | Record a vehicle entry (allow/block decision) |
| POST | `/exits` | Record a vehicle exit, returns stay minutes |
| GET | `/check/{plate}` | Allowlist/blocklist/guest decision |
| POST | `/allowlist` · `/blocklist` | Manage the lists |
| GET | `/analytics` · `/overstays` | Gate analytics and overstaying vehicles |

### Dashboard

```bash
streamlit run app.py
```

### Docker

```bash
docker compose up --build
# API on :8000, dashboard on :8501
```

## Example output

```text
$ number-plate-reader demo --seed 7
Asli plate (synthetic): EMU-018
Parhi gayi plate:       EMU-018  (confidence 91%)
Gaari ki plate EMU-018 parhi gayi. Harf EMU aur number 018 hain.

$ number-plate-reader log
Gate log (sample data)
Total entries: 9  andar gaariyan: 4  overstay: 1
Average stay: 108 minute  peak entry hour: 7:00
  LEA-1234: 3 dafa aayi
  OVERSTAY BWP-2211 — 04:30 se andar hai
```

## Project structure

```text
number-plate-reader/
├── app.py                          # Streamlit dashboard (guarded imports)
├── data/                           # sample_entries/allowlist/blocklist/prefixes CSVs
├── eval/run_eval.py                # seeded synthetic accuracy evaluation
├── scripts/check_data.py           # validates the bundled sample CSVs
├── src/number_plate_reader/
│   ├── generator.py                # synthetic plate rendering + augmentation
│   ├── preprocess.py               # grayscale, Otsu, morphology, connected components
│   ├── ocr.py                      # plate detection, segmentation, template OCR
│   ├── parsing.py                  # formats, prefix cities, confusion correction
│   ├── gate.py                     # entry/exit log, lists, overstay, analytics, CSV
│   ├── sample.py                   # seeded synthetic demo gate log
│   ├── schemas.py                  # Pydantic API schemas
│   ├── api.py                      # FastAPI app (in-memory seeded store)
│   └── cli.py                      # offline CLI (generate/read/parse/log/demo)
└── tests/                          # pytest suite (preprocess, OCR, parsing, gate, API/CLI)
```

## Notes and limitations

- The prefix → city table is illustrative; real registration series change over time and vary by excise office.
- Template matching assumes a clean sans-serif plate font similar to the rendered templates; heavily stylised, damaged or Urdu-script plates are out of scope.
- All bundled data is synthetic — invented plates, names and times; no real vehicle or owner records.

## Author

Muhammad Talha Mazhar — [GitHub](https://github.com/httpstalha)

## License

MIT — see [LICENSE](LICENSE).
