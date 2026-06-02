# Fireseed

Fireseed is an open-source prototype for early wildfire risk detection. It
combines low-cost environmental sensor telemetry, optional camera-based smoke
detection, and a plume simulation for exploring sensor placement.

The project began as a public-interest student project. This repository shares
the reproducible software components so that researchers, students, and local
communities can inspect, adapt, and improve the approach.

![Fireseed simulation dashboard](docs/simulation-dashboard.png)

## What is included

- `backend/main.py`: FastAPI telemetry endpoint with a credential-free demo
  mode, optional Google Sheets ingestion, and optional Keras inference.
- `backend/yolo_mjpeg_fastapi.py`: optional YOLO camera stream for visual smoke
  detection.
- `simulation/fireseed_plume.py`: FiPy-based 2D advection-diffusion simulator
  for plume propagation and sensor detection-time analysis.

## Quick start

Create a virtual environment and install the lightweight telemetry API:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements-api.txt
uvicorn backend.main:app --reload --port 8000
```

The API works immediately with demo telemetry:

```bash
curl http://localhost:8000/api/telemetry/health
curl http://localhost:8000/api/telemetry/latest
```

Run a small headless CFD simulation:

```bash
pip install -r simulation/requirements.txt
python simulation/fireseed_plume.py \
  --Nx 40 --Ny 40 --T_end 30 --live false --outdir out/demo
```

## Connect real telemetry

Google Sheets ingestion is optional. Create your own service-account key
outside this repository and set:

```bash
export GS_CREDS_FILE="/absolute/path/to/your-service-account.json"
export GS_SHEET_NAME="your-sheet-name"
export GS_WORKSHEET_NAME="Sheet1"
```

Never commit credentials, sensor deployment coordinates, or private field data.

## Research status

Fireseed is an experimental prototype, not a certified emergency alerting
system. The current simulation uses tunable assumptions and arbitrary
concentration units. Real deployments require calibrated sensors, field
validation, resilient networking, and integration with responsible
authorities.

## Roadmap

- Add synthetic telemetry fixtures and API tests.
- Document sensor calibration and reproducible field-test procedures.
- Compare sensor placement strategies across wind scenarios.
- Add privacy-safe sample data and a lightweight dashboard.
- Package optional computer-vision inference separately from the core API.

## Contributing

Issues, reproducible bug reports, documentation improvements, and pull requests
are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Released under the [MIT License](LICENSE).
