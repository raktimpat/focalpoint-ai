# FocalPoint AI

Image segmentation and background removal for ad images, plus vertical video conversion.

- **Segmentation:** pretrained DeepLabv3-ResNet101 (PyTorch / TorchVision)
- **Mask refinement:** OpenCV morphology, connected components, and feathering
- **Video:** ffmpeg, 9:16 output at 1080×1920
- **UI:** Streamlit

## Screenshots

**Background removal:** upload an image, adjust the options on the left, and compare the original with the result.

![Background removal tab](docs/screenshots/background-tab.png)

**Vertical video:** upload any video, pick a framing mode, and convert it to 9:16.

![Vertical video tab before upload](docs/screenshots/video-tab.png)

![Vertical video tab with a converted preview](docs/screenshots/video-tab-result.png)

The background screenshot uses a placeholder mask, not DeepLab output. The video screenshots show real ffmpeg output.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
streamlit run app.py
```

Or with Docker:

```bash
docker build -t focalpoint-ai .
docker run -p 8501:8501 focalpoint-ai
```

## Run the tests

```bash
pytest -q                     # needs ffmpeg on PATH for the end-to-end video test
ruff check .
```

## CI/CD (GitHub Actions, no hosting)

- **CI** (`.github/workflows/ci.yml`): runs on every push to `main` and every PR. It lints with ruff, runs pytest, and builds the Docker image.
- **Release check** (`.github/workflows/release.yml`): runs on version tags such as `v1.0.0`. It builds the image and smoke-tests `/_stcore/health`. Nothing is published or deployed.

To run a release check manually, use the workflow's "Run workflow" button in the Actions tab.

## Results

Add measured numbers here, such as segmentation IoU on your validation set and throughput before and after the pipeline. Don't publish figures you haven't measured.
