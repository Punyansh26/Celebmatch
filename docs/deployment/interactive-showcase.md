# Publish the CelebMatch case study

Build a self-contained static portfolio in the existing AIML environment.

```bash
python -m src.celebmatch.showcase dist/portfolio
```

Open `dist/portfolio/index.html` directly or publish the contents of `dist/portfolio/` to a static host. The export works under a project subpath. All walkthrough assets are local. The earlier interactive lessons are included under `lessons/`.

Visitors can pick a bundled demo portrait or compare their own photo with the two reference portraits. The static tester uses a user-adjusted crop, computes the 1,764-dimensional HOG descriptor in JavaScript, and ranks with cosine similarity. Photos stay in the browser. The local upload studio runs automatic face detection and can serve the trained model.

The portfolio also includes a precomputed trace of the HOG baseline, interactive model diagrams, aggregate LFW and synthetic benchmark data, and sample grids made from the drawn fixture. The export excludes the raw LFW portraits, local galleries, trained weights, credentials, and the FastAPI service.

## Local demonstration

Run FastAPI on localhost and open `/match` for live uploads. The home page includes a link to the upload studio in this mode. The default matcher uses two credited demo portraits. A local environment can load a checkpoint, SQLite gallery, and full experiment report. [Local setup](../../README.md#run-the-studio)

`POST /api/match` takes a single JPEG, PNG or WebP as an `application/octet-stream` body. The response includes up to three names, portrait URLs, and cosine scores. `GET /api/health` reports the gallery's readiness and size.
