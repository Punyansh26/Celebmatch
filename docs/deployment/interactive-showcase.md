[CelebMatch](../README.md) · [Section index](README.md)

# From notebook output to a small public demo

**Proposed release sequence**

1. **Static case study.** Export the educational site with `python -m src.celebmatch.showcase`. It includes the [training curves](../assets/baseline.svg), a parameter calculator, a synthetic filter, and a ranking demonstration. Serve the contents of `dist/` with any static host. [Build and preview](../../README.md#build-the-portfolio-site)
2. **Local CPU prototype.** Run the upload page at `/match` and the matcher in one local FastAPI process. Use the demo portraits or load your own index at startup. [Local setup](../../README.md#run-locally)
3. **Optional hosted demo.** Package one service only after latency, image permissions and privacy behavior are checked. A small [FastAPI container](https://fastapi.tiangolo.com/deployment/docker/) is one candidate. No deployment is required to demonstrate the lessons.

`POST /api/match` accepts a single photo as an `application/octet-stream` request body. It returns up to three names, reference thumbnail URLs, and cosine scores. `GET /api/health` returns gallery readiness and size after startup. The app bounds the request body and decoded pixels, verifies the image format, and handles uploads in memory.

Track only aggregate latency and failure counts. If the live service is unavailable, keep the static learning material accessible. [Visitor journey](../plan/website-vision.md)
