[CelebMatch](../README.md) · [Section index](README.md)

# From notebook output to a small public demo

**Proposed release sequence**

1. **Static case study.** Publish the [training curves](../assets/baseline.svg), a parameter calculator and synthetic filter examples. These work without user input or model hosting.
2. **Local CPU prototype.** Pair a small page with one local Python process. Load a versioned, reviewed index and encoder once. Test invalid input, multiple faces, an empty gallery and repeated photos before inviting reviewers.
3. **Optional hosted demo.** Package one service only after latency, image permissions and privacy behavior are checked. A small [FastAPI container](https://fastapi.tiangolo.com/deployment/docker/) is one candidate. No deployment is required to demonstrate the lessons.

A future `POST /match` could accept one photo and return up to three display names, approved reference IDs and cosine scores. A future `GET /health` should report readiness only after the encoder and compatible gallery are loaded. These routes do not currently exist.

Use size and decoded-pixel limits, validate the actual image, restrict formats and clear temporary data on success and error. [FastAPI uploads](https://fastapi.tiangolo.com/tutorial/request-files/) can spool to disk. Verify cleanup before making any retention promise. Follow [OWASP upload guidance](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html).

Track only aggregate latency and failure counts. If the live service is unavailable, keep the static learning material accessible. [Visitor journey](../plan/website-vision.md)
