const HOG_SIZE = 96;
const CELL_SIZE = 12;
const CELLS = HOG_SIZE / CELL_SIZE;
const BINS = 9;
const BLOCK_SIZE = 2;
const BLOCKS = CELLS - BLOCK_SIZE + 1;
const HOG_EPSILON = 1e-5;

function portraitHog(gray) {
  const cells = new Float64Array(CELLS * CELLS * BINS);
  for (let y = 0; y < HOG_SIZE; y++) {
    for (let x = 0; x < HOG_SIZE; x++) {
      const i = y * HOG_SIZE + x;
      const dx = x > 0 && x < HOG_SIZE - 1 ? gray[i + 1] - gray[i - 1] : 0;
      const dy = y > 0 && y < HOG_SIZE - 1 ? gray[i + HOG_SIZE] - gray[i - HOG_SIZE] : 0;
      const degrees = Math.atan2(dy, dx) * (180 / Math.PI);
      const bin = Math.floor(((degrees + 180) % 180) / (180 / BINS));
      const cell = Math.floor(y / CELL_SIZE) * CELLS + Math.floor(x / CELL_SIZE);
      cells[cell * BINS + bin] += Math.hypot(dx, dy);
    }
  }
  const vector = [];
  for (let y = 0; y < BLOCKS; y++) {
    for (let x = 0; x < BLOCKS; x++) {
      const block = [];
      for (let row = y; row < y + BLOCK_SIZE; row++) {
        for (let column = x; column < x + BLOCK_SIZE; column++) {
          const index = (row * CELLS + column) * BINS;
          for (const count of cells.subarray(index, index + BINS)) {
            block.push(count / CELL_SIZE ** 2);
          }
        }
      }
      // L2-Hys normalizes the block, clips strong bins, then normalizes it again.
      const norm = Math.hypot(...block, HOG_EPSILON);
      const clipped = block.map((value) => Math.min(value / norm, 0.2));
      const clippedNorm = Math.hypot(...clipped, HOG_EPSILON);
      vector.push(...clipped.map((value) => value / clippedNorm));
    }
  }

  const norm = Math.hypot(...vector);
  return norm > 1e-12 ? vector.map((value) => value / norm) : null;
}

async function isPortraitFile(file) {
  const bytes = new Uint8Array(await file.slice(0, 12).arrayBuffer());
  const ascii = String.fromCharCode(...bytes);
  return bytes[0] === 255 && bytes[1] === 216 && bytes[2] === 255
    || ascii.startsWith("\x89PNG\r\n\x1a\n")
    || (ascii.startsWith("RIFF") && ascii.slice(8, 12) === "WEBP");
}

function setupFaceTester(trace) {
  const find = (id) => document.getElementById("tester-" + id);
  const choose = find("choose");
  const input = find("file");
  const clear = find("clear");
  const compare = find("match");
  const canvas = find("canvas");
  const ctx = canvas.getContext("2d");
  const results = find("results");
  const zoom = find("zoom");
  const offsetX = find("x");
  const offsetY = find("y");
  const scoreCanvas = document.createElement("canvas");
  scoreCanvas.width = scoreCanvas.height = HOG_SIZE;
  const scoreContext = scoreCanvas.getContext("2d", {willReadFrequently: true});
  const maxBytes = 8 * 1024 * 1024;
  const maxPixels = 24_000_000;

  let photo;
  let generation = 0;
  let ranked = false;
  let drag;

  function status(text, error = false) {
    const message = find("error");
    message.hidden = !error;
    message.textContent = error ? text : "";
    find("status").textContent = error ? "" : text;
  }

  if (!ctx || !scoreContext || !window.createImageBitmap) {
    status("This browser could not start the portrait tester.", true);
    return;
  }

  const references = Object.entries(trace.photos).map(([key, row]) => {
    const card = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "tester-reference";
    button.setAttribute("aria-label", "Use " + row.name + " as the query photo");
    const image = document.createElement("img");
    image.src = "demo/" + key + ".jpg";
    image.alt = "";
    image.width = image.height = 240;
    const caption = document.createElement("span");
    caption.className = "tester-reference-name";
    caption.textContent = row.name;
    const score = document.createElement("span");
    score.className = "tester-score";
    const instruction = document.createElement("span");
    instruction.className = "tester-use";
    instruction.textContent = "Use as query";
    button.append(image, caption, score, instruction);
    card.append(button);
    const reference = {key, row, card, button, score, instruction};
    button.addEventListener("click", () => selectExample(reference));
    return reference;
  });

  function resetQuery() {
    generation++;
    photo?.close();
    photo = null;
    drag = null;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    scoreContext.clearRect(0, 0, HOG_SIZE, HOG_SIZE);
    canvas.hidden = true;
    find("example").hidden = true;
    find("example").removeAttribute("src");
    find("placeholder").hidden = false;
    find("crop-controls").hidden = true;
    clear.hidden = true;
    compare.hidden = true;
    choose.textContent = "Choose photo";
    input.value = "";
    renderGallery();
  }

  function renderGallery(vector) {
    ranked = Boolean(vector);
    const active = document.activeElement;
    const ranking = references.map((entry) => {
      const score = vector ? entry.row.vector.reduce((sum, value, i) => sum + vector[i] * value, 0) : 0;
      return {entry, score: Math.min(1, Math.max(0, score))};
    }).sort((a, b) => b.score - a.score);

    ranking.forEach(({entry, score}, index) => {
      entry.card.classList.toggle("tester-best", ranked && index === 0);
      entry.score.hidden = !ranked;
      entry.score.textContent = ranked ? score.toFixed(3) : "";
      entry.instruction.textContent = ranked ? "Use as query" : "Try this portrait";
      results.append(entry.card);
    });
    if (references.some((entry) => active === entry.button)) active.focus({preventScroll: true});
    find("score-note").hidden = !ranked;
  }

  function selectExample(reference) {
    resetQuery();
    const sample = find("example");
    sample.src = "static/portfolio/" + reference.key + "-crop.png";
    sample.alt = "Face crop from " + reference.row.name;
    sample.hidden = false;
    find("placeholder").hidden = true;
    clear.hidden = false;
    choose.textContent = "Choose a different photo";
    renderGallery(reference.row.vector);
    status("This sample appears in the demo gallery, so it matches itself.");
  }

  function cropGeometry() {
    const side = Math.min(photo.width, photo.height) / Number(zoom.value);
    return {
      side, left: (photo.width - side) * Number(offsetX.value) / 100,
      top: (photo.height - side) * Number(offsetY.value) / 100,
    };
  }

  function drawCrop(target, size) {
    const {left, top, side} = cropGeometry();
    target.fillStyle = "#fff";
    target.fillRect(0, 0, size, size);
    target.imageSmoothingQuality = "high";
    target.drawImage(photo, left, top, side, side, 0, 0, size, size);
  }

  function updateCrop() {
    if (!photo) return;
    drawCrop(ctx, canvas.width);
    if (ranked) {
      renderGallery();
      status("Crop adjusted. Compare again to update the scores.");
    }
  }

  async function openPhoto(file) {
    const selection = ++generation;
    try {
      if (!file.size || file.size > maxBytes) throw new Error("Choose a photo under 8 MB.");
      if (!await isPortraitFile(file)) throw new Error("Choose a JPEG, PNG or WebP photo.");
      const image = await createImageBitmap(file);
      if (selection !== generation) {
        image.close();
        return;
      }
      if (image.width * image.height > maxPixels || Math.min(image.width, image.height) < 40) {
        image.close();
        throw new Error("Choose an image at least 40 pixels on each side and under 24 megapixels.");
      }
      photo?.close();
      photo = image;
      drag = null;
      zoom.value = "1";
      offsetX.value = "50";
      offsetY.value = "50";
      find("example").hidden = true;
      find("example").removeAttribute("src");
      find("placeholder").hidden = true;
      find("crop-controls").hidden = false;
      clear.hidden = false;
      compare.hidden = false;
      canvas.hidden = false;
      choose.textContent = "Change photo";
      renderGallery();
      drawCrop(ctx, canvas.width);
      status("Frame the face, then select Compare face.");
      compare.focus({preventScroll: true});
    } catch (error) {
      if (selection !== generation) return;
      status(error instanceof DOMException ? "This photo could not be decoded. Try a different file." : error.message, true);
    }
  }

  function matchPhoto() {
    if (!photo) return;
    drawCrop(scoreContext, HOG_SIZE);
    const pixels = scoreContext.getImageData(0, 0, HOG_SIZE, HOG_SIZE).data;
    const gray = new Uint8Array(HOG_SIZE * HOG_SIZE);
    for (let i = 0; i < gray.length; i++) {
      gray[i] = Math.round(0.299 * pixels[i * 4] + 0.587 * pixels[i * 4 + 1] + 0.114 * pixels[i * 4 + 2]);
    }
    const vector = portraitHog(gray);
    if (!vector) {
      renderGallery();
      status("This crop has too little visible detail. Adjust the crop or choose another photo.", true);
      return;
    }
    renderGallery(vector);
    status("Demo portraits ranked by cosine similarity.");
    const heading = find("gallery-heading");
    heading.focus({preventScroll: true});
    heading.scrollIntoView({block: "nearest"});
  }

  choose.disabled = false;
  choose.addEventListener("click", () => input.click());
  input.addEventListener("change", () => {
    const [file] = input.files;
    input.value = "";
    if (file) openPhoto(file);
  });
  clear.addEventListener("click", () => {
    resetQuery();
    status("Photo cleared. Choose another photo or try a demo portrait.");
    choose.focus();
  });
  compare.addEventListener("click", matchPhoto);
  for (const control of [zoom, offsetX, offsetY]) {
    control.addEventListener("input", updateCrop);
  }

  canvas.addEventListener("pointerdown", (event) => {
    if (!photo || !event.isPrimary || event.button !== 0) return;
    const {side, left, top} = cropGeometry();
    const width = canvas.getBoundingClientRect().width;
    drag = {id: event.pointerId, x: event.clientX, y: event.clientY, side, left, top, width};
    canvas.setPointerCapture(drag.id);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!drag || drag.id !== event.pointerId || !photo) return;
    const {x, y, side, left, top, width} = drag;
    if (photo.width > side) {
      offsetX.value = (left - (event.clientX - x) * side / width) * 100 / (photo.width - side);
    }
    if (photo.height > side) {
      offsetY.value = (top - (event.clientY - y) * side / width) * 100 / (photo.height - side);
    }
    updateCrop();
  });
  canvas.addEventListener("lostpointercapture", () => { drag = null; });

  renderGallery();
  status("Choose a query to compare it against both portraits.");
}
