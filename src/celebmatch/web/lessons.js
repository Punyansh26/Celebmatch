const pixelControl = document.querySelector("#pixel-control");
const comparison = document.querySelector("#comparison-images");
const frames = [...comparison.querySelectorAll(".photo-frame")];

async function preparePixelView() {
  await Promise.all(frames.map(async (frame) => {
    const image = frame.querySelector("img");
    const canvas = frame.querySelector("canvas");
    await image.decode();
    const context = canvas.getContext("2d");
    if (!context) throw new Error("Canvas is unavailable");
    context.imageSmoothingQuality = "high";
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
  }));
  pixelControl.hidden = false;
}

preparePixelView().catch(() => {
  pixelControl.hidden = true;
});

pixelControl.addEventListener("click", () => {
  const enabled = comparison.classList.toggle("is-pixelated");
  pixelControl.setAttribute("aria-pressed", String(enabled));
});

const countFormat = new Intl.NumberFormat("en-US");
const patchCells = Array.from(document.querySelectorAll("#pixel-patch td"));
const edgeEquation = document.querySelector("#edge-equation");
const edgeActivation = document.querySelector("#edge-activation");

for (const control of document.querySelectorAll('[name="edge"]')) {
  control.addEventListener("change", () => {
    const row = control.value === "left" ? [3, 1, 0] : [0, 1, 3];
    const response = 3 * (row[2] - row[0]);
    patchCells.forEach((cell, index) => {
      const level = row[index % 3];
      cell.textContent = level;
      cell.dataset.level = level;
    });
    edgeEquation.textContent = `3 × (${row[0]} × −1 + 1 × 0 + ${row[2]} × 1) = ${String(response).replace("-", "−")}`;
    edgeActivation.textContent = Math.max(0, response);
  });
}

const headExplanation = document.querySelector("#head-explanation");
const headEquation = document.querySelector("#head-equation");
const headTotal = document.querySelector("#head-total");
const otherLayerWeights = 136205;

for (const control of document.querySelectorAll('[name="head"]')) {
  control.addEventListener("change", () => {
    const flatten = control.value === "flatten";
    const inputs = flatten ? 26 * 26 * 128 : 128;
    const dense = (inputs + 1) * 128;
    headExplanation.textContent = flatten
      ? "Flatten passes all 86,528 values to the dense layer and preserves their positions. Flatten itself adds zero weights."
      : "Global average pooling reduces each feature map to one number. Each of the 128 averages summarizes a channel and drops the positions of its activations.";
    headEquation.textContent = `(${countFormat.format(inputs)} + 1 bias) × 128 = ${countFormat.format(dense)}`;
    headTotal.textContent = countFormat.format(otherLayerWeights + dense);
  });
}

const epoch = document.querySelector("#epoch");
const epochNumber = document.querySelector("#epoch-number");
const validationAccuracy = document.querySelector("#validation-accuracy");
const validationLoss = document.querySelector("#validation-loss");
const epochNote = document.querySelector("#epoch-note");
const records = document.querySelector("#validation-data tbody").rows;
const charts = [...document.querySelectorAll(".metric-chart")].map((canvas, index) => {
  const values = [...records].map((row) => parseFloat(row.cells[index + 1].textContent));
  const low = Math.min(...values);
  const range = Math.max(...values) - low;
  const padding = 10;
  const points = values.map((value, position) => [
    padding + position * (canvas.width - 2 * padding) / (values.length - 1),
    canvas.height - padding - (value - low) * (canvas.height - 2 * padding) / range,
  ]);
  return { canvas, context: canvas.getContext("2d"), points };
});

function drawValidationCharts(epochIndex) {
  for (const { canvas, context, points } of charts) {
    if (!context) continue;
    const [x, y] = points[epochIndex];
    context.clearRect(0, 0, canvas.width, canvas.height);

    context.beginPath();
    context.moveTo(x, 0);
    context.lineTo(x, canvas.height);
    context.strokeStyle = "#a7bdae";
    context.lineWidth = 2;
    context.stroke();

    context.beginPath();
    context.moveTo(...points[0]);
    for (const point of points.slice(1)) context.lineTo(...point);
    context.strokeStyle = "#236448";
    context.lineWidth = 4;
    context.stroke();

    context.beginPath();
    context.arc(x, y, 7, 0, 2 * Math.PI);
    context.fillStyle = "#236448";
    context.fill();
    canvas.hidden = false;
  }
}

drawValidationCharts(Number(epoch.value) - 1);

epoch.addEventListener("input", () => {
  const value = Number(epoch.value);
  const [, accuracy, loss] = records[value - 1].cells;
  epochNumber.textContent = value;
  epoch.setAttribute("aria-valuetext", `Epoch ${value} of 15`);
  validationAccuracy.textContent = accuracy.textContent;
  validationLoss.textContent = loss.textContent;
  drawValidationCharts(value - 1);
  if (value === 11) {
    epochNote.textContent = "Restored checkpoint with the lowest validation loss.";
  } else if (value === 15) {
    epochNote.textContent = "Final epoch with the highest recorded validation accuracy.";
  } else {
    epochNote.textContent = "Recorded validation metrics from the notebook.";
  }
});

const rankingResults = document.querySelector("#ranking-results");
const rankingNote = document.querySelector("#ranking-note");
const exampleGallery = [
  { person: "A", photo: "p1", cosine: 0.96 },
  { person: "A", photo: "p2", cosine: 0.91 },
  { person: "B", photo: "p3", cosine: 0.87 },
  { person: "C", photo: "p4", cosine: 0.71 },
  { person: "D", photo: "p5", cosine: 0.52 },
];

for (const control of document.querySelectorAll('[name="ranking"]')) {
  control.addEventListener("change", () => {
    const groupPeople = control.value === "people";
    const sorted = [...exampleGallery].sort((a, b) => b.cosine - a.cosine);
    const seen = new Set();
    const top = [];
    for (const reference of sorted) {
      if (groupPeople && seen.has(reference.person)) continue;
      seen.add(reference.person);
      top.push(reference);
      if (top.length === 3) break;
    }
    const rows = top.map(({ person, photo, cosine }) => {
      const row = document.createElement("tr");
      const name = document.createElement("th");
      name.scope = "row";
      name.textContent = person;
      row.append(name);
      row.insertCell().textContent = photo;
      row.insertCell().textContent = cosine.toFixed(2);
      return row;
    });
    rankingResults.dataset.updated = "";
    rankingResults.replaceChildren(...rows);
    rankingNote.textContent = groupPeople
      ? "A keeps its best photo. The open slot goes to C, giving three distinct people."
      : "A occupies two of the three slots because both reference photos score highly.";
  });
}
