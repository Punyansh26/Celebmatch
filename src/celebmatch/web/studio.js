const byId = (id) => document.getElementById(id);
const fileInput = byId("photo");
const workspace = byId("workspace");
const matches = byId("matches");
const findButton = byId("match");
const preview = byId("query-photo");
const maxBytes = 8 * 1024 * 1024;
const photoKinds = ["image/jpeg", "image/png", "image/webp"];

let currentPhoto;
let objectURL;
let pending;
let gallery;
let report;
let view = "retrieval";

function showStatus(element, text = "", failed = false) {
  element.textContent = text;
  element.classList.toggle("error", failed);
}

function clearPreview() {
  if (objectURL) URL.revokeObjectURL(objectURL);
  objectURL = null;
  preview.removeAttribute("src");
}

function resetResults() {
  matches.replaceChildren();
  byId("score-note").hidden = true;
}

function resetPhoto() {
  pending?.abort();
  pending = null;
  currentPhoto = null;
  clearPreview();
  resetResults();
  fileInput.value = "";
  findButton.disabled = false;
  workspace.hidden = true;
  showStatus(byId("input-status"));
  byId("choose").focus();
}

function selectPhoto(photo, name) {
  pending?.abort();
  pending = null;
  if (photo.size > maxBytes || !photo.size) {
    showStatus(byId("input-status"), "Choose a photo between 1 byte and 8 MB.", true);
    findButton.disabled = !currentPhoto;
    if (currentPhoto) showStatus(byId("match-status"), "Ready to compare");
    return false;
  }
  if (photo.type && !photoKinds.includes(photo.type)) {
    showStatus(byId("input-status"), "Choose a JPEG, PNG or WebP photo.", true);
    findButton.disabled = !currentPhoto;
    if (currentPhoto) showStatus(byId("match-status"), "Ready to compare");
    return false;
  }
  showStatus(byId("input-status"));
  clearPreview();
  resetResults();
  currentPhoto = photo;
  objectURL = URL.createObjectURL(photo);
  preview.src = objectURL;
  byId("query-name").textContent = name;
  showStatus(byId("match-status"), "Ready to compare");
  findButton.disabled = false;
  workspace.hidden = false;
  workspace.scrollIntoView({block: "start"});
  findButton.focus({preventScroll: true});
  return true;
}

function renderMatches(results) {
  const fragment = document.createDocumentFragment();
  for (const result of results) {
    const card = byId("match-template").content.cloneNode(true);
    card.querySelector("img").src = result.portrait;
    card.querySelector(".match-name").textContent = result.name;
    card.querySelector(".match-score").textContent = result.score.toFixed(3);
    fragment.append(card);
  }
  matches.replaceChildren(fragment);
  byId("score-note").hidden = !results.length;
}

async function findMatches() {
  if (!currentPhoto || pending) return;
  const request = new AbortController();
  pending = request;
  resetResults();
  findButton.disabled = true;
  showStatus(byId("match-status"), "Comparing portraits…");
  try {
    const response = await fetch("/api/match", {
      method: "POST",
      headers: {"Content-Type": "application/octet-stream"},
      body: currentPhoto,
      signal: request.signal,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "The comparison failed. Try another photo.");
    if (request.signal.aborted) return;
    renderMatches(result.matches);
    const count = result.matches.length;
    const label = count === 1 ? "1 match" : count + " matches";
    showStatus(byId("match-status"), gallery ? label + " using " + gallery.model : label);
  } catch (error) {
    if (!request.signal.aborted) {
      showStatus(byId("match-status"), error instanceof TypeError ? "The matcher is unavailable. Try again." : error.message, true);
    }
  } finally {
    if (pending === request) {
      pending = null;
      findButton.disabled = false;
    }
  }
}

byId("choose").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  const [photo] = fileInput.files;
  if (photo) selectPhoto(photo, photo.name);
  fileInput.value = "";
});
findButton.addEventListener("click", findMatches);
byId("reset").addEventListener("click", resetPhoto);
byId("example").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  const previous = currentPhoto;
  button.disabled = true;
  try {
    const response = await fetch("/demo/collins");
    if (!response.ok) throw new Error("Portrait unavailable");
    const photo = await response.blob();
    if (currentPhoto === previous && selectPhoto(photo, "Eileen Collins (example)")) await findMatches();
  } catch {
    showStatus(byId("input-status"), "The example photo is unavailable. You can choose your own photo.", true);
  } finally {
    button.disabled = false;
  }
});

const dropZone = byId("drop-zone");
let dragDepth = 0;
dropZone.addEventListener("dragenter", (event) => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  dragDepth += 1;
  dropZone.classList.add("dragging");
});
dropZone.addEventListener("dragover", (event) => {
  if (event.dataTransfer.types.includes("Files")) event.preventDefault();
});
dropZone.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  dropZone.classList.toggle("dragging", dragDepth > 0);
});
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dragDepth = 0;
  dropZone.classList.remove("dragging");
  if (event.dataTransfer.files.length > 1) {
    showStatus(byId("input-status"), "Choose one photo to compare.", true);
    return;
  }
  const [photo] = event.dataTransfer.files;
  if (photo) selectPhoto(photo, photo.name);
});

const names = {
  hog: "HOG",
  metric: "Contrastive CNN",
  ae: "Denoising autoencoder",
  vae: "Variational autoencoder",
  aae: "Adversarial autoencoder",
  dcgan: "DCGAN",
  "wgan-gp": "WGAN-GP",
};
const pct = (value) => (value * 100).toFixed(1) + "%";
const pctRange = (values) => values.map(pct).join(" to ");
const number3 = (value) => value.toFixed(3);
const metricViews = {
  retrieval: {
    columns: [
      ["recall_at_1", "Recall@1", pct, "max"],
      ["recall_at_3", "Recall@3", pct, "max"],
      ["mrr", "MRR", number3, "max"],
      ["coverage", "Coverage", pct],
      ["recall_at_1_ci95", "Recall@1 95% interval", pctRange],
    ],
    description: "Recall measures how often the same person appears in the top one or three results. MRR is the mean reciprocal rank. Coverage measures whether both the query and its gallery match have usable embeddings.",
  },
  reconstruction: {
    columns: [
      ["mae", "Pixel MAE ↓", number3, "min"],
      ["psnr_db", "PSNR (dB) ↑", (value) => value.toFixed(2), "max"],
      ["photos", "Test photos", String],
    ],
    description: "Pixel MAE and PSNR measure reconstruction error on the same test portraits in the 0–1 range. Example grids show inputs above reconstructions.",
  },
  generation: {
    columns: [
      ["hog_mmd_squared", "HOG MMD² ↓", number3, "min"],
      ["mean_nearest_train_hog_cosine", "Nearest train cosine", number3],
      ["sample_count", "Generated samples", String],
    ],
    description: "HOG MMD² compares gradient distributions of generated and held-out images. Its unbiased estimate can be negative. Nearest training cosine flags possible visual duplication for review.",
  },
};

function cell(tag, content) {
  const node = document.createElement(tag);
  node.textContent = content;
  return node;
}

function renderBenchmark() {
  const tabs = document.querySelectorAll("[data-view]");
  for (const tab of tabs) {
    tab.setAttribute("aria-pressed", String(tab.dataset.view === view));
    tab.disabled = !report;
  }
  if (!report) return;
  const metricView = metricViews[view];
  const models = report.models.filter((row) => row[view]);
  const header = byId("metric-head");
  const body = byId("metric-body");
  const grids = byId("grids");
  header.replaceChildren(cell("th", "Model"));
  body.replaceChildren();
  grids.replaceChildren();
  const selectedColumns = [...metricView.columns, ["epoch", "Selected epoch", String]];
  for (const [, title] of selectedColumns) header.append(cell("th", title));
  for (const model of models) {
    const row = document.createElement("tr");
    const heading = cell("th", names[model.model]);
    heading.scope = "row";
    row.append(heading);
    for (const [key, , format, direction] of selectedColumns) {
      const value = key === "epoch" ? (model[view].epoch ?? model.epoch) : model[view][key];
      const column = cell("td", value == null ? "—" : format(value));
      if (direction && value !== undefined) {
        const candidates = models.map((item) => item[view][key]);
        column.classList.toggle("best", value === Math[direction](...candidates));
      }
      row.append(column);
    }
    body.append(row);
    if (model[view].image) {
      const figure = document.createElement("figure");
      const image = document.createElement("img");
      image.src = model[view].image;
      image.alt = names[model.model] + (view === "generation" ? " generated portraits" : " inputs and reconstructions");
      image.loading = "lazy";
      figure.append(image, cell("figcaption", names[model.model]));
      grids.append(figure);
    }
  }
  byId("metric-table").hidden = !models.length;
  grids.hidden = !grids.children.length;
  showStatus(byId("metric-explanation"), models.length ? metricView.description : "This run has no results for these metrics.");
}

for (const button of document.querySelectorAll("[data-view]")) {
  button.addEventListener("click", () => {
    view = button.dataset.view;
    renderBenchmark();
  });
}

async function loadStudio() {
  try {
    const response = await fetch("/api/studio");
    if (!response.ok) throw new Error();
    gallery = await response.json();
    byId("engine").textContent = gallery.model + " / " + gallery.people + (gallery.demo ? " demo portraits" : " people");
  } catch {
    byId("engine").textContent = "Matcher unavailable";
    document.querySelector(".signal").hidden = true;
  }
}

async function loadBenchmark() {
  try {
    const response = await fetch("/api/benchmark");
    if (!response.ok) throw new Error();
    ({report} = await response.json());
    if (!report || !report.models.length) {
      showStatus(byId("benchmark-context"), "Run a benchmark to populate the comparison.");
      report = null;
    } else {
      const first = report.models[0].retrieval;
      const context = report.dataset_kind === "synthetic" ? "Synthetic verification run." : "Portrait benchmark.";
      const partition = report.split === "test" ? "Held-out test" : "Development";
      showStatus(byId("benchmark-context"),
        context + " " + partition + " set with " + first.queries + " queries across " + first.people + " people.");
      byId("method").hidden = false;
      byId("checkpoint-method").textContent = report.task_checkpoints
        ? "The development set selects the retrieval checkpoint by MRR, the reconstruction checkpoint by PSNR and the generation checkpoint by HOG MMD²."
        : "The development set selects checkpoints by retrieval MRR for this run.";
      byId("run-meta").textContent = "Seed " + report.config.seed + ". " + report.config.epochs
        + " training epochs per learned model on " + report.hardware.toUpperCase()
        + ". Dataset " + report.dataset.slice(0, 12) + ".";
    }
  } catch {
    showStatus(byId("benchmark-context"), "The benchmark report is unavailable.", true);
  }
  renderBenchmark();
}

loadStudio();
loadBenchmark();
