const byId = (id) => document.getElementById(id);
const generatedAsset = (filename) => "static/portfolio/" + filename;
const photoAsset = (name) => "demo/" + name + ".jpg";
const embedded = byId("portfolio-data");
const offline = embedded ? JSON.parse(embedded.textContent) : null;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function selectButtons(selector, attribute, value) {
  for (const button of document.querySelectorAll(selector)) {
    button.setAttribute("aria-pressed", String(button.dataset[attribute] === value));
  }
}

function definition(label, text) {
  const row = element("div");
  row.append(element("dt", label), element("dd", text));
  return row;
}

async function getJSON(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error("Could not open " + path);
  return response.json();
}

const traceStages = {
  detect: ["LBP face detector", "The LBP cascade locates one face in the source photo. The box is the actual detector output for this example."],
  crop: ["96 × 96 grayscale", "Crop to the detected face and resize it to a fixed square. HOG computes its features from this grayscale image."],
  encode: ["1,764 HOG features", "HOG bins local gradient orientations and normalizes neighboring cells. The image shows the orientation map. The strip shows the first 48 normalized values."],
  rank: ["Cosine similarity", "Take a dot product between unit vectors. The example photo is also in the demo gallery, so its score of 1.000 is a self-match."],
};

async function setupTrace() {
  let data;
  try {
    data = offline?.trace ?? await getJSON(generatedAsset("trace.json"));
  } catch {
    byId("trace-description").textContent = "The precomputed portrait trace is unavailable.";
    byId("tester-status").textContent = "The demo gallery is unavailable. Reload the page to try again.";
    return;
  }
  setupFaceTester(data);
  let portrait = "collins";
  let stage = "detect";
  const photo = byId("trace-visual");
  const frame = byId("trace-photo-frame");
  const box = byId("face-box");
  const ranking = byId("trace-ranking");
  const vector = byId("vector-view");

  function render() {
    const row = data.photos[portrait];
    const [label, description] = traceStages[stage];
    selectButtons("[data-portrait]", "portrait", portrait);
    selectButtons("[data-stage]", "stage", stage);
    byId("trace-figure-label").textContent = row.name;
    byId("trace-value").textContent = label;
    byId("trace-description").textContent = description;
    frame.dataset.stage = stage;
    frame.hidden = stage === "rank";
    ranking.hidden = stage !== "rank";
    box.hidden = stage !== "detect";
    vector.hidden = stage !== "encode";

    if (stage === "rank") {
      ranking.replaceChildren(...row.ranking.map((result) => {
        const card = element("li");
        const preview = element("img");
        preview.src = photoAsset(result.portrait);
        preview.alt = "";
        const caption = element("div", undefined, "rank-caption");
        caption.append(element("strong", data.photos[result.portrait].name),
          element("span", result.score.toFixed(3)));
        card.append(preview, caption);
        return card;
      }));
      return;
    }
    const source = {
      detect: [photoAsset(portrait), ...row.size, "Source portrait of " + row.name],
      crop: [generatedAsset(portrait + "-crop.png"), 96, 96, "Grayscale face crop of " + row.name],
      encode: [generatedAsset(portrait + "-hog.png"), 96, 96, "HOG gradient orientation map for " + row.name],
    }[stage];
    [photo.src, photo.width, photo.height, photo.alt] = source;
    frame.style.setProperty("--photo-ratio", source[1] / source[2]);
    ["left", "top", "width", "height"].forEach((property, index) => {
      box.style[property] = row.box[index] * 100 + "%";
    });
    if (stage === "encode") {
      const head = row.vector.slice(0, 48);
      const maximum = Math.max(...head, .0001);
      byId("vector-strip").replaceChildren(...head.map((value) => {
        const tile = element("span", undefined, "feature-cell");
        tile.style.setProperty("--strength", .12 + .88 * (value / maximum));
        tile.title = value.toFixed(5);
        return tile;
      }));
    }
  }

  for (const button of document.querySelectorAll("[data-portrait]")) {
    button.addEventListener("click", () => { portrait = button.dataset.portrait; render(); });
  }
  for (const button of document.querySelectorAll("[data-stage]")) {
    button.addEventListener("click", () => { stage = button.dataset.stage; render(); });
  }
  render();
}

const names = {
  hog: "HOG",
  metric: "Contrastive CNN",
  ae: "Denoising autoencoder",
  vae: "Variational autoencoder",
  aae: "Adversarial autoencoder",
  dcgan: "DCGAN",
  "wgan-gp": "WGAN-GP",
};

const crop = ["Face crop", "64 × 64 RGB", "The training input is a fixed-size RGB crop scaled to [−1, 1]."];
const augmented = ["Augmented views", "two per image", "Mirroring, translation, intensity jitter and noise produce two views per training photo."];
const corrupted = ["Perturbed crop", "64 × 64 RGB", "Augment the input with small geometric and intensity changes. The target remains the original crop."];
const conv = ["Conv stack", "64 → 4 spatial size", "Four stride-two convolutional blocks compress the image before projection."];
const embedding = ["Projection", "48-D in this run", "A linear layer projects the convolutional features into the benchmark embedding.", "vector"];
const bottleneck = ["Bottleneck z", "48-D in this run", "The deterministic encoder projection is the vector used for cosine retrieval.", "vector"];
const decoder = ["Decoder", "4 → 64 spatial size", "A learned upsampling stack uses transposed convolutions and Tanh to produce a 64 × 64 RGB image."];
const gaussian = ["Gaussian noise", "z ~ N(0, I)", "Sample a latent vector from a standard Gaussian prior."];
const generated = ["Generated crop", "64 × 64 RGB", "The generated image can be compared with held-out images in HOG space."];
const criticFeatures = ["Critic features", "48-D in this run", "The leaky-ReLU projection immediately before the score head encodes real photos for retrieval.", "vector"];
const criticStack = ["Discriminator trunk", "real + fake images", "Real photos and generated images go through the same four convolutional blocks."];
const wassersteinStack = ["Critic trunk", "no batch normalization", "The Wasserstein critic processes real photos and generated images. It omits batch normalization for the per-sample gradient penalty."];

const architectures = {
  hog: {
    summary: "Summarize the directions of intensity changes around the face using a hand-designed descriptor.",
    loss: "No training loss. Local orientation histograms use fixed rules.",
    vector: "A unit-normalized 1,764-D descriptor.",
    paths: [
      ["Feature extraction", [
        ["Grayscale crop", "96 × 96", "The local baseline resizes the detected face before feature extraction."],
        ["Orientation bins", "12 × 12 cells", "Each cell votes into nine unsigned gradient orientation bins."],
        ["Block normalization", "2 × 2 cells", "Four neighboring cell histograms are normalized together as a block."],
        ["Concatenate", "1,764 features", "There are 7 × 7 overlapping blocks, with four cells and nine bins per block.", "vector"],
      ]],
    ],
  },
  metric: {
    summary: "Learn an embedding by pulling together views from the same training person and separating views from other people.",
    loss: "Supervised contrastive loss on normalized vectors.",
    vector: "L2-normalized projection of the convolutional features.",
    paths: [
      ["Training", [augmented, conv, embedding, ["Contrastive loss", "temperature 0.12", "All other views of the same training identity are positives. The denominator includes all other views in the batch."]]],
      ["Retrieval", [crop, conv, embedding]],
    ],
  },
  ae: {
    summary: "Compress a perturbed face into a bottleneck, then reconstruct its clean target.",
    loss: "Mean absolute reconstruction error.",
    vector: "The deterministic encoder bottleneck before the decoder.",
    paths: [
      ["Denoising and decoding", [corrupted, conv, bottleneck, decoder]],
    ],
  },
  vae: {
    summary: "Encode each image as a distribution. Training samples from that distribution and regularizes it toward a standard normal prior.",
    loss: "Reconstruction MAE + a warmed-up β-weighted KL penalty.",
    vector: "The posterior mean μ, with no sampling at lookup time.",
    paths: [
      ["Training", [corrupted, ["Posterior heads", "μ and log σ²", "Two linear heads predict the mean and log-variance from one convolutional encoder.", "vector"],
        ["Reparameterize", "z = μ + σε", "Noise ε comes from a standard Gaussian so gradients can flow into μ and σ."], decoder]],
      ["Prior sampling", [gaussian, decoder, generated]],
    ],
  },
  aae: {
    summary: "Use adversarial training in latent space so a deterministic autoencoder can decode samples drawn from a Gaussian prior.",
    loss: "Reconstruction MAE plus a latent adversarial objective.",
    vector: "The encoder projection before the latent discriminator or decoder.",
    paths: [
      ["Reconstruct or retrieve", [crop, conv, bottleneck, decoder]],
      ["Regularize the latent space", [
        ["Encoded z / prior z", "two latent sources", "The latent discriminator sees codes from the encoder and independent Gaussian samples."],
        ["Latent discriminator", "binary logits", "The discriminator classifies the two sources. The encoder learns to make its codes resemble prior samples."],
      ]],
    ],
  },
  dcgan: {
    summary: "Train a convolutional generator to produce face crops and a discriminator to distinguish real crops from generated ones.",
    loss: "Binary cross-entropy for the discriminator and the non-saturating generator objective.",
    vector: "The discriminator projection before its final real/fake logit.",
    paths: [
      ["Generator", [gaussian, decoder, generated]],
      ["Discriminator", [criticStack, criticFeatures, ["Binary score", "real / generated", "The final linear head produces a logit. Retrieval uses the features feeding that head."]]],
    ],
  },
  "wgan-gp": {
    summary: "Replace binary discrimination with a critic that scores how far the generated distribution is from the training distribution.",
    loss: "Wasserstein critic objective plus a gradient penalty on interpolated images.",
    vector: "The critic projection immediately before its scalar score head.",
    paths: [
      ["Generator", [gaussian, decoder, generated]],
      ["Critic", [wassersteinStack, criticFeatures, ["Scalar score", "with λ = 10", "The penalty pushes the input gradient norm toward 1 on interpolations between real and generated images."]]],
    ],
  },
};

function renderArchitecture(model) {
  const config = architectures[model];
  selectButtons(".model-tabs [data-model]", "model", model);
  byId("model-name").textContent = names[model];
  byId("model-summary").textContent = config.summary;
  byId("model-loss").textContent = config.loss;
  byId("model-vector").textContent = config.vector;
  const paths = byId("diagram-paths");
  const detail = byId("diagram-detail");
  paths.replaceChildren();
  function inspect(node, report) {
    for (const other of paths.querySelectorAll(".diagram-node")) {
      other.setAttribute("aria-pressed", String(node === other));
    }
    detail.replaceChildren(element("strong", report[0] + ". "), document.createTextNode(report[2]));
  }
  let first;
  for (const [label, stages] of config.paths) {
    const lane = element("div", undefined, "diagram-lane");
    const track = element("div", undefined, "diagram-track");
    for (const stage of stages) {
      const button = element("button", undefined, "diagram-node");
      button.type = "button";
      if (stage[3]) button.dataset.tone = stage[3];
      button.append(element("span", stage[0]), element("small", stage[1]));
      button.addEventListener("click", () => inspect(button, stage));
      if (!first || stage[3] === "vector" && !first[1][3]) first = [button, stage];
      track.append(button);
    }
    lane.append(element("p", label, "lane-label"), track);
    paths.append(lane);
  }
  inspect(...first);
}

const percent = (value) => (100 * value).toFixed(1) + "%";
const chapterMetrics = {
  recall_at_1: ["The fraction of queries whose closest result is the same person.", percent],
  recall_at_3: ["The fraction of queries that return the same person among the first three distinct matches.", percent],
  mrr: ["Mean reciprocal rank. A correct first match contributes 1, a second match contributes ½, and a third contributes ⅓.", (value) => value.toFixed(3)],
};
let activeRetrieval = [];
let activeMetric = "recall_at_1";

function showResults(report) {
  const retrieval = report.models.filter((row) => row.retrieval);
  activeRetrieval = retrieval;
  const leaders = [...retrieval].sort((a, b) => b.retrieval.recall_at_1 - a.retrieval.recall_at_1);
  const leader = leaders[0];
  const benchmark = leader.retrieval;
  const hog = retrieval.find((row) => row.model === "hog");
  const percentage = (benchmark.recall_at_1 * 100).toFixed(1);
  byId("run-label").textContent = report.dataset_kind === "synthetic" ? "Synthetic verification run" : "LFW pilot · real portraits";
  byId("result-headline").replaceChildren(document.createTextNode(percentage), element("span", "%"));
  byId("result-callout").textContent = "Top-1 retrieval for " + names[leader.model]
    + (hog ? ", with HOG at " + percent(hog.retrieval.recall_at_1) + " in the same run." : ".");
  const groups = [["Train", "train"], ["Development", "dev"], ["Test", "test"]];
  byId("split-visual").replaceChildren(...groups.map(([, key]) => {
    const bar = element("span");
    bar.style.flexGrow = report.dataset_people[key];
    return bar;
  }));
  byId("split-labels").replaceChildren(...groups.map(([label, key]) => definition(label, report.dataset_people[key] + " people")));
  const count = benchmark.queries + " test queries and " + benchmark.gallery_photos + " reference photos.";
  const skipped = report.skipped_photos ? " Preparation skipped " + report.skipped_photos + " photos." : "";
  byId("run-details").textContent = count + " Seed " + report.config.seed + "." + skipped;
  byId("provenance").textContent = report.config.epochs + " epochs per learned model, seed "
    + report.config.seed + ", " + report.hardware.toUpperCase() + ". Dataset fingerprint " + report.dataset + ".";
  if (benchmark.recall_at_1_delta_vs_hog_ci95) {
    const difference = benchmark.recall_at_1_delta_vs_hog;
    const bounds = benchmark.recall_at_1_delta_vs_hog_ci95;
    byId("retrieval-interpretation").textContent = names[leader.model] + " led by "
      + (difference * 100).toFixed(1) + " percentage points over HOG. The paired 95% bootstrap interval was "
      + bounds.map((value) => (value * 100).toFixed(1)).join(" to ") + " points across "
      + benchmark.people + " held-out people. " + (bounds[0] <= 0 && bounds[1] >= 0
        ? "The interval includes zero, so the result is inconclusive." : "The sample size limits the conclusion.");
  } else {
    byId("retrieval-interpretation").textContent = names[leader.model] + " had the highest Recall@1 for this run.";
  }
  renderChart(activeMetric);
}

function renderChart(metric) {
  if (!activeRetrieval.length) return;
  activeMetric = metric;
  selectButtons("[data-metric]", "metric", metric);
  const [description, format] = chapterMetrics[metric];
  const best = Math.max(...activeRetrieval.map((row) => row.retrieval[metric]));
  byId("metric-note").textContent = description + " Each person contributes equally.";
  byId("chart-bars").replaceChildren(...activeRetrieval.map((row) => {
    const score = row.retrieval[metric];
    const bar = element("li", undefined, "chart-bar");
    if (score === best) bar.classList.add("best");
    bar.dataset.model = row.model;
    const track = element("div", undefined, "bar-track");
    track.setAttribute("aria-hidden", "true");
    const fill = element("div", undefined, "bar-fill");
    fill.style.setProperty("--value", (score * 100) + "%");
    track.append(fill);
    bar.append(element("span", names[row.model], "bar-label"), track, element("span", format(score), "bar-value"));
    return bar;
  }));
}

function setupSamples(models) {
  let mode = "reconstruction";
  const select = byId("sample-model");
  const image = byId("sample-image");
  const caption = byId("sample-caption");
  function updateImage() {
    const model = models.find((row) => row.model === select.value);
    const metrics = model[mode];
    const reconstruction = mode === "reconstruction";
    image.src = generatedAsset(model.model + "-" + mode + ".webp");
    image.width = 526;
    image.height = reconstruction ? 130 : 262;
    image.alt = names[model.model] + (reconstruction
      ? " paired synthetic input and reconstructed portraits" : " grid of generated synthetic portraits");
    caption.textContent = reconstruction ? "Inputs on top. Reconstructions below." : "32 fixed-seed prior samples from the selected checkpoint.";
    byId("sample-metrics").replaceChildren(...(
      reconstruction ? [definition("Pixel MAE", metrics.mae.toFixed(3)), definition("PSNR", metrics.psnr_db.toFixed(2) + " dB")]
        : [definition("HOG MMD²", metrics.hog_mmd_squared.toFixed(3)), definition("Evaluated samples", metrics.sample_count)]
    ), definition("Selected epoch", metrics.epoch));
    byId("sample-note").textContent = reconstruction
      ? "MAE measures average pixel error. PSNR measures reconstruction fidelity on the same RGB scale."
      : "Lower HOG MMD² indicates more similar gradient distributions. Inspect the grid for facial structure and repeated patterns.";
  }
  function chooseMode(option) {
    mode = option;
    const previous = select.value;
    const options = models.filter((row) => row[mode]);
    selectButtons("[data-sample]", "sample", mode);
    select.replaceChildren(...options.map((row) => new Option(names[row.model], row.model)));
    if (options.some((row) => row.model === previous)) select.value = previous;
    updateImage();
  }
  for (const button of document.querySelectorAll("[data-sample]")) {
    button.addEventListener("click", () => chooseMode(button.dataset.sample));
  }
  select.addEventListener("change", updateImage);
  chooseMode(mode);
}

for (const button of document.querySelectorAll(".model-tabs [data-model]")) {
  button.addEventListener("click", () => renderArchitecture(button.dataset.model));
}
renderArchitecture("metric");
setupTrace();
for (const button of document.querySelectorAll("[data-metric]")) {
  button.addEventListener("click", () => renderChart(button.dataset.metric));
}
const comparison = offline ? Promise.resolve([offline.synthetic, offline.lfw]) : Promise.all([
  getJSON("static/verification.json"), getJSON(generatedAsset("lfw.json")).catch(() => null),
]);
comparison.then(([synthetic, lfw]) => {
  const reports = {synthetic, lfw};
  if (lfw) {
    byId("dataset-tabs").hidden = false;
    for (const button of document.querySelectorAll("[data-dataset]")) {
      button.addEventListener("click", () => {
        selectButtons("[data-dataset]", "dataset", button.dataset.dataset);
        showResults(reports[button.dataset.dataset]);
      });
    }
  }
  showResults(lfw ?? synthetic);
  setupSamples(synthetic.models);
}).catch(() => {
  byId("metric-note").textContent = "The benchmark data could not be loaded.";
});
