const choose = document.querySelector("#choose");
const input = document.querySelector("#photo-input");
const zone = document.querySelector("#upload");
const example = document.querySelector("#try-photo");
const clear = document.querySelector("#clear");
const status = document.querySelector("#upload-status");
const viewer = document.querySelector(".viewer");
const title = document.querySelector("#viewer-title");
const uploadPortrait = document.querySelector("#input-portrait");
const matchPortrait = document.querySelector("#match-portrait");
const uploadCaption = document.querySelector("#input-caption");
const matchCaption = document.querySelector("#match-caption");
const galleryStatus = document.querySelector("#gallery-status");
const note = document.querySelector("#viewer-note");
const topScore = document.querySelector("#top-score");
const otherMatches = document.querySelector("#more-matches");
const sample = "/demo/collins";
const maxBytes = 8 * 1024 * 1024;

let activeRequest;
let previewUrl;

function announce(message, error = false) {
  status.classList.toggle("error", error);
  status.textContent = message;
}

function setBusy(busy) {
  example.disabled = busy;
  viewer.setAttribute("aria-busy", String(busy));
}

function setPortrait(element, url, alt) {
  element.src = url;
  element.alt = alt;
}

function resetViewer() {
  viewer.classList.remove("has-results");
  title.textContent = "Example portraits";
  setPortrait(uploadPortrait, sample, "Portrait of Eileen Collins");
  setPortrait(matchPortrait, "/demo/hopper", "Portrait of Grace Hopper");
  uploadCaption.textContent = "Eileen Collins";
  matchCaption.textContent = "Grace Hopper";
  note.textContent = "Choose a photo to see it alongside its closest match.";
  topScore.hidden = true;
  otherMatches.hidden = true;
  otherMatches.replaceChildren();
  clear.hidden = true;
  choose.textContent = "Choose photo";
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = undefined;
  }
}

function renderMatches(matches, file, isExample) {
  const [best, ...others] = matches;
  previewUrl = URL.createObjectURL(file);
  setPortrait(uploadPortrait, previewUrl, isExample ? "Example photo of Eileen Collins" : "Your submitted photo");
  setPortrait(matchPortrait, best.portrait, `Reference portrait of ${best.name}`);
  uploadCaption.textContent = isExample ? "Example photo" : "Your photo";
  matchCaption.textContent = best.name;
  viewer.classList.add("has-results");
  title.textContent = "Closest match";
  topScore.textContent = best.score.toFixed(3);
  topScore.hidden = false;
  note.textContent = "Cosine similarity on a scale from −1 to 1";
  for (const match of others) {
    const item = document.createElement("li");
    const row = document.createElement("div");
    const portrait = document.createElement("img");
    const name = document.createElement("strong");
    const score = document.createElement("span");
    row.className = "match-row";
    setPortrait(portrait, match.portrait, "");
    name.textContent = match.name;
    score.textContent = match.score.toFixed(3);
    score.setAttribute("aria-label", `Cosine similarity ${score.textContent}`);
    row.append(portrait, name, score);
    item.append(row);
    otherMatches.append(item);
  }
  otherMatches.hidden = others.length === 0;
  clear.hidden = false;
  choose.textContent = "Change photo";
  announce(`Closest match is ${best.name}.`);
  title.focus({ preventScroll: true });
  title.scrollIntoView({ block: "nearest" });
}

async function findMatch(file, isExample = false) {
  activeRequest?.abort();
  resetViewer();
  announce("Comparing your photo with the gallery…");
  const request = new AbortController();
  activeRequest = request;
  setBusy(true);
  try {
    if (isExample) {
      const sampleResponse = await fetch(sample, { signal: request.signal });
      if (!sampleResponse.ok) throw new Error("The example photo could not be loaded.");
      file = await sampleResponse.blob();
    }

    if (!file.size || file.size > maxBytes) throw new Error("Choose a photo under 8 MB.");
    const response = await fetch("/api/match", {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
      signal: request.signal,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "The photo could not be compared.");
    if (activeRequest === request) {
      setBusy(false);
      renderMatches(result.matches, file, isExample);
    }
  } catch (error) {
    if (activeRequest !== request) return;
    announce(error instanceof TypeError || error instanceof SyntaxError
      ? "Could not reach the matcher. Try again when the local server is running."
      : error.message, true);
  } finally {
    if (activeRequest === request) {
      setBusy(false);
      activeRequest = undefined;
    }
  }
}

choose.addEventListener("click", () => input.click());
input.addEventListener("change", () => {
  const file = input.files[0];
  input.value = "";
  if (file) void findMatch(file);
});
example.addEventListener("click", () => void findMatch(null, true));
clear.addEventListener("click", () => {
  resetViewer();
  announce("");
  choose.focus();
});

let dragDepth = 0;
zone.addEventListener("dragenter", (event) => {
  event.preventDefault();
  dragDepth++;
  zone.classList.add("is-over");
});
zone.addEventListener("dragover", (event) => {
  event.preventDefault();
  event.dataTransfer.dropEffect = "copy";
});
zone.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) zone.classList.remove("is-over");
});
zone.addEventListener("drop", (event) => {
  event.preventDefault();
  dragDepth = 0;
  zone.classList.remove("is-over");
  const files = event.dataTransfer.files;
  if (files.length === 1) {
    void findMatch(files[0]);
  } else {
    activeRequest?.abort();
    activeRequest = undefined;
    setBusy(false);
    announce("Drop one photo at a time.", true);
  }
});
for (const eventName of ["dragover", "drop"]) {
  document.addEventListener(eventName, (event) => {
    if (event.dataTransfer?.types.includes("Files")) event.preventDefault();
  });
}

fetch("/api/health")
  .then((response) => response.ok ? response.json() : Promise.reject())
  .then((gallery) => {
    galleryStatus.textContent = gallery.demo ? "Demo gallery" : `${gallery.people} people`;
    galleryStatus.hidden = false;
  })
  .catch(() => {});
