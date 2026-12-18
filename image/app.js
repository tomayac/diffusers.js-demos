// SPDX-FileCopyrightText: 2026 Thomas Steiner
// SPDX-License-Identifier: Apache-2.0

import { DiffusionPipeline, Generator } from "@huggingface/diffusers";
import { disposeWithin, offerReload, stallMessage, watchForStall } from "../stall-watch.js";

const PRESETS = {
  "Icy bonsai": "An icy Bonsai tree, in a rainy forest with snowy mountains in the background, photo realistic",
  "Kyoto": "A quiet street in Kyoto in autumn, red maple leaves, wooden houses, soft evening light, film photo",
  "Lighthouse": "A lighthouse on a cliff at dusk, oil painting",
  "Diner": "A neon sign in the window of a rainy diner at night, reflections on wet asphalt, cinematic",
  "Fox": "A red fox curled up asleep in fresh snow, soft morning light, wildlife photography",
  "Isometric": "A tiny isometric island with a cottage, a windmill and a pond, cute 3D render, pastel colors",
};

const $ = (id) => document.getElementById(id);
const els = Object.fromEntries(
  ["load", "model", "offload", "env", "load-progress", "picture-form", "presets", "prompt", "size", "steps", "seed",
    "dice", "generate", "cancel", "status", "gen-progress", "gallery", "empty"].map((id) => [id, $(id)]),
);

let pipe = null;
let busy = false; // one call at a time
let abort = null;

// ── Static UI setup ─────────────────────────────────────────────────────────

for (const [name, prompt] of Object.entries(PRESETS)) {
  const chip = document.createElement("button");
  chip.type = "button";
  chip.className = "chip";
  chip.textContent = name;
  chip.onclick = () => (els.prompt.value = prompt);
  els.presets.append(chip);
}
els.dice.onclick = () => (els.seed.value = Math.floor(Math.random() * 2 ** 31));

function envItem(ok, text) {
  const li = document.createElement("li");
  li.className = ok ? "ok" : "warn";
  li.textContent = text;
  els.env.append(li);
}

async function describeEnvironment() {
  if (!("gpu" in navigator)) {
    envItem(false, "WebGPU is not available in this browser. Try Chrome or Edge.");
    els.load.disabled = true;
    return;
  }
  const adapter = await navigator.gpu.requestAdapter().catch(() => null);
  if (adapter) {
    const { vendor, architecture, description } = adapter.info ?? {};
    const name = [vendor, architecture, description].filter(Boolean).join(" · ") || "unknown adapter";
    envItem(true, `WebGPU: ${name} (max buffer ${(adapter.limits.maxBufferSize / 2 ** 30).toFixed(1)} GiB)`);
  } else {
    envItem(false, "No WebGPU adapter. After a GPU reset, Chrome withholds WebGPU until it restarts.");
  }
  if (navigator.crossOriginStorage) {
    envItem(true, "Cross-Origin Storage is available: weights another site already downloaded load without a download.");
  } else {
    envItem(false, "Cross-Origin Storage is not available (install the COS extension to share weights across sites).");
  }
}

// ── Loading ─────────────────────────────────────────────────────────────────

const bars = new Map(); // component → { row, bar, label, fromCache, fromNetwork }

function componentBar(component) {
  let entry = bars.get(component);
  if (entry) return entry;
  const row = document.createElement("div");
  row.className = "progress-row";
  const name = document.createElement("span");
  name.className = "name";
  name.textContent = component;
  const bar = document.createElement("progress");
  bar.max = 1;
  bar.value = 0;
  const label = document.createElement("span");
  label.className = "label";
  row.append(name, bar, label);
  els["load-progress"].append(row);
  entry = { row, bar, label, fromCache: false, fromNetwork: false };
  bars.set(component, entry);
  return entry;
}

const gb = (bytes) => `${(bytes / 1e9).toFixed(2)} GB`;

function onLoadProgress(event) {
  const { phase, component = "model", loaded, total, fromCache, wallMs, processed } = event;
  if (!["open", "download", "loaded"].includes(phase)) return;
  const entry = componentBar(component);
  // Each byte event says where its bytes came from. A resumed download mixes both.
  if (phase === "download" && loaded !== undefined) {
    if (fromCache) entry.fromCache = true;
    else entry.fromNetwork = true;
  }
  if (phase === "loaded") {
    entry.bar.value = 1;
    const source = entry.fromCache ? (entry.fromNetwork ? " (partly from cache)" : " (from cache)") : "";
    entry.label.textContent = `ready${wallMs ? ` in ${(wallMs / 1000).toFixed(1)} s` : ""}${source}`;
    entry.row.classList.add("done");
    return;
  }
  if (loaded !== undefined && total) {
    // Bonsai reports bytes in `loaded` and, separately, tensor counts in `processed` against `total`.
    const isTensorCount = processed !== undefined && loaded === undefined;
    entry.bar.value = loaded / total;
    entry.label.textContent = isTensorCount ? `${processed} / ${total} tensors` : `${gb(loaded)} / ${gb(total)}${fromCache ? " · cache" : ""}`;
  } else if (processed !== undefined && total) {
    entry.bar.value = processed / total;
    entry.label.textContent = `${processed} / ${total} tensors`;
  } else {
    entry.bar.removeAttribute("value"); // indeterminate
    entry.label.textContent = phase === "open" ? "opening…" : "loading…";
  }
}

els.load.onclick = async () => {
  if (busy) return;
  busy = true;
  els.load.disabled = els.model.disabled = els.offload.disabled = true;
  els["load-progress"].hidden = false;
  setStatus("Checking device…");
  let loadStalled = false;
  const loadAbort = new AbortController();
  const loadWatch = watchForStall((stage, seconds) => {
    loadStalled = true;
    loadAbort.abort(new DOMException("No loading progress", "TimeoutError"));
    setStatus(`No loading progress for ${Math.round(seconds / 60)} minutes (${stage}), so loading was stopped. Reload the page to try again: the parts already downloaded are kept.`, true);
    offerReload(els.status);
    console.error(`[demo] load stalled in ${stage} after ${seconds} s`);
  });
  const modelId = els.model.value;
  const started = performance.now();
  try {
    const { ok, reason } = await DiffusionPipeline.checkAvailability(modelId);
    if (!ok) throw new Error(reason ?? "This device can't run the model.");
    setStatus("Loading model…");
    const lowMemory = els.offload.checked;
    pipe = await DiffusionPipeline.from_pretrained(modelId, {
      device_map: lowMemory ? "cpu" : "webgpu",
      signal: loadAbort.signal,
      progress_callback: (event) => {
        loadWatch.progress(event.component);
        onLoadProgress(event);
      },
    });
    loadWatch.stop();
    if (lowMemory) pipe.enable_model_cpu_offload();
    window.pipe = pipe; // handy for poking at it from DevTools
    const secs = ((performance.now() - started) / 1000).toFixed(1);
    els.load.textContent = "Model loaded";
    setStatus(`Model ready in ${secs} s. Describe a picture and press Generate.`);
    els.generate.disabled = false;
    console.info(`[demo] model loaded in ${secs} s`);
  } catch (error) {
    loadWatch.stop();
    if (loadStalled) return;
    els.load.disabled = els.model.disabled = els.offload.disabled = false;
    setStatus(message(error), true);
    console.error("[demo] load failed", error);
  } finally {
    busy = false;
  }
};

// ── Generating ──────────────────────────────────────────────────────────────

const STAGE_LABELS = { text_encoder: "Reading the prompt…", transformer: "Painting…", vae: "Developing…" };

els["picture-form"].onsubmit = async (submitEvent) => {
  submitEvent.preventDefault();
  if (!pipe || busy) return;
  busy = true;
  abort = new AbortController();
  let stalled = false;
  const watch = watchForStall(async (stage, seconds) => {
    stalled = true;
    abort?.abort(new DOMException("No progress", "TimeoutError"));
    busy = false;
    els.cancel.hidden = true;
    progress.hidden = true;
    const stuck = pipe;
    pipe = window.pipe = null;
    setStatus(`No progress for ${Math.round(seconds / 60)} minutes (${stage}). Freeing GPU memory…`, true);
    const freed = stuck ? await disposeWithin(stuck) : true;
    setStatus(stallMessage("running", stage, seconds, freed), true);
    offerReload(els.status);
    console.error(`[demo] run stalled in ${stage} after ${seconds} s; GPU memory freed: ${freed}`);
  });
  els.generate.disabled = true;
  els.cancel.hidden = false;
  const progress = els["gen-progress"];
  progress.hidden = false;
  progress.value = 0;

  const [width, height] = els.size.value.split("x").map(Number);
  const options = { prompt: els.prompt.value.trim(), width, height, num_inference_steps: Number(els.steps.value) || 4 };
  const seed = Number(els.seed.value) || 0;
  const started = performance.now();
  try {
    const { images } = await pipe({
      ...options,
      generator: new Generator().manual_seed(seed),
      signal: abort.signal,
      progress_callback: (stage, step, total) => {
        watch.progress(stage);
        // For Bonsai, `step` on "denoise" counts completed GPU steps, starting at 1.
        if (stage === "denoise" && step !== undefined && total) {
          progress.value = step / total;
          setStatus(`Step ${step} of ${total}…`);
        } else if (STAGE_LABELS[stage]) {
          setStatus(STAGE_LABELS[stage]);
        }
      },
    });
    const secs = (performance.now() - started) / 1000;
    await addPicture(images[0], { ...options, seed }, secs);
    setStatus(`Done in ${secs.toFixed(1)} s.`);
    console.info(`[demo] generated ${width}×${height} in ${secs.toFixed(1)} s`);
  } catch (error) {
    if (stalled) return;
    if (abort.signal.aborted) setStatus("Cancelled.");
    else if (/DEVICE_HUNG|DEVICE_RESET/i.test(message(error))) {
      // Windows resets a GPU whose work runs past its watchdog (about 2 s by default).
      console.error("[demo] run failed", error);
      await resetAfterDeviceLoss("The GPU took too long on one step, and Windows reset it. Try the Tiny 256 size.");
    } else if (/lost its device|OutOfMemory|out of memory/i.test(message(error))) {
      console.error("[demo] generation failed", error);
      await resetAfterDeviceLoss();
    } else {
      setStatus(message(error), true);
      console.error("[demo] generation failed", error);
    }
  } finally {
    watch.stop();
    busy = false;
    abort = null;
    els.generate.disabled = !pipe;
    els.cancel.hidden = true;
    progress.hidden = true;
  }
};

els.cancel.onclick = () => abort?.abort(new DOMException("Cancelled by the user", "AbortError"));

async function addPicture(image, options, secs) {
  els.empty.hidden = true;
  window.lastImage = image; // for DevTools and automated checks
  const url = URL.createObjectURL(await image.toBlob());
  const li = document.createElement("li");

  const img = document.createElement("img");
  img.src = url;
  img.alt = options.prompt;
  img.width = image.width;
  img.height = image.height;

  const title = document.createElement("div");
  title.className = "song-title";
  title.textContent = options.prompt;

  const meta = document.createElement("div");
  meta.className = "hint";
  meta.textContent = `${image.width}×${image.height} · seed ${options.seed} · ${options.num_inference_steps} steps · ${secs.toFixed(1)} s`;

  const actions = document.createElement("div");
  actions.className = "row";
  const download = document.createElement("a");
  download.href = url;
  download.download = `picture-${options.seed}.png`;
  download.textContent = "Download PNG";
  const reuse = document.createElement("button");
  reuse.type = "button";
  reuse.textContent = "Reuse settings";
  reuse.onclick = () => {
    els.prompt.value = options.prompt;
    els.size.value = `${options.width}x${options.height}`;
    els.steps.value = options.num_inference_steps;
    els.seed.value = options.seed;
    els.prompt.scrollIntoView({ behavior: "smooth", block: "center" });
  };
  actions.append(download, reuse);

  li.append(img, title, meta, actions);
  els.gallery.prepend(li);
}

async function resetAfterDeviceLoss(reason) {
  const wasOffloading = els.offload.checked;
  await pipe?.dispose().catch(() => {});
  pipe = window.pipe = null;
  bars.clear();
  els["load-progress"].replaceChildren();
  if (!reason) els.offload.checked = true;
  els.load.disabled = els.model.disabled = els.offload.disabled = false;
  els.load.textContent = "Load model";
  setStatus(reason ?? (wasOffloading
    ? "The GPU ran out of memory with one stage at a time. Try the Quick 512 size or the 1-bit model."
    : "The GPU ran out of memory. Low GPU memory mode is now on: load the model again to keep one stage on the GPU at a time."), true);
}

// ── Helpers ─────────────────────────────────────────────────────────────────

function setStatus(text, isError = false) {
  els.status.textContent = text;
  els.status.classList.toggle("error", isError);
}

function message(error) {
  return error instanceof Error ? error.message : String(error);
}

addEventListener("pagehide", () => pipe?.dispose());

describeEnvironment();
