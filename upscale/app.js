// SPDX-FileCopyrightText: 2026 Thomas Steiner
// SPDX-License-Identifier: Apache-2.0

import { KandinskyImageSRModularPipeline, SUPPORTED_MODELS } from "@huggingface/diffusers";
import { disposeWithin, offerReload, stallMessage, watchForStall } from "../stall-watch.js";

const MODEL_ID = "kandinskylab/Kandinsky-ImageSR-2.0-GGUF";

const $ = (id) => document.getElementById(id);
const els = Object.fromEntries(
  ["load", "gguf", "offload", "env", "load-progress", "drop", "file", "upscale-form", "factor", "creativity",
    "creativity-out", "input-size", "run", "cancel", "status", "run-progress", "empty", "compare", "before", "after",
    "split", "result-actions", "download", "result-meta"].map((id) => [id, $(id)]),
);

let pipe = null;
let picture = null; // { imageData, url }
let busy = false; // one call at a time
let abort = null;

// ── Static UI setup ─────────────────────────────────────────────────────────

// The allowed GGUF files come from the library, the first being the default.
for (const file of SUPPORTED_MODELS[MODEL_ID]?.gguf ?? []) els.gguf.add(new Option(file, file));

els.creativity.oninput = () => (els["creativity-out"].textContent = els.creativity.value);
els.split.oninput = () => els.compare.style.setProperty("--split", `${els.split.value}%`);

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

// ── Picking a picture ───────────────────────────────────────────────────────

/** Reads any image Blob into `ImageData`, which the pipeline takes as an `ImageLike`. */
async function setPicture(blob) {
  const bitmap = await createImageBitmap(blob);
  const context = new OffscreenCanvas(bitmap.width, bitmap.height).getContext("2d");
  if (!context) throw new Error("Could not create a 2D canvas context");
  context.drawImage(bitmap, 0, 0);
  if (picture) URL.revokeObjectURL(picture.url);
  picture = { imageData: context.getImageData(0, 0, bitmap.width, bitmap.height), url: URL.createObjectURL(blob) };
  bitmap.close();
  els["input-size"].textContent = `${picture.imageData.width}×${picture.imageData.height}`;
  els.drop.querySelector("span").textContent = "Picture ready. Drop, paste, or click to choose another.";
  updateRunButton();
}
window.setPicture = setPicture; // for DevTools and automated checks

els.file.onchange = () => els.file.files[0] && setPicture(els.file.files[0]).catch(showError);
els.drop.ondragover = (event) => {
  event.preventDefault();
  els.drop.classList.add("over");
};
els.drop.ondragleave = () => els.drop.classList.remove("over");
els.drop.ondrop = (event) => {
  event.preventDefault();
  els.drop.classList.remove("over");
  const file = [...event.dataTransfer.files].find((f) => f.type.startsWith("image/"));
  if (file) setPicture(file).catch(showError);
};
addEventListener("paste", (event) => {
  const file = [...(event.clipboardData?.files ?? [])].find((f) => f.type.startsWith("image/"));
  if (file) setPicture(file).catch(showError);
});

function updateRunButton() {
  els.run.disabled = !pipe || !picture || busy;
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
  const { phase, component = "model", loaded, total, fromCache, wallMs } = event;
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
    entry.bar.value = loaded / total;
    entry.label.textContent = `${gb(loaded)} / ${gb(total)}${fromCache ? " · cache" : ""}`;
  } else {
    entry.bar.removeAttribute("value"); // indeterminate
    entry.label.textContent = phase === "open" ? "opening…" : "loading…";
  }
}

els.load.onclick = async () => {
  if (busy) return;
  busy = true;
  els.load.disabled = els.gguf.disabled = els.offload.disabled = true;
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
  const gguf_file = els.gguf.value;
  const started = performance.now();
  try {
    const { ok, reason } = await KandinskyImageSRModularPipeline.checkAvailability(MODEL_ID, { gguf_file });
    if (!ok) throw new Error(reason ?? "This device can't run the model.");
    setStatus("Loading model…");
    const lowMemory = els.offload.checked;
    pipe = await KandinskyImageSRModularPipeline.from_pretrained(MODEL_ID, {
      gguf_file,
      dtype: "bfloat16", // the autoencoder computes in float16 on WebGPU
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
    setStatus(`Model ready in ${secs} s.${picture ? "" : " Pick a picture to upscale."}`);
    console.info(`[demo] model loaded in ${secs} s`);
  } catch (error) {
    loadWatch.stop();
    if (loadStalled) return;
    els.load.disabled = els.gguf.disabled = els.offload.disabled = false;
    showError(error);
    console.error("[demo] load failed", error);
  } finally {
    busy = false;
    updateRunButton();
  }
};

// ── Upscaling ───────────────────────────────────────────────────────────────

els["upscale-form"].onsubmit = async (submitEvent) => {
  submitEvent.preventDefault();
  if (!pipe || !picture || busy) return;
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
  updateRunButton();
  els.cancel.hidden = false;
  const progress = els["run-progress"];
  progress.hidden = false;
  progress.value = 0;

  const upscale_factor = Number(els.factor.value);
  const creativity = Number(els.creativity.value);
  const started = performance.now();
  try {
    const [upscaled] = await pipe({
      image: picture.imageData,
      upscale_factor,
      creativity,
      signal: abort.signal,
      progress_callback: (stage, step, total) => {
        watch.progress(stage);
        if (stage === "denoise" && step !== undefined && total) {
          progress.value = step / total;
          setStatus(`Tile ${step} of ${total}…`);
        } else if (stage === "vae_encoder") setStatus("Encoding…");
        else if (stage === "transformer") setStatus("Sharpening…");
        else if (stage === "vae") setStatus("Decoding…");
      },
    });
    const secs = (performance.now() - started) / 1000;
    await showResult(upscaled, { upscale_factor, creativity }, secs);
    setStatus(`Done in ${secs.toFixed(1)} s.`);
    console.info(`[demo] upscaled to ${upscaled.width}×${upscaled.height} in ${secs.toFixed(1)} s`);
  } catch (error) {
    if (stalled) return;
    if (abort.signal.aborted) setStatus("Cancelled.");
    else if (/DEVICE_HUNG|DEVICE_RESET/i.test(message(error))) {
      // Windows resets a GPU whose work runs past its watchdog (about 2 s by default).
      console.error("[demo] run failed", error);
      await resetAfterDeviceLoss("The GPU took too long on one step, and Windows reset it. Try a smaller picture or a lower factor.");
    } else if (/lost its device|OutOfMemory|out of memory/i.test(message(error))) {
      console.error("[demo] upscale failed", error);
      await resetAfterDeviceLoss();
    } else {
      showError(error);
      console.error("[demo] upscale failed", error);
    }
  } finally {
    watch.stop();
    busy = false;
    abort = null;
    els.cancel.hidden = true;
    progress.hidden = true;
    updateRunButton();
  }
};

els.cancel.onclick = () => abort?.abort(new DOMException("Cancelled by the user", "AbortError"));

async function showResult(image, options, secs) {
  window.lastImage = image; // for DevTools and automated checks
  const url = URL.createObjectURL(await image.toBlob());
  if (els.after.src) URL.revokeObjectURL(els.after.src);
  els.after.src = url;
  els.after.width = image.width;
  els.after.height = image.height;
  els.before.src = picture.url;
  els.empty.hidden = true;
  els.compare.hidden = false;
  els["result-actions"].hidden = false;
  els.download.href = url;
  els["result-meta"].textContent =
    `${picture.imageData.width}×${picture.imageData.height} → ${image.width}×${image.height} · ${options.upscale_factor}× · creativity ${options.creativity} · ${secs.toFixed(1)} s`;
}

async function resetAfterDeviceLoss(reason) {
  const wasOffloading = els.offload.checked;
  await pipe?.dispose().catch(() => {});
  pipe = window.pipe = null;
  bars.clear();
  els["load-progress"].replaceChildren();
  if (!reason) els.offload.checked = true;
  els.load.disabled = els.gguf.disabled = els.offload.disabled = false;
  els.load.textContent = "Load model";
  setStatus(reason ?? (wasOffloading
    ? "The GPU ran out of memory with one stage at a time. Try a smaller picture or a lower factor."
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

function showError(error) {
  setStatus(message(error), true);
}

addEventListener("pagehide", () => pipe?.dispose());

describeEnvironment();
