// SPDX-FileCopyrightText: 2026 Thomas Steiner
// SPDX-License-Identifier: Apache-2.0

import { AceStepPipeline, Generator } from "@huggingface/diffusers";
import { disposeWithin, offerReload, stallMessage, watchForStall } from "../stall-watch.js";

const MODEL_ID = "ACE-Music/acestep-v15-xl-turbo-diffusers";

const PRESETS = {
  "Indie folk": ["Intimate indie folk ballad, fingerpicked acoustic guitar, warm male vocals, gentle waltz feel", 76, "D major", "3"],
  "Synthwave": ["Retro 80s synthwave, pulsing analog bass, gated reverb drums, shimmering arpeggios, dreamy female vocals", 108, "A minor", "4"],
  "Lo-fi": ["Lo-fi hip hop beat, dusty vinyl crackle, mellow Rhodes chords, laid-back boom bap drums, instrumental", 82, "F major", "4"],
  "Punk": ["Fast energetic pop punk, distorted power chords, driving drums, shouted gang vocals", 172, "E major", "4"],
  "Jazz": ["Smoky late-night jazz trio, upright bass, brushed drums, soft piano, sultry female vocals", 92, "Bb major", "4"],
  "Orchestral": ["Epic cinematic orchestral score, soaring strings, French horns, timpani, choir, instrumental", 120, "C minor", "4"],
};
const KEYS = ["C", "C#", "Db", "D", "Eb", "E", "F", "F#", "Gb", "G", "Ab", "A", "Bb", "B"]
  .flatMap((note) => [`${note} major`, `${note} minor`]);

const $ = (id) => document.getElementById(id);
const els = Object.fromEntries(
  ["load", "offload", "env", "load-progress", "song-form", "presets", "prompt", "lyrics", "duration", "duration-out",
    "bpm", "keyscale", "timesignature", "vocal_language", "steps", "seed", "dice", "generate", "cancel", "status",
    "gen-progress", "songs", "empty"].map((id) => [id, $(id)]),
);

let pipe = null;
let busy = false; // one call at a time
let abort = null;

// ── Static UI setup ─────────────────────────────────────────────────────────

for (const key of KEYS) els.keyscale.add(new Option(key, key, false, key === "D major"));

for (const [name, [prompt, bpm, key, sig]] of Object.entries(PRESETS)) {
  const chip = document.createElement("button");
  chip.type = "button";
  chip.className = "chip";
  chip.textContent = name;
  chip.onclick = () => {
    els.prompt.value = prompt;
    els.bpm.value = bpm;
    els.keyscale.value = key;
    els.timesignature.value = sig;
    if (/instrumental/i.test(prompt)) els.lyrics.value = "[Instrumental]";
  };
  els.presets.append(chip);
}

const showDuration = () => (els["duration-out"].textContent = `${els.duration.value} s`);
els.duration.oninput = showDuration;
showDuration();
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
    const maxBuf = (adapter.limits.maxBufferSize / 2 ** 30).toFixed(1);
    envItem(true, `WebGPU: ${name} (max buffer ${maxBuf} GiB)`);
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

const bars = new Map(); // component → { row, bar, label, source }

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
  els.load.disabled = true;
  els.offload.disabled = true;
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
  const started = performance.now();
  try {
    const { ok, reason } = await AceStepPipeline.checkAvailability(MODEL_ID);
    if (!ok) throw new Error(reason ?? "This device can't run the model.");
    setStatus("Loading model…");
    const lowMemory = els.offload.checked;
    pipe = await AceStepPipeline.from_pretrained(MODEL_ID, {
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
    setStatus(`Model ready in ${secs} s. Describe a song and press Generate.`);
    els.generate.disabled = false;
    console.info(`[demo] model loaded in ${secs} s`);
  } catch (error) {
    loadWatch.stop();
    if (loadStalled) return;
    els.load.disabled = false;
    els.offload.disabled = false;
    setStatus(message(error), true);
    console.error("[demo] load failed", error);
  } finally {
    busy = false;
  }
};

// ── Generating ──────────────────────────────────────────────────────────────

const STAGE_LABELS = {
  text_encoder: "Reading the style…",
  condition_encoder: "Encoding lyrics…",
  transformer: "Composing…",
  vae: "Rendering audio…",
};

els["song-form"].onsubmit = async (submitEvent) => {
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

  const options = {
    prompt: els.prompt.value.trim(),
    lyrics: els.lyrics.value,
    audio_duration: Number(els.duration.value),
    bpm: Number(els.bpm.value) || undefined,
    keyscale: els.keyscale.value,
    timesignature: els.timesignature.value,
    vocal_language: els.vocal_language.value,
    num_inference_steps: Number(els.steps.value) || 8,
  };
  const seed = Number(els.seed.value) || 0;
  const started = performance.now();
  try {
    const { audios } = await pipe({
      ...options,
      generator: new Generator().manual_seed(seed),
      signal: abort.signal,
      progress_callback: (stage, step, total) => {
        watch.progress(stage);
        if (stage === "denoise" && step !== undefined && total) {
          progress.value = step / total;
          setStatus(`Denoising step ${step} of ${total}…`);
        } else if (STAGE_LABELS[stage]) {
          setStatus(STAGE_LABELS[stage]);
        }
      },
    });
    const secs = (performance.now() - started) / 1000;
    addSong(audios[0], { ...options, seed }, secs);
    setStatus(`Done in ${secs.toFixed(1)} s (${(options.audio_duration / secs).toFixed(2)}× real time).`);
    console.info(`[demo] generated ${options.audio_duration} s of audio in ${secs.toFixed(1)} s`);
  } catch (error) {
    if (stalled) return;
    if (abort.signal.aborted) setStatus("Cancelled.");
    else if (/DEVICE_HUNG|DEVICE_RESET/i.test(message(error))) {
      // Windows resets a GPU whose work runs past its watchdog (about 2 s by default).
      console.error("[demo] run failed", error);
      await resetAfterDeviceLoss("The GPU took too long on one step, and Windows reset it. Try a shorter duration.");
    } else if (/lost its device|OutOfMemory|out of memory/i.test(message(error))) {
      // The GPU device is gone, so this pipeline can't run again. Free it and offer a lighter load.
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

function addSong(audio, options, secs) {
  els.empty.hidden = true;
  window.lastAudio = audio; // for DevTools and automated checks
  const blob = audio.toBlob();
  const url = URL.createObjectURL(blob);
  const li = document.createElement("li");
  li.className = "song";

  const title = document.createElement("div");
  title.className = "song-title";
  title.textContent = options.prompt;

  const meta = document.createElement("div");
  meta.className = "hint";
  meta.textContent = [
    `${options.audio_duration} s`, `${options.bpm ?? "?"} BPM`, options.keyscale,
    `${options.timesignature}/4`, `seed ${options.seed}`, `${options.num_inference_steps} steps`,
    `made in ${secs.toFixed(1)} s`, `${audio.sampling_rate / 1000} kHz · ${audio.channels} ch`,
  ].join(" · ");

  const player = document.createElement("audio");
  player.controls = true;
  player.src = url;

  const actions = document.createElement("div");
  actions.className = "row";
  const download = document.createElement("a");
  download.href = url;
  download.download = `song-${options.seed}.wav`;
  download.textContent = "Download WAV";
  const reuse = document.createElement("button");
  reuse.type = "button";
  reuse.textContent = "Reuse settings";
  reuse.onclick = () => {
    for (const [id, value] of Object.entries({
      prompt: options.prompt, lyrics: options.lyrics, duration: options.audio_duration, bpm: options.bpm,
      keyscale: options.keyscale, timesignature: options.timesignature, vocal_language: options.vocal_language,
      steps: options.num_inference_steps, seed: options.seed,
    })) els[id].value = value ?? "";
    showDuration();
    els.prompt.scrollIntoView({ behavior: "smooth", block: "center" });
  };
  actions.append(download, reuse);

  li.append(title, meta, player, actions);
  els.songs.prepend(li);
  player.play().catch(() => {}); // autoplay may be blocked; the controls are there
}

async function resetAfterDeviceLoss(reason) {
  const wasOffloading = els.offload.checked;
  await pipe?.dispose().catch(() => {});
  pipe = window.pipe = null;
  bars.clear();
  els["load-progress"].replaceChildren();
  if (!reason) els.offload.checked = true;
  els.offload.disabled = false;
  els.load.disabled = false;
  els.load.textContent = "Load model";
  setStatus(reason ?? (wasOffloading
    ? "The GPU ran out of memory with one stage at a time. The largest stage, the 8.3 GB transformer, needs a GPU with more memory than this one has."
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
