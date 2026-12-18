// SPDX-FileCopyrightText: 2026 Thomas Steiner
// SPDX-License-Identifier: Apache-2.0

// Stall detection for the demos. When the GPU runs out of memory on a machine whose GPU shares
// system RAM, the browser's GPU process can stop making progress without losing the device. The
// pipeline call then never settles, no error reaches the page, and the memory it holds can starve
// the rest of the system until it freezes. A timer that every progress event resets is the only
// signal the page gets, so each load and each run is watched with one.

/** How long a stage may go without a progress event before it counts as stalled. */
export const STALL_MINUTES = 3;

/**
 * Starts watching. Call `progress(stage)` on every progress event and `stop()` when the work
 * settles. After `minutes` without progress, `onStall(stage, seconds)` runs once. Background tabs
 * throttle timers to about once a minute, which still catches a stall within a few minutes.
 */
export function watchForStall(onStall, minutes = STALL_MINUTES) {
  let last = performance.now();
  let stage = "start";
  const timer = setInterval(() => {
    const idle = performance.now() - last;
    if (idle < minutes * 60e3) return;
    clearInterval(timer);
    onStall(stage, Math.round(idle / 1000));
  }, 5000);
  return {
    progress(name) {
      last = performance.now();
      if (name) stage = name;
    },
    stop() {
      clearInterval(timer);
    },
  };
}

/** `pipe.dispose()`, given up on after `ms`, since a stuck GPU process may never answer. Resolves to whether it finished. */
export function disposeWithin(pipe, ms = 15000) {
  return Promise.race([
    pipe.dispose().then(() => true, () => true),
    new Promise((resolve) => setTimeout(() => resolve(false), ms)),
  ]);
}

/** The message for a stall, depending on whether the GPU memory could be freed. */
export function stallMessage(what, stage, seconds, freed) {
  const head = `No progress for ${Math.round(seconds / 60)} minutes while ${what} (${stage}), so it was stopped.`;
  return freed
    ? `${head} The GPU is probably out of memory. Reload the page, then try a smaller size or the low GPU memory mode.`
    : `${head} The GPU did not respond when asked to free its memory. Close this tab now: a stuck GPU can freeze the whole computer.`;
}

/** A button after `anchor` that reloads the page, which releases this tab's GPU device. */
export function offerReload(anchor) {
  if (document.getElementById("reload")) return;
  const button = document.createElement("button");
  button.id = "reload";
  button.type = "button";
  button.className = "primary";
  button.textContent = "Reload page";
  button.onclick = () => location.reload();
  anchor.after(button);
}
