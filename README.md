# Diffusers.js demos

Small demos of [Diffusers.js](https://github.com/huggingface/diffusers.js), which runs diffusion models locally in the browser on WebGPU. Try them at **https://tomayac.github.io/diffusers.js-demos/**.

- **[Picture Sketch](image/)** generates an image from a prompt with Bonsai Image (2-bit or 1-bit, about 4 GB).
- **[Song Sketch](music/)** writes a song from a style and lyrics with ACE-Step 1.5 (about 11 GB).
- **[Sharpen](upscale/)** upscales a picture 1×, 2×, or 4× with Kandinsky ImageSR 2.0 from a GGUF file (about 4.4 GB).

The models download once on first use. They need Chrome or Edge and a GPU with enough memory: on a laptop with shared graphics memory, start with Picture Sketch at a small size. Each demo watches for a stalled GPU and stops the run after a few minutes without progress.

The landing page is generated from the demo folders by [`scripts/build-index.mjs`](scripts/build-index.mjs) on every push. To try it locally, run `node scripts/build-index.mjs` and serve the folder, for example with `npx serve`.

Licensed under [Apache-2.0](LICENSE).
