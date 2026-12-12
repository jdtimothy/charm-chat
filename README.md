# Charm Chat

Charm Chat is a chat app for the Muse Charm that runs a real AI language model entirely on the Charm itself. Nothing you type is sent to a server to be answered — the model lives in the app, thinks on the device, and replies right there on the little round screen, at about 7 tokens per second. It has a custom on-screen keyboard built for the Charm's small square display, a dark glass look, and settings you can adjust by tapping the Settings pill. The first time you open it, the app downloads the model (about 258 MB) and keeps it cached on the device, so after that first download it opens ready to chat and works offline.

![Charm Chat answering a question on the Muse Charm](assets/charm-chat-reply.jpg)

![The Charm Chat on-screen keyboard](assets/charm-chat-keyboard.jpg)

## What it does

- **Real conversation, on-device.** Ask questions, get jokes, riddles, tiny stories, simple math, short explanations — replies stream in word by word, and the app remembers the conversation as you go.
- **A keyboard made for the Charm.** Big glass keys that use the full width of the screen, with a numbers-and-symbols layer, shift, and backspace.
- **Two starter prompts at a time.** When the chat is empty, the app shows two friendly starter ideas picked at random from a list of ten. They disappear as soon as you start chatting, and you can turn them off in Settings.
- **Settings that remember.** Tap the Settings pill to change how much conversation the model keeps in mind (context length), how long replies can be (response length), and how creative it is (temperature). Changing one of those starts a fresh chat, because the model needs a clean start with the new settings. There's also a reset button that puts everything back to the tested defaults, and a button to clear the downloaded model if you ever want the space back.
- **A + button for a new chat.** The small + pill next to Settings wipes the conversation on screen and starts over.

## The model

Charm Chat uses **LFM2.5-350M**, a small language model made by [Liquid AI](https://www.liquid.ai), in the ONNX form published by the onnx-community on Hugging Face ([onnx-community/LFM2.5-350M-ONNX](https://huggingface.co/onnx-community/LFM2.5-350M-ONNX)). The app downloads the model from Hugging Face the first time it opens (about 258 MB, in the 4-bit "q4" size) and caches it in the browser on the device, so it only downloads once. It runs in the browser using WebGPU through Transformers.js.

The model is **not** covered by this repo's MIT license. LFM2.5-350M is Liquid AI's model, released under Liquid AI's own **LFM 1.0 license** — see the [model card](https://huggingface.co/LiquidAI/LFM2.5-350M) for the exact terms before using the model in your own project. Thank you to Liquid AI for making a model small and good enough to chat with on a device like this.

## Building your own

This repo contains the full source of the app as a Muse Space (a React client, a small server for saving settings and chat history, and the database migrations). If you use Muse, the easiest path is:

1. Send your Muse this repo's link.
2. Tell it: **"Build Charm Chat for my Muse Charm, following the AGENTS.md in this repo."**

The [AGENTS.md](AGENTS.md) file explains the whole build to an AI agent — the model setup, the settings, the screen layout, and the handful of hard-won fixes that make the model actually behave on the Charm. For the general Muse Charm screen rules (safe areas, the camera notch, sizes), see the companion guide repo: [muse-charm-apps-demo](https://github.com/jdtimothy/muse-charm-apps-demo).

## Files

- `client/` — the app itself: the chat screen, keyboard, and model code (`client/src/App.tsx` is the main file), plus a small Markdown renderer for the model's replies.
- `server/` — the Space's server actions: saving settings, storing chat exchanges and run logs.
- `drizzle/` — the database migrations for those tables.
- `assets/` — the photos above.

## License

The code in this repo is released under the **MIT License** — see [LICENSE](LICENSE). Copyright (c) 2026 Joshua Timothy.

The LFM2.5-350M model is a separate work by Liquid AI under its own license (see "The model" above); the MIT license here does not apply to the model, which the app downloads from Hugging Face on first use.

## Credits

- **Glass design** — the frosted-glass look of the app's panels, bubbles, and keys is adapted from the liquid-glass treatment by Bilal Gursen ([bilalgursen/liquid-glass](https://github.com/bilalgursen/liquid-glass), MIT), first tried here on a finance dashboard and then used in this app.
- **LFM2.5-350M** — by Liquid AI; see "The model" above.
