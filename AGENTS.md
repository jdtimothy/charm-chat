# AGENTS.md — How to build Charm Chat

**You are rebuilding Charm Chat, a chat app for the Muse Charm that runs Liquid AI's LFM2.5-350M language model entirely on-device in the Charm's browser (WebGPU + Transformers.js). Build it as a full Muse Space using the source in this repo. Do not redesign it — recreate it as it stands, then let the owner ask for changes.**

## Quick start

1. Create a full-stack Muse Space (TypeScript runtime) using this repo's layout: `space.json`, `client/`, `server/`, `drizzle/`.
2. Use the client and server source as provided. The main file is `client/src/App.tsx`; `client/src/Markdown.tsx` renders the model's replies, `client/src/spaceTarget.ts` handles Charm layout detection, `server/src/actions.ts` + `schema.ts` and the `drizzle/` migrations provide settings persistence and server-side storage of chat exchanges and run logs.
3. Present the finished Space's card to the user so they can open it on their Charm. You cannot open it on the Charm for them.
4. Tell the user the first open downloads the model (~258 MB) and that on-device confirmation is the real test — a desktop preview can't exercise WebGPU generation.

For the general Muse Charm screen rules (480×480 stage, safe box, camera notch, type and tap minimums), also follow the companion guide repo, muse-charm-apps-demo, if the user has it. The notes below are the Charm Chat–specific facts that took real on-device trial and error to learn — do not "fix" them away.

## The model setup (this exact combination works — others didn't)

- Model: `onnx-community/LFM2.5-350M-ONNX` (Liquid AI's LFM2.5-350M, ONNX conversion by onnx-community). It is Liquid AI's model under the LFM 1.0 license — not MIT, and not yours to relicense. The app downloads it from Hugging Face on first use and caches it in the browser; it is never bundled into the Space.
- Library: **Transformers.js 4.3.0**. Version 3.5.2 fails with "Unsupported model type: lfm2" — do not downgrade.
- Device/dtype: WebGPU first with dtype `q4`; WASM with fp32 is the fallback path.
- Prompting: use the tokenizer's own chat template (`apply_chat_template`) — the 350M weights ship a ChatML template and are chat-tuned. Prompting it as a raw base model gives bad output.
- Decoding: **sampling, not greedy.** Greedy decoding collapses into one repeated token on this device. Use temperature 0.7, top-p 0.9, repetition_penalty 1.15 as the defaults.
- Stop behaviour: pass both EOS ids explicitly as `eos_token_id`, or generation runs past the end of the reply and leaks transcript scaffolding ("user / assistant" lines) into the bubble. Also keep the defensive cleanup that strips any leaked role lines before rendering and before storing, and the repetition guard that stops generation if the same token repeats 3 times in a row.
- Reply cleanup for display only: unwrap LaTeX like `\boxed{108}` to `108` and `\frac{a}{b}` to `a/b` before rendering. Store the raw text server-side; clean only what's shown.
- Replies render through the small Markdown renderer in `Markdown.tsx` (headings, bold/italic, lists, inline code, code blocks). Numbered lists: group consecutive numbered items into one list numbered by position — the model writes "loose" lists with blank lines between items, and a naive parser restarts every item at "1."

## Context and reply length

- Context is fitted by real token count with the tokenizer, not by counting messages. Default budget: **4,062 tokens** total (the model's own default is 32,768 and its max is 128K, but 4,062 is the tested sweet spot on the Charm's ~4 GB of memory). Keep as much history as fits with the reply budget reserved; drop the oldest turns only near the limit; trim a single oversized message from its oldest part rather than failing.
- Default reply cap: **1,024 tokens**. Generation should keep going until the reply is actually done (natural EOS), not stop at a small fixed count.
- The on-screen history and the server-side transcript always keep the full conversation — trimming only affects what is sent to the model.

## Settings (persisted server-side via getSettings/saveSettings)

| Setting | Options | Default |
|---|---|---|
| Context length | 2,048 / 4,062 / 8,192 / 16,384 | 4,062 |
| Response length | 256 / 512 / 1,024 / 2,048 | 1,024 |
| Temperature | 0.3 / 0.7 / 1.0 | 0.7 |
| Starter prompts | On / Off | On |

- Changing context length, response length, or temperature **clears the live chat** and starts a fresh context (stored history is not deleted). Re-selecting the same value does not clear. The starter-prompts toggle and cache clearing do not clear.
- Reset restores the defaults above. Top-p 0.9 and repetition penalty 1.15 are fixed, not user settings.
- Starter prompts: a pool of 10 short prompts ("Tell me a joke", "Tell me a fun fact", "Write a haiku about snow", "Why is the sky blue?", "Give me a riddle", "Tell me a tiny story", "Teach me a new word", "Translate 'thank you' into Spanish", "Give me a tongue twister", "What is 12 times 9?"). Show exactly 2, chosen at random, only while the conversation is empty.
- Settings also shows the model cache size (Cache Storage + `navigator.storage.estimate()`) with a "Clear cached models" button that deletes only this app's cached weights and reports how much was freed. Stored settings, exchanges, and logs live server-side and are not touched by cache clearing.

## Charm layout and behaviour rules

- Dark-black liquid-glass design; declare `color-scheme: dark only` (the Charm is locked to dark mode and force-darkens undeclared pages).
- The layout adapts: Charm layout is selected by the `#hatch_target=charm` URL hash **or** a 480×480 viewport, over fluid/flex CSS so the same app stretches sensibly on a phone.
- Header: a Settings pill and a small round "+" (new chat) pill sit high on the left beside the camera notch; the model name and status sit on the right. There is no app title in the header.
- The on-screen keyboard uses the **full width** of the screen on the Charm (it's mid-screen, so the corner curve doesn't clip the keys); the input bar and starter chips stay inside the 48px safe box so nothing slides under the rounded corners.
- No microphone input: the Charm's WebView does not expose the mic to web apps. Don't add a mic button.
- No download or copy buttons: on the Charm those don't reach the user. Anything the app needs to keep (settings, transcripts, logs) is stored server-side through the Space's own actions.
- Inference is fully on-device: model weights, generation, and the chat UI all run on the Charm. The server only stores settings, exchanges, and logs.

## Do not substitute the bigger model

LFM3-1.7B was tested on the Charm and freezes at pipeline build — a memory wall on the 4 GB device (its ~1.09 GB of weights download fine, then session creation never completes). The 350M is the Charm's model. It runs at roughly 7 tokens/second on-device, which is comfortable for chat.

## License

The code in this repo is MIT (see LICENSE, Copyright (c) 2026 Joshua Timothy). The LFM2.5-350M model remains under Liquid AI's LFM 1.0 license; credit Liquid AI and link the model card (https://huggingface.co/LiquidAI/LFM2.5-350M) wherever you describe the model. The glass styling is adapted from Bilal Gursen's liquid-glass treatment (https://github.com/bilalgursen/liquid-glass, MIT) — keep that credit in the README.
