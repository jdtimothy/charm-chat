import { useEffect, useRef, useState } from "react";
import {
ArrowBigUp,
Delete,
Keyboard as KeyboardIcon,
Loader2,
Plus,
RotateCcw,
Send,
Settings as SettingsIcon,
Trash2,
X,
} from "lucide-react";
import { api } from "./api";
import { MarkdownText } from "./Markdown";
import { spaceTarget } from "./spaceTarget";

/* ================= model / engine (proven config) =================
   The exact setup that generated on Joshua's Charm on Dec 11, 2026,
   carried over from the LFM2.5-350M test app: onnx-community/
   LFM2.5-350M-ONNX (LiquidAI's chat-tuned 350M weights) via
   Transformers.js 4.3.0 from CDN, WebGPU with dtype q4, prompts built
   through the model's own ChatML chat template, and sampling instead
   of greedy decoding (greedy is what collapsed the early runs into
   token loops). */

const MODEL_ID = "onnx-community/LFM2.5-350M-ONNX";
const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.0/+esm";
/* Top-p and repetition penalty are NOT user settings — they stay at
   the tested values in every generation call; the Settings panel's
   Reset button merely reaffirms them alongside the user settings. */
const TOP_P = 0.9;
const REPETITION_PENALTY = 1.15;
const DRAFT_MAX = 500;

/* ---- user settings (Settings panel, persisted server-side) ----
   Context length, response length, and temperature are adjustable in
   the Settings panel and persisted via the getSettings / saveSettings
   actions, so they survive reloads. They are read at send() time, so a
   change takes effect on the NEXT message — no reload needed. The
   defaults below are the working tested configuration, and the same
   values the Reset button restores. */
interface ChatSettings {
  contextTokens: 2048 | 4062 | 8192 | 16384;
  maxNewTokens: 256 | 512 | 1024 | 2048;
  temperature: 0.3 | 0.7 | 1;
  starterPrompts: boolean;
}

const DEFAULT_SETTINGS: ChatSettings = {
  contextTokens: 4062,
  maxNewTokens: 1024,
  temperature: 0.7,
  starterPrompts: true,
};

const CONTEXT_PRESETS = [2048, 4062, 8192, 16384] as const;
const RESPONSE_PRESETS = [256, 512, 1024, 2048] as const;
const TEMPERATURE_PRESETS = [
  { label: "Low", value: 0.3 },
  { label: "Balanced", value: 0.7 },
  { label: "Creative", value: 1 },
] as const;

/* Starter prompt pool: on each launch exactly 2 are picked at random
   and shown as chips above the input bar — only while the conversation
   is empty, and only when the Starter prompts setting is on. */
const STARTER_POOL = [
  "Tell me a joke",
  "Tell me a fun fact",
  "Write a haiku about snow",
  "Why is the sky blue?",
  "Give me a riddle",
  "Tell me a tiny story",
  "Teach me a new word",
  "Translate 'thank you' into Spanish",
  "Give me a tongue twister",
  "What is 12 times 9?",
] as const;

function pickStarters(): string[] {
  const pool = [...STARTER_POOL];
  const picks: string[] = [];
  while (picks.length < 2 && pool.length > 0) {
    const idx = Math.floor(Math.random() * pool.length);
    const [pick] = pool.splice(idx, 1);
    if (pick) picks.push(pick);
  }
  return picks;
}

/* Verification-only sample mode: opened with ?sample=1, the chat is
   seeded with canned exchanges (a Markdown water-cycle answer in the
   model's style, plus one plain reply) and the model load is skipped,
   so the bubble renderer and the draft field can be exercised in a
   sandbox where the on-device model can't run. ?sample=empty skips
   the model load too but starts with NO messages, so the fresh-open
   empty state (the 2 starter chips, no bubbles) can be exercised; in
   sample mode send() answers with a canned reply instead of the
   model, so the first-send transition (chips disappearing for good)
   is verifiable too. Normal opens never pass the parameter and are
   unaffected. */
const SAMPLE_PARAM =
  typeof window !== "undefined" ? new URLSearchParams(window.location.search).get("sample") : null;
const SAMPLE_MODE = SAMPLE_PARAM !== null;
const SAMPLE_EMPTY = SAMPLE_PARAM === "empty";

const SAMPLE_MESSAGES: ChatMsg[] = [
  { id: 1, role: "user", text: "Explain the water cycle" },
  {
    id: 2,
    role: "assistant",
    tokens: 96,
    tps: 7.4,
    text: [
      "## The Water Cycle",
      "",
      "The water cycle is how water moves between the Earth and the sky. It has four main stages:",
      "",
      "- **Evaporation** — the sun heats water in oceans, lakes, and rivers, turning it into vapor.",
      "- **Condensation** — the vapor cools high up and forms clouds.",
      "- **Precipitation** — water falls back down as rain or snow.",
      "- **Collection** — water gathers in rivers, lakes, and underground stores.",
      "",
      "Then the cycle starts *again*. Scientists write water as `H2O`, and the whole loop is powered by the **sun**.",
    ].join("\n"),
  },
  { id: 3, role: "user", text: "Tell me a joke" },
  {
    id: 4,
    role: "assistant",
    tokens: 36,
    tps: 6.9,
    text: "Sure! Why do programmers prefer dark mode? Because light attracts bugs.",
  },
  { id: 5, role: "user", text: "Tell me about the ocean" },
  {
    id: 6,
    role: "assistant",
    tokens: 1024,
    tps: 7.1,
    cutOff: true,
    text: "The ocean covers most of the Earth's surface. Its deepest point is the Mariana Trench, and below the sunlight zone the water grows colder and darker until",
  },
  /* Numbered-list verification cases (added with the ordered-list
     grouping fix): (a) a loose list whose source lines are all "1.",
     blank-line separated, must still render 1, 2, 3, 4; (b) a tight
     list written 1., 2., 3., 4. renders the same; (c) two numbered
     lists separated by a paragraph each restart at 1. */
  { id: 7, role: "user", text: "List the water cycle steps" },
  {
    id: 8,
    role: "assistant",
    tokens: 88,
    tps: 7.3,
    text: [
      "Here are the steps:",
      "",
      "1. **Evaporation** — water from oceans and lakes turns into vapor.",
      "",
      "1. **Condensation** — the vapor cools and forms clouds.",
      "",
      "1. **Precipitation** — water falls back down as rain or snow.",
      "",
      "1. **Transpiration** — plants release vapor from their leaves.",
    ].join("\n"),
  },
  { id: 9, role: "user", text: "Count to four" },
  {
    id: 10,
    role: "assistant",
    tokens: 24,
    tps: 7.6,
    text: ["Counting:", "", "1. One", "2. Two", "3. Three", "4. Four"].join("\n"),
  },
  { id: 11, role: "user", text: "Give me two short lists" },
  {
    id: 12,
    role: "assistant",
    tokens: 41,
    tps: 7.2,
    text: [
      "First, the Greek letters:",
      "",
      "1. Alpha",
      "2. Beta",
      "",
      "Now a second list, after this paragraph, starting over:",
      "",
      "1. Gamma",
      "2. Delta",
    ].join("\n"),
  },
];

type LoadPhase = "loading" | "ready" | "failed";
type StepStatus = "started" | "passed" | "failed" | "info";
type LogFn = (step: string, status: StepStatus, detail: string) => Promise<void>;

interface ChatMsg {
  id: number;
  role: "user" | "assistant" | "error";
  text: string;
  tokens?: number;
  tps?: number;
  /* True when generation stopped on the token budget rather than a
     natural end — the bubble shows a quiet "cut off" hint. */
  cutOff?: boolean;
}

interface LoadProgress {
  loaded: number;
  total: number;
  stepLabel: string;
}

/* ---- Transformers.js minimal surface (loaded at runtime from CDN) ---- */

interface ProgressInfo {
  status: string;
  file?: string;
  loaded?: number;
  total?: number;
}

interface ChatTemplateMessage {
  role: string;
  content: string;
}

interface TokenizerLike {
  decode?: (ids: Array<bigint | number>, opts?: Record<string, unknown>) => string;
  encode?: (text: string, addSpecialTokens?: boolean) => Array<bigint | number>;
  apply_chat_template?: (messages: ChatTemplateMessage[], opts?: Record<string, unknown>) => string;
  eos_token_id?: number | number[];
}

type GeneratorFn = ((
  text: string,
  opts: Record<string, unknown>,
) => Promise<Array<{ generated_text: string }>>) & {
  tokenizer: TokenizerLike;
  dispose?: () => Promise<void>;
};

interface TransformersModule {
  pipeline: (task: string, model: string, opts: Record<string, unknown>) => Promise<GeneratorFn>;
  TextStreamer: new (
    tokenizer: unknown,
    opts: {
      skip_prompt?: boolean;
      skip_special_tokens?: boolean;
      callback_function?: (text: string) => void;
      token_callback_function?: (ids: Array<bigint | number>) => void;
    },
  ) => unknown;
  env: {
    allowLocalModels: boolean;
    useBrowserCache: boolean;
    backends: { onnx: { wasm: { numThreads: number } } };
  };
}

// The runtime is fetched from the CDN on the device, never bundled: the
// specifier is a plain variable so the bundler leaves the import to the
// browser.
async function loadTransformers(): Promise<TransformersModule> {
  const url: string = TRANSFORMERS_URL;
  return (await import(/* @vite-ignore */ url)) as TransformersModule;
}

/* Wrap the conversation in the model's own chat template (ChatML:
   <|im_start|>user … <|im_end|> <|im_start|>assistant), exactly the
   format the chat-tuned weights were trained on. A tokenizer with no
   chat template is a hard failure — silently falling back to a raw
   completion prompt would recreate the degenerate runs the test app
   diagnosed. */
function templatedChatPrompt(tokenizer: unknown, messages: ChatTemplateMessage[]): string {
  const tok = tokenizer as TokenizerLike;
  if (typeof tok.apply_chat_template !== "function") {
    throw new Error("Tokenizer exposes no apply_chat_template — cannot prompt the chat-tuned model in chat format");
  }
  const text = tok.apply_chat_template(messages, {
    tokenize: false,
    add_generation_prompt: true,
  });
  if (typeof text !== "string" || !text) {
    throw new Error("The chat template produced no prompt text");
  }
  return text;
}

/* Real token count of a text under the loaded tokenizer — the same
   tokenizer that tokenizes the prompt for generation, so the count is
   exact, not a character estimate. Prefers the tokenizer's encode();
   falls back to calling the tokenizer and reading input_ids (array or
   Tensor-like). The prompt is templated with add_special_tokens: false
   at generation time, so counts here exclude special tokens too and
   the template's own BOS is part of the templated text being counted. */
function countTokens(tokenizer: unknown, text: string): number {
  const tok = tokenizer as TokenizerLike;
  if (typeof tok.encode === "function") {
    return tok.encode(text, false).length;
  }
  const callable = tokenizer as (
    t: string,
    opts?: Record<string, unknown>,
  ) => { input_ids?: unknown } | null;
  if (typeof callable === "function") {
    const out = callable(text, { add_special_tokens: false });
    const ids = out?.input_ids;
    if (Array.isArray(ids)) return ids.length;
    if (ids && typeof ids === "object") {
      const rec = ids as { data?: ArrayLike<unknown>; length?: unknown };
      if (rec.data && typeof rec.data.length === "number") return rec.data.length;
      if (typeof rec.length === "number") return rec.length;
    }
  }
  throw new Error("Tokenizer exposes no way to count tokens — cannot fit the prompt to the context budget");
}

interface FittedPrompt {
  prompt: string;
  promptTokens: number;
  exchangesKept: number;
  exchangesTotal: number;
  truncatedCurrent: boolean;
}

/* Build the generation prompt from as much conversation history as
   fits the context budget: prompt tokens + maxNewTokens ≤
   contextBudget, both from the user's current settings (read at send
   time, so a Settings change re-fits history on the next send).
   `convo` is the full conversation (user / assistant messages only)
   ending with the current user message. Trimming drops ONLY the
   oldest exchanges (a user turn plus the assistant reply that
   followed it), keeping the newest; the current user message is never
   dropped — if it alone overflows the budget, its oldest tokens are
   cut and the newest part is kept. Trimming applies only to this
   prompt string; the caller's history is untouched. */
function fitPromptToBudget(
  tokenizer: unknown,
  convo: ChatTemplateMessage[],
  contextBudget: number,
  maxNewTokens: number,
): FittedPrompt {
  const promptLimit = contextBudget - maxNewTokens;
  const current = convo[convo.length - 1];
  if (!current) throw new Error("No current message to build a prompt from");
  // Group everything before the current message into exchanges.
  const exchanges: ChatTemplateMessage[][] = [];
  for (const m of convo.slice(0, -1)) {
    const last = exchanges[exchanges.length - 1];
    if (m.role === "user" || !last) exchanges.push([m]);
    else last.push(m);
  }
  let kept = exchanges.length;
  const buildPrompt = (n: number, cur: ChatTemplateMessage): string =>
    templatedChatPrompt(tokenizer, [...exchanges.slice(exchanges.length - n).flat(), cur]);
  let prompt = buildPrompt(kept, current);
  let promptTokens = countTokens(tokenizer, prompt);
  while (promptTokens > promptLimit && kept > 0) {
    kept -= 1;
    prompt = buildPrompt(kept, current);
    promptTokens = countTokens(tokenizer, prompt);
  }
  let truncatedCurrent = false;
  if (promptTokens > promptLimit) {
    /* The current message alone exceeds the budget: keep its newest
       tokens. The template overhead is measured with an empty current
       message; the final prompt is recounted for real afterwards. */
    const overhead = countTokens(tokenizer, templatedChatPrompt(tokenizer, [{ ...current, content: "" }]));
    const allowed = Math.max(1, promptLimit - overhead);
    const tok = tokenizer as TokenizerLike;
    if (typeof tok.encode === "function" && typeof tok.decode === "function") {
      const ids = tok.encode(current.content, false);
      if (ids.length > allowed) {
        const tailText = tok.decode(ids.slice(ids.length - allowed), { skip_special_tokens: true });
        prompt = buildPrompt(0, { ...current, content: tailText });
        promptTokens = countTokens(tokenizer, prompt);
        truncatedCurrent = true;
      }
    }
  }
  return { prompt, promptTokens, exchangesKept: kept, exchangesTotal: exchanges.length, truncatedCurrent };
}

/* ---- generation guard: exact token counting + repetition stop ----
   Copied from the test app. The streamer's token callback sees every
   sampled token id, so the count is exact; the stopping criterion
   halts generation the step a token repeats 3 times in a row. EOS
   needs no guard — the model's generation config already stops there. */
interface GenGuard {
  criterion: (inputIds: Array<Array<bigint | number>>) => boolean[];
  tokenCallback: (ids: Array<bigint | number>) => void;
  readonly count: number;
  readonly firstTokenAt: number;
  readonly repetition: string | null;
  readonly lastTokenId: string | null;
}

function makeGenGuard(decodeToken: (id: bigint | number) => string): GenGuard {
  let count = 0;
  let firstTokenAt = 0;
  let lastId: string | null = null;
  let runLength = 0;
  let repetition: string | null = null;
  return {
    criterion: () => [repetition !== null],
    tokenCallback: (ids) => {
      for (const id of ids) {
        if (!firstTokenAt) firstTokenAt = performance.now();
        count += 1;
        const key = String(id);
        runLength = key === lastId ? runLength + 1 : 1;
        lastId = key;
        if (runLength >= 3 && repetition === null) {
          try {
            repetition = decodeToken(id) || `token ${key}`;
          } catch {
            repetition = `token ${key}`;
          }
        }
      }
    },
    get count() {
      return count;
    },
    get firstTokenAt() {
      return firstTokenAt;
    },
    get repetition() {
      return repetition;
    },
    get lastTokenId() {
      return lastId;
    },
  };
}

function decodeWith(tokenizer: unknown, id: bigint | number): string {
  const tok = tokenizer as TokenizerLike;
  if (typeof tok.decode !== "function") return "";
  return tok.decode([id], { skip_special_tokens: false });
}

/* Scaffolding cleanup for generated reply text. On device the decoded
   output once replayed the whole templated conversation into the
   bubble — "user\nTell me a joke\nassistant\nSure! …" — because the
   prompt wasn't skipped cleanly and generation ran past the turn end.
   This strips that scaffolding so only the assistant's own reply
   remains: raw <|im_start|> / <|im_end|> markers are removed, a leaked
   user-turn echo before the assistant role line is dropped, a bare
   leading "assistant" label is stripped, and anything from a
   fabricated next "user" turn onward is cut. Applied to the reply
   before BOTH rendering and server-side storage, so the stored
   exchange matches what the bubble shows. */
export function cleanReplyText(raw: string): string {
  let out = raw.replace(/<\|im_start\|>/g, "").replace(/<\|im_end\|>/g, "");
  // Leaked transcript echo: the text opens with a user turn — the reply
  // is only what follows the assistant role line (nothing, if the model
  // never got there).
  if (/^\s*user\s*\n/.test(out)) {
    const m = /\n\s*assistant\s*\n/.exec(out) ?? /^\s*assistant\s*\n/.exec(out);
    out = m ? out.slice(m.index + m[0].length) : "";
  }
  // A bare leading "assistant" label line (or "assistant:" prefix).
  out = out.replace(/^\s*assistant\s*(?:\n|:)\s*/, "");
  // A fabricated next turn: cut everything from a later user role line on.
  const cut = /\n\s*user\s*(?:\n|:)/.exec(out);
  if (cut) out = out.slice(0, cut.index);
  return out.trim();
}

/* Display-only cleanup for generated answer text (same function as the
   test apps): unwraps \boxed{...}, converts \frac{a}{b} to a/b, maps
   common math commands to plain symbols, strips leftover LaTeX. Runs
   after cleanReplyText; the stored exchange keeps the reply with the
   scaffolding removed but the LaTeX still raw. */
export function cleanDisplayText(text: string): string {
  let out = text;
  for (let i = 0; i < 5 && /\\boxed\{/.test(out); i++) {
    out = out.replace(/\\boxed\{([^{}]*)\}/g, "$1");
  }
  for (let i = 0; i < 5 && /\\[dt]?frac\{/.test(out); i++) {
    out = out.replace(/\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}/g, "$1/$2");
  }
  out = out
    .replace(/\\times/g, "×")
    .replace(/\\cdot/g, "·")
    .replace(/\\div/g, "÷")
    .replace(/\\pm/g, "±")
    .replace(/\\approx/g, "≈")
    .replace(/\\leq/g, "≤")
    .replace(/\\geq/g, "≥")
    .replace(/\\neq/g, "≠")
    .replace(/\\pi/g, "π")
    .replace(/\\infty/g, "∞")
    .replace(/\\degree/g, "°")
    .replace(/\\%/g, "%")
    .replace(/\\,/g, " ")
    .replace(/\\;/g, " ")
    .replace(/\\!/g, "")
    .replace(/\\ /g, " ");
  out = out.replace(/\\\(|\\\)|\\\[|\\\]/g, "").replace(/\$\$/g, "");
  for (let i = 0; i < 5 && /\\[a-zA-Z]+\{/.test(out); i++) {
    out = out.replace(/\\[a-zA-Z]+\{([^{}]*)\}/g, "$1");
  }
  out = out.replace(/\\[a-zA-Z]+/g, "").replace(/\\/g, "").replace(/[{}]/g, "");
  return out.replace(/[ \t]{2,}/g, " ").replace(/ +([.,!?;:%])/g, "$1").trim();
}

async function checkWebGPU(): Promise<boolean> {
  const gpu = (
    navigator as Navigator & {
      gpu?: { requestAdapter: () => Promise<unknown> };
    }
  ).gpu;
  if (!gpu) return false;
  try {
    return (await gpu.requestAdapter()) != null;
  } catch {
    return false;
  }
}

/* ---- model-cache storage accounting (same approach as the test
   apps' storage panels) ----
   Transformers.js runs with useBrowserCache, so the downloaded model
   files live in this origin's Cache Storage (and, in some builds, an
   IndexedDB store) — NOT in the app's server-side data. These helpers
   measure and clear only entries for this app's model; the settings,
   the stored exchanges, and the step logs live server-side and are
   never touched here. */

function isModelCacheUrl(url: string): boolean {
  return url.includes(MODEL_ID) || url.includes("huggingface.co");
}

async function measureModelCache(): Promise<{ bytes: number; files: number; available: boolean }> {
  if (typeof caches === "undefined") return { bytes: 0, files: 0, available: false };
  try {
    let bytes = 0;
    let files = 0;
    for (const name of await caches.keys()) {
      const cache = await caches.open(name);
      for (const req of await cache.keys()) {
        if (!isModelCacheUrl(req.url)) continue;
        const res = await cache.match(req);
        if (!res) continue;
        const len = Number(res.headers.get("content-length") ?? "");
        if (Number.isFinite(len) && len > 0) {
          bytes += len;
        } else {
          try {
            bytes += (await res.clone().blob()).size;
          } catch {
            /* an unreadable entry counts as a file but no bytes */
          }
        }
        files += 1;
      }
    }
    return { bytes, files, available: true };
  } catch {
    return { bytes: 0, files: 0, available: false };
  }
}

async function clearModelCache(): Promise<number> {
  const before = await measureModelCache();
  if (typeof caches !== "undefined") {
    try {
      for (const name of await caches.keys()) {
        const cache = await caches.open(name);
        for (const req of await cache.keys()) {
          if (isModelCacheUrl(req.url)) await cache.delete(req);
        }
      }
    } catch {
      /* best-effort: the re-measure below reports what actually remains */
    }
  }
  // Any IndexedDB store the Transformers.js cache uses on this origin.
  try {
    const idb = window.indexedDB as IDBFactory & {
      databases?: () => Promise<Array<{ name?: string }>>;
    };
    if (typeof idb.databases === "function") {
      for (const db of await idb.databases()) {
        if (db.name && /transformers/i.test(db.name)) {
          await new Promise<void>((resolve) => {
            const req = window.indexedDB.deleteDatabase(db.name as string);
            req.onsuccess = () => resolve();
            req.onerror = () => resolve();
            req.onblocked = () => resolve();
          });
        }
      }
    }
  } catch {
    /* IndexedDB cleanup is best-effort */
  }
  const after = await measureModelCache();
  return Math.max(0, before.bytes - after.bytes);
}

interface StorageInfo {
  modelBytes: number;
  modelFiles: number;
  cacheAvailable: boolean;
  usage: number | null;
  quota: number | null;
}

async function readStorageInfo(): Promise<StorageInfo> {
  const cache = await measureModelCache();
  let usage: number | null = null;
  let quota: number | null = null;
  try {
    if (navigator.storage && typeof navigator.storage.estimate === "function") {
      const est = await navigator.storage.estimate();
      usage = typeof est.usage === "number" ? est.usage : null;
      quota = typeof est.quota === "number" ? est.quota : null;
    }
  } catch {
    usage = null;
    quota = null;
  }
  return { modelBytes: cache.bytes, modelFiles: cache.files, cacheAvailable: cache.available, usage, quota };
}

/* ---- formatting ---- */

function fmtBytes(bytes: number): string {
  if (!bytes) return "0 MB";
  if (bytes >= 1_000_000_000) return `${(bytes / 1_000_000_000).toFixed(1)} GB`;
  if (bytes >= 1_000_000) return `${(bytes / 1_000_000).toFixed(0)} MB`;
  if (bytes >= 1_000) return `${(bytes / 1_000).toFixed(0)} KB`;
  return `${bytes} B`;
}

function fmtMB(bytes: number): string {
  if (!bytes) return "0 MB";
  if (bytes >= 1_000_000) return `${(bytes / 1_000_000).toFixed(0)} MB`;
  if (bytes >= 1_000) return `${(bytes / 1_000).toFixed(0)} KB`;
  return `${bytes} B`;
}

function errText(e: unknown): string {
  return (e instanceof Error ? e.message : String(e)).slice(0, 900);
}

function makeSessionKey(): string {
  const c = globalThis.crypto as Crypto | undefined;
  if (c && typeof c.randomUUID === "function") return c.randomUUID();
  return `chat-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

function buzz(pattern: number | number[]) {
  try {
    if (navigator.vibrate) navigator.vibrate(pattern);
  } catch {
    /* haptics are best-effort */
  }
}

/* ================= on-screen keyboard ================= */

const LETTER_ROWS: string[][] = [
  ["q", "w", "e", "r", "t", "y", "u", "i", "o", "p"],
  ["a", "s", "d", "f", "g", "h", "j", "k", "l"],
  ["z", "x", "c", "v", "b", "n", "m"],
];
const SYMBOL_ROWS: string[][] = [
  ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"],
  ["-", "/", ":", ";", "(", ")", "$", "&", "@", '"'],
  ["#", "+", "=", ".", ",", "?", "!", "'"],
];

interface KeyboardProps {
  onChar: (ch: string) => void;
  onBackspace: () => void;
  onSend: () => void;
  canSend: boolean;
}

function Keyboard({ onChar, onBackspace, onSend, canSend }: KeyboardProps) {
  const [layer, setLayer] = useState<"letters" | "symbols">("letters");
  const [caps, setCaps] = useState(false);
  const rows = layer === "letters" ? LETTER_ROWS : SYMBOL_ROWS;

  const keyBtn =
    "glass-btn flex h-[52px] items-center justify-center rounded-[14px] text-[20px] font-medium select-none";

  return (
    <div aria-label="On-screen keyboard" className="px-1 pb-1 pt-2">
      {rows.map((row, ri) => (
        <div key={ri} className="mb-[6px] flex justify-center gap-[6px]">
          {layer === "letters" && ri === 2 && (
            <button
              type="button"
              aria-label="Shift"
              aria-pressed={caps}
              className={`${keyBtn} w-[52px] shrink-0 ${caps ? "glass-accent" : ""}`}
              onClick={() => {
                buzz(8);
                setCaps((c) => !c);
              }}
            >
              <ArrowBigUp size={24} />
            </button>
          )}
          {row.map((ch) => {
            const label = layer === "letters" && caps ? ch.toUpperCase() : ch;
            return (
              <button
                key={ch}
                type="button"
                aria-label={`Key ${label}`}
                className={`${keyBtn} min-w-0 flex-1`}
                style={{ maxWidth: 48 }}
                onClick={() => {
                  buzz(8);
                  onChar(label);
                }}
              >
                {label}
              </button>
            );
          })}
          {ri === 2 && (
            <button
              type="button"
              aria-label="Backspace"
              className={`${keyBtn} w-[52px] shrink-0`}
              onClick={() => {
                buzz(8);
                onBackspace();
              }}
            >
              <Delete size={24} />
            </button>
          )}
        </div>
      ))}
      <div className="flex gap-[6px]">
        <button
          type="button"
          aria-label={layer === "letters" ? "Numbers and symbols" : "Letters"}
          className={`${keyBtn} w-[64px] shrink-0 text-[17px]`}
          onClick={() => {
            buzz(8);
            setLayer((l) => (l === "letters" ? "symbols" : "letters"));
          }}
        >
          {layer === "letters" ? "123" : "ABC"}
        </button>
        <button
          type="button"
          aria-label="Space"
          className={`${keyBtn} min-w-0 flex-1`}
          onClick={() => {
            buzz(8);
            onChar(" ");
          }}
        >
          {" "}
        </button>
        <button
          type="button"
          aria-label="Send message"
          disabled={!canSend}
          className={`${keyBtn} glass-accent w-[76px] shrink-0 text-[17px] font-semibold`}
          onClick={() => {
            buzz(14);
            onSend();
          }}
        >
          Send
        </button>
      </div>
    </div>
  );
}

/* One labelled row of glass preset choices in the Settings panel. */
interface SettingsOptionRowProps<T extends number> {
  label: string;
  options: ReadonlyArray<{ label: string; value: T }>;
  value: T;
  onPick: (value: T) => void;
}

function SettingsOptionRow<T extends number>({ label, options, value, onPick }: SettingsOptionRowProps<T>) {
  return (
    <div>
      <p className="text-[15px] font-medium">{label}</p>
      <div className="mt-2 flex flex-wrap gap-2" role="group" aria-label={label}>
        {options.map((o) => {
          const selected = o.value === value;
          return (
            <button
              key={o.label}
              type="button"
              aria-pressed={selected}
              className={`glass-btn tnum h-[44px] rounded-full px-4 text-[15px] ${selected ? "glass-accent font-semibold" : ""}`}
              onClick={() => {
                buzz(8);
                onPick(o.value);
              }}
            >
              {o.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}

/* ================= the screen ================= */

export function App() {
  const hashIsCharm = spaceTarget === "charm";
  const [vp, setVp] = useState(() => ({
    w: typeof window !== "undefined" ? window.innerWidth : 0,
    h: typeof window !== "undefined" ? window.innerHeight : 0,
  }));
  const viewportIsCharm = vp.w > 0 && Math.abs(vp.w - 480) <= 20 && Math.abs(vp.h - 480) <= 20;
  const isCharm = hashIsCharm || viewportIsCharm;
  const [scale, setScale] = useState(1);

  const [phase, setPhase] = useState<LoadPhase>(SAMPLE_MODE ? "ready" : "loading");
  const [loadError, setLoadError] = useState<string | null>(null);
  const [progress, setProgress] = useState<LoadProgress>({ loaded: 0, total: 0, stepLabel: "Starting…" });

  const [messages, setMessages] = useState<ChatMsg[]>(
    SAMPLE_MODE && !SAMPLE_EMPTY ? SAMPLE_MESSAGES : [],
  );
  const [draft, setDraft] = useState("");
  const [keyboardOpen, setKeyboardOpen] = useState(false);
  const [generating, setGenerating] = useState(false);
  /* Id of the assistant message currently streaming. The bubble is a
     real message in the list from the first token on and is updated
     in place by this id — there is no separate streaming bubble whose
     text could drift from the final posted message. */
  const [streamingId, setStreamingId] = useState<number | null>(null);
  const [streamTps, setStreamTps] = useState(0);
  const [streamTokens, setStreamTokens] = useState(0);

  /* User settings: start at the tested defaults, then the persisted
     values load from the server (getSettings) and replace them.
     send() reads this state at send time, so a change applies to the
     next message with no reload. */
  const [settings, setSettings] = useState<ChatSettings>(DEFAULT_SETTINGS);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settingsSaving, setSettingsSaving] = useState(false);
  const [settingsError, setSettingsError] = useState<string | null>(null);
  /* The 2 starter chips for this launch, picked once per app open —
     and re-picked fresh every time the conversation is cleared (a
     generation-settings change or the New Chat button), so each fresh
     empty state shows a new random pair. */
  const [starters, setStarters] = useState<string[]>(() => pickStarters());
  /* Model-cache panel state: measured when the panel opens and after
     a clear. */
  const [storageInfo, setStorageInfo] = useState<StorageInfo | null>(null);
  const [clearingCache, setClearingCache] = useState(false);
  const [clearNote, setClearNote] = useState<string | null>(null);

  const sessionKeyRef = useRef("");
  if (!sessionKeyRef.current) sessionKeyRef.current = makeSessionKey();
  const sessionStartRef = useRef(performance.now());
  const logChainRef = useRef<Promise<void>>(Promise.resolve());
  const generatorRef = useRef<GeneratorFn | null>(null);
  const modRef = useRef<TransformersModule | null>(null);
  const loadStartedRef = useRef(false);
  const msgIdRef = useRef(0);
  if (SAMPLE_MODE && !SAMPLE_EMPTY && msgIdRef.current === 0)
    msgIdRef.current = SAMPLE_MESSAGES.length;
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const draftViewRef = useRef<HTMLSpanElement | null>(null);
  /* Set when a chat clear is requested while a generation is in
     flight (a generation-settings change or a New Chat tap): the
     in-flight reply is never cut mid-stream — send()'s finally block
     sees this flag and clears the conversation the moment the
     generation finishes, before the next send. */
  const pendingClearRef = useRef(false);

  /* Step log: shown nowhere on this screen (it's a chat, not a test
     panel) but written server-side in order, exactly like the test
     apps, so the main agent can read back how a load went. */
  const log: LogFn = (step, status, detail) => {
    const elapsed = Math.round(performance.now() - sessionStartRef.current);
    const runKey = sessionKeyRef.current;
    logChainRef.current = logChainRef.current.then(async () => {
      try {
        await api.logStep({
          run_key: runKey,
          step,
          status,
          detail: detail.slice(0, 900),
          elapsed_ms: elapsed,
        });
      } catch {
        /* a single missed server write must not break the chain */
      }
    });
    return logChainRef.current;
  };
  const logRef = useRef(log);
  logRef.current = log;

  useEffect(() => {
    const update = () => setVp({ w: window.innerWidth, h: window.innerHeight });
    update();
    window.addEventListener("resize", update);
    return () => window.removeEventListener("resize", update);
  }, []);

  useEffect(() => {
    if (!isCharm) return;
    const fit = () => setScale(Math.min(window.innerWidth, window.innerHeight) / 480);
    fit();
    window.addEventListener("resize", fit);
    const blockMenu = (e: Event) => e.preventDefault();
    document.addEventListener("contextmenu", blockMenu);
    return () => {
      window.removeEventListener("resize", fit);
      document.removeEventListener("contextmenu", blockMenu);
    };
  }, [isCharm]);

  /* ---- model load ---- */
  const loadModel = async () => {
    const logFn = logRef.current;
    setPhase("loading");
    setLoadError(null);
    setProgress({ loaded: 0, total: 0, stepLabel: "Checking WebGPU…" });
    await logFn("load", "started", `Loading ${MODEL_ID} · WebGPU · q4 · session ${sessionKeyRef.current.slice(0, 8)}`);

    const gpuOk = await checkWebGPU();
    if (gpuOk) {
      await logFn("webgpu-check", "passed", "WebGPU adapter available");
    } else {
      await logFn("webgpu-check", "failed", "No WebGPU adapter on this device — the proven WebGPU · q4 config can't run here");
      setLoadError("WebGPU isn't available in this browser, so the on-device model can't run here.");
      setPhase("failed");
      return;
    }

    await logFn("load-library", "started", "Fetching the Transformers.js runtime from CDN");
    let mod: TransformersModule;
    try {
      mod = await loadTransformers();
    } catch (e) {
      await logFn("load-library", "failed", errText(e));
      setLoadError(`Couldn't load the model library: ${errText(e)}`);
      setPhase("failed");
      return;
    }
    modRef.current = mod;
    await logFn("load-library", "passed", "Transformers.js runtime ready");
    mod.env.allowLocalModels = false;
    mod.env.useBrowserCache = true;
    try {
      // No SharedArrayBuffer in the Charm WebView: keep ORT WASM single-threaded.
      mod.env.backends.onnx.wasm.numThreads = 1;
    } catch {
      /* backend defaults are acceptable */
    }

    await logFn("download-model", "started", `Fetching ${MODEL_ID} (q4)`);
    setProgress((p) => ({ ...p, stepLabel: "Downloading model…" }));
    const files = new Map<string, { loaded: number; total: number; done: boolean }>();
    let generator: GeneratorFn;
    try {
      generator = await mod.pipeline("text-generation", MODEL_ID, {
        dtype: "q4",
        device: "webgpu",
        progress_callback: (info: ProgressInfo) => {
          if (!info.file) return;
          const prev = files.get(info.file) ?? { loaded: 0, total: 0, done: false };
          if (info.status === "progress") {
            prev.loaded = Math.max(prev.loaded, info.loaded ?? 0);
            prev.total = Math.max(prev.total, info.total ?? 0);
          } else if (info.status === "done") {
            prev.done = true;
            prev.loaded = Math.max(prev.loaded, prev.total);
          } else if (info.status === "initiate") {
            prev.total = Math.max(prev.total, info.total ?? 0);
          }
          files.set(info.file, prev);
          let down = 0;
          let tot = 0;
          let allDone = files.size > 0;
          for (const f of files.values()) {
            down += f.loaded;
            tot += f.total;
            if (!f.done) allDone = false;
          }
          setProgress({
            loaded: down,
            total: tot,
            stepLabel: allDone ? "Building the session…" : "Downloading model…",
          });
        },
      });
    } catch (e) {
      await logFn("download-model", "failed", errText(e));
      await logFn("create-session", "failed", errText(e));
      setLoadError(`The model couldn't load: ${errText(e)}`);
      setPhase("failed");
      return;
    }
    generatorRef.current = generator;
    await logFn("download-model", "passed", `${fmtMB(progress.total || 258_000_000)} downloaded (or served from the device cache)`);
    await logFn("create-session", "passed", "Session ready on WebGPU · q4");
    await logFn("load", "passed", "Model ready — chat enabled");
    setPhase("ready");
  };

  useEffect(() => {
    if (SAMPLE_MODE) return;
    if (loadStartedRef.current) return;
    loadStartedRef.current = true;
    void loadModel();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const retryLoad = () => {
    void loadModel();
  };

  /* ---- settings: load persisted values on open, save on change ---- */
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const saved = await api.getSettings({});
        if (cancelled) return;
        setSettings({
          contextTokens: saved.context_tokens,
          maxNewTokens: saved.max_new_tokens,
          temperature: saved.temperature,
          starterPrompts: saved.starter_prompts,
        });
        void logRef.current(
          "settings",
          "info",
          `Settings loaded — context ${saved.context_tokens} · response ${saved.max_new_tokens} · temperature ${saved.temperature} · starter prompts ${saved.starter_prompts ? "on" : "off"}`,
        );
      } catch {
        /* the tested defaults already in state stay in effect */
        if (!cancelled) {
          void logRef.current("settings", "info", "Saved settings couldn't be read — using the tested defaults");
        }
      }
    })();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /* Clear the live conversation back to the fresh empty state: no
     messages, a new random pair of starter chips, no draft. Only the
     on-device conversation restarts — the exchanges already stored
     server-side stay as history and are never deleted here. */
  const clearChatNow = () => {
    setMessages([]);
    setStarters(pickStarters());
    setDraft("");
    setKeyboardOpen(false);
    setStreamingId(null);
    setStreamTokens(0);
    setStreamTps(0);
  };

  /* Request a conversation clear. Mid-generation the clear is queued
     instead of applied — the in-flight reply finishes (and stores)
     first, then send()'s finally block clears before the next send.
     Never mid-stream. */
  const requestClearChat = () => {
    if (generating) {
      pendingClearRef.current = true;
    } else {
      clearChatNow();
    }
  };

  /* New Chat button: one tap, no confirmation — the live conversation
     restarts from nothing (queued behind an in-flight generation,
     exactly like a settings-change clear). Stored history is kept. */
  const handleNewChat = () => {
    buzz(10);
    requestClearChat();
  };

  /* Apply a settings change: update state immediately (so the next
     send uses it) and persist it server-side. When a GENERATION
     parameter actually changes (context length, response length, or
     temperature) the live conversation is cleared with it — the old
     context was built under the old parameters. The starter-prompts
     toggle and cache clearing never clear the chat, and neither does
     re-picking the value already in effect. Reset to defaults goes
     through this same path, so it clears only when it actually
     changes a generation parameter. */
  const applySettings = async (next: ChatSettings) => {
    const generationChanged =
      next.contextTokens !== settings.contextTokens ||
      next.maxNewTokens !== settings.maxNewTokens ||
      next.temperature !== settings.temperature;
    setSettings(next);
    if (generationChanged) requestClearChat();
    setSettingsSaving(true);
    setSettingsError(null);
    try {
      await api.saveSettings({
        context_tokens: next.contextTokens,
        max_new_tokens: next.maxNewTokens,
        temperature: next.temperature,
        starter_prompts: next.starterPrompts,
      });
      void logRef.current(
        "settings",
        "info",
        `Settings saved — context ${next.contextTokens} · response ${next.maxNewTokens} · temperature ${next.temperature} · starter prompts ${next.starterPrompts ? "on" : "off"}`,
      );
    } catch (e) {
      setSettingsError(`Couldn't save settings: ${errText(e)}`);
    } finally {
      setSettingsSaving(false);
    }
  };

  const openSettings = () => {
    buzz(8);
    setSettingsOpen(true);
    setClearNote(null);
    setStorageInfo(null);
    void readStorageInfo().then(setStorageInfo);
  };

  const handleClearCache = async () => {
    if (clearingCache) return;
    buzz(10);
    setClearingCache(true);
    setClearNote(null);
    try {
      const freed = await clearModelCache();
      setClearNote(
        freed > 0
          ? `Cleared — freed ${fmtBytes(freed)}.`
          : "Nothing was cached, so nothing to free.",
      );
      setStorageInfo(await readStorageInfo());
    } finally {
      setClearingCache(false);
    }
  };

  /* ---- chat ---- */

  // Keep the newest message in view as the stream grows (the streaming
  // bubble updates in place inside `messages`, so it drives the scroll).
  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages, keyboardOpen]);

  /* The draft field is a single line: once the draft outgrows it, the
     view follows the tail of the text so the characters being typed
     (or deleted) stay visible. Runs on every draft change — keypress,
     backspace — and when the keyboard opens. View-only: scrollLeft is
     set to the maximum; the draft text is untouched. */
  useEffect(() => {
    const el = draftViewRef.current;
    if (el) el.scrollLeft = el.scrollWidth;
  }, [draft, keyboardOpen]);

  const send = async (raw: string) => {
    const text = raw.trim();
    if (SAMPLE_MODE) {
      /* Verification-only canned exchange: no model, no server store.
         Lets the sandbox exercise the real send path's state change —
         the first message ends the empty state, so the starter chips
         unmount and stay gone. */
      if (!text || generating) return;
      buzz(14);
      setDraft("");
      setKeyboardOpen(false);
      const userMsg: ChatMsg = { id: ++msgIdRef.current, role: "user", text };
      const replyMsg: ChatMsg = {
        id: ++msgIdRef.current,
        role: "assistant",
        text: "Hi there! (sample reply — the on-device model doesn't run in this preview)",
        tokens: 12,
        tps: 7.2,
      };
      setMessages((prev) => [...prev, userMsg, replyMsg]);
      return;
    }
    const gen = generatorRef.current;
    const mod = modRef.current;
    if (!text || !gen || !mod || generating || phase !== "ready") return;
    buzz(14);
    setDraft("");
    setKeyboardOpen(false);
    const userMsg: ChatMsg = { id: ++msgIdRef.current, role: "user", text };
    const history = [...messages, userMsg];
    /* The assistant bubble exists from the start of this generation,
       under its own id, and is updated in place as tokens stream in —
       so the text that streams is the text that posts. (Previously the
       final bubble was rebuilt at the end from the pipeline's returned
       generated_text, which on device lagged one turn behind: the
       bubble showed the previous exchange's reply under the new
       exchange's token count.) */
    const assistantId = ++msgIdRef.current;
    setMessages([...history, { id: assistantId, role: "assistant", text: "" }]);
    setStreamingId(assistantId);
    setGenerating(true);
    setStreamTps(0);
    setStreamTokens(0);

    /* The full conversation rides into the prompt builder, which fits
       as much of it as the context budget allows (see
       fitPromptToBudget). The on-screen history in `messages` and the
       stored transcript stay complete — only the prompt is trimmed. */
    const convo: ChatTemplateMessage[] = history
      .filter((m) => m.role === "user" || m.role === "assistant")
      .map((m) => ({ role: m.role, content: m.text }));

    /* This generation's reply accumulates here, in a local variable
       owned by this send() call — never in shared state and never read
       back from the pipeline's return value — and the streaming bubble
       is updated in place by id from the same variable. */
    let partial = "";
    const guard = makeGenGuard((id) => decodeWith(gen.tokenizer, id));
    const streamer = new mod.TextStreamer(gen.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (chunk: string) => {
        partial += chunk;
        const snapshot = partial;
        setMessages((prev) =>
          prev.map((m) => (m.id === assistantId ? { ...m, text: snapshot } : m)),
        );
      },
      token_callback_function: (ids) => {
        guard.tokenCallback(ids);
        setStreamTokens(guard.count);
        if (guard.firstTokenAt && guard.count > 1) {
          setStreamTps((guard.count - 1) / ((performance.now() - guard.firstTokenAt) / 1000));
        }
      },
    });

    try {
      /* Settings are read here, at send time — a change made in the
         Settings panel applies to this and later messages, with the
         history re-fitted to the new context budget. */
      const fitted = fitPromptToBudget(gen.tokenizer, convo, settings.contextTokens, settings.maxNewTokens);
      const prompt = fitted.prompt;
      void logRef.current(
        "context",
        "info",
        `prompt ${fitted.promptTokens} tokens · ${fitted.exchangesKept} of ${fitted.exchangesTotal} earlier exchanges kept · budget ${settings.contextTokens} tokens (incl. ${settings.maxNewTokens} reply reserve)` +
          (fitted.truncatedCurrent ? " · current message truncated to fit" : ""),
      );
      /* Stop hard at the ChatML turn end. The tokenizer's own eos is
         <|end_of_text|>, which a chat turn doesn't end with — a
         ChatML turn ends on <|im_end|> (token id 7 for LFM2.5). Pass
         both ids explicitly as eos_token_id, or generation runs past
         the end of the reply into a fabricated next turn (the leaked
         "user … assistant …" transcript seen on device). */
      const eosIdList: number[] = [];
      const tokEosEarly = gen.tokenizer.eos_token_id;
      if (typeof tokEosEarly === "number") eosIdList.push(tokEosEarly);
      if (Array.isArray(tokEosEarly)) {
        for (const id of tokEosEarly) if (typeof id === "number") eosIdList.push(id);
      }
      if (!eosIdList.includes(7)) eosIdList.push(7);
      const out = await gen(prompt, {
        // The chat template already emitted the BOS token.
        add_special_tokens: false,
        max_new_tokens: settings.maxNewTokens,
        do_sample: true,
        temperature: settings.temperature,
        top_p: TOP_P,
        repetition_penalty: REPETITION_PENALTY,
        eos_token_id: eosIdList,
        streamer,
        stopping_criteria: [guard.criterion],
      });
      /* The reply is THIS call's accumulated stream text. The
         pipeline's returned generated_text is only a fallback for the
         case where the streamer delivered nothing — on device it was
         the stale source behind the previous-reply bubble. */
      let rawReply = partial.trim();
      if (!rawReply) {
        const full = out[0]?.generated_text ?? "";
        rawReply = (full.startsWith(prompt) ? full.slice(prompt.length) : full).trim();
      }
      // Strip any leaked chat-template scaffolding before the reply is
      // rendered OR stored — the bubble shows only the assistant's text.
      const reply = cleanReplyText(rawReply);
      const elapsedDecode = guard.firstTokenAt ? performance.now() - guard.firstTokenAt : 0;
      const tps = elapsedDecode > 0 && guard.count > 1 ? (guard.count - 1) / (elapsedDecode / 1000) : 0;
      const eosIds = new Set<string>(eosIdList.map(String));
      const lastWasEos = guard.lastTokenId !== null && eosIds.has(guard.lastTokenId);
      /* The reply was cut off only if the whole token budget was spent
         without a natural end — the bubble then carries the quiet
         "cut off at the length limit" hint. */
      const hitBudget = guard.count >= settings.maxNewTokens && !lastWasEos && guard.repetition === null;
      const stopReason =
        guard.repetition !== null
          ? `repetition guard — “${guard.repetition}” repeated 3 times in a row`
          : guard.count >= settings.maxNewTokens
            ? `token budget reached — all ${settings.maxNewTokens} tokens used, no EOS seen`
            : lastWasEos
              ? `natural end — the model emitted <|im_end|> (EOS) itself after ${guard.count} tokens`
              : `generate() returned after ${guard.count} tokens with no EOS, budget, or repetition stop`;
      // Finalize the same bubble that streamed, in place by id.
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId ? { ...m, text: reply, tokens: guard.count, tps, cutOff: hitBudget } : m,
        ),
      );
      // Store the completed exchange server-side with the cleaned
      // reply (scaffolding stripped, same as the bubble) — only the
      // LaTeX cleanup stays display-only.
      try {
        await api.storeExchange({
          session_key: sessionKeyRef.current,
          user_text: text.slice(0, 2000),
          reply_text: reply.slice(0, 16000),
          tokens: guard.count,
          tokens_per_sec: Math.round(tps * 10) / 10,
          stop_reason: stopReason,
        });
      } catch {
        /* the chat on screen is unaffected if one store write fails */
      }
    } catch (e) {
      // The streaming bubble becomes the error note, in place by id.
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId
            ? { id: m.id, role: "error", text: `That reply didn't generate: ${errText(e)}` }
            : m,
        ),
      );
      void logRef.current("generate", "failed", errText(e));
    } finally {
      setGenerating(false);
      setStreamingId(null);
      /* A clear requested while this generation was in flight (a
         generation-settings change or a New Chat tap) lands now that
         the reply has finished and stored — before the next send,
         never mid-stream. */
      if (pendingClearRef.current) {
        pendingClearRef.current = false;
        clearChatNow();
      }
    }
  };

  const canSend = phase === "ready" && !generating && draft.trim().length > 0;

  // One keyboard element, two placements: inside the glass input bar on
  // phone, and broken out below the bar at full stage width on the Charm
  // (see the render below). Only one of the two sites renders per target.
  const keyboard = keyboardOpen ? (
    <Keyboard
      onChar={(ch) => setDraft((d) => (d.length < DRAFT_MAX ? d + ch : d))}
      onBackspace={() => setDraft((d) => d.slice(0, -1))}
      onSend={() => void send(draft)}
      canSend={canSend}
    />
  ) : null;
  const percent = progress.total > 0 ? Math.min(100, Math.round((progress.loaded / progress.total) * 100)) : 0;
  const statusText =
    phase === "ready" ? "Ready · on-device" : phase === "failed" ? "Couldn't load" : "Loading…";

  const stage = (
    <div
      className="relative flex h-full w-full flex-col bg-[var(--bg)] text-[var(--text)]"
      style={{ touchAction: "manipulation", userSelect: "none" }}
    >
      {/* Header chrome beside the camera notch (guide §3/§4): the
          Settings pill and the icon-only New Chat (+) pill together
          on the left, model/status right, sitting up in the strips
          beside the notch. Per Joshua's explicit direction the
          groups now sit 10px past the former keep-clear boundaries
          (left edge x=176, right edge x=304) toward the notch and
          5px higher than the previous build. */}
      <div
        style={{ position: "absolute", top: 15, left: 36, width: 150 }}
        className="flex items-center justify-end gap-[7px]"
      >
        {/* Settings and New Chat pills together in the left header
            slot, beside the camera notch — there is no app title.
            The pair is right-aligned, so the block's RIGHT edge is
            where the pills actually sit: the block now spans
            x 36–186 (was 26–176), so the New Chat pill's border-box
            right edge lands at x=186 — 10px closer to the notch
            than the previous build, per Joshua's request. The
            Settings pill's own left edge sits at roughly x=76
            (the pair's gap is 7px — Joshua asked for 5px more
            breathing room between the two pills, and since the
            pair is right-aligned the extra width comes off the
            Settings pill's left side). The row sits at top:15 (was 20,
            5px higher; pills end at y=47). Moving the pair right
            also moves the Settings pill's top-left corner further
            from the Charm's 144px corner curve, so corner
            clearance improves despite the higher position. The
            model block on the right mirrors the move (right:36 →
            its left edge is x=294, was 304; same top:15) so the
            two header sides stay level and both move 10px toward
            the notch. The content column's paddingTop drops
            70 → 65 by the same 5px the header rose, so
            header-to-first-bubble clearance is unchanged and the
            chat area gains the 5px. The New Chat pill is
            icon-only (a plus sign): one tap, no confirmation,
            clears the live conversation to a fresh empty state
            (stored history is kept). */}
        <button
          type="button"
          aria-label="Open settings"
          className="glass-btn inline-flex h-[32px] items-center gap-[3px] rounded-full px-[2px] text-[13px] font-medium"
          onClick={openSettings}
        >
          <SettingsIcon size={13} />
          Settings
        </button>
        <button
          type="button"
          aria-label="New chat"
          className="glass-btn flex h-[30px] w-[30px] shrink-0 items-center justify-center rounded-full"
          onClick={handleNewChat}
        >
          <Plus size={15} />
        </button>
      </div>
      <div style={{ position: "absolute", top: 15, right: 36, width: 150, textAlign: "left" }}>
        <p className="text-[16px] font-semibold leading-[20px]">LFM2.5-350M</p>
        <p className="tnum text-[13px] leading-tight" style={{ color: phase === "ready" ? "var(--accent)" : "var(--dim)" }}>
          {statusText}
        </p>
      </div>

      <div
        className="flex min-h-0 flex-1 flex-col px-4"
        style={{ paddingTop: 65, paddingBottom: isCharm ? 48 : 12 }}
      >
        {phase !== "ready" ? (
          /* ---- loading / failed ---- */
          <div className="flex flex-1 flex-col items-center justify-center gap-4 px-2">
            <div className="glass w-full rounded-[24px] px-5 py-5">
              <div>
                {phase === "failed" ? (
                  <>
                    <p className="text-[20px] font-semibold leading-snug">The model couldn't load</p>
                    <p className="mt-2 text-[15px] leading-relaxed text-[var(--dim)]">{loadError}</p>
                    <button
                      type="button"
                      onClick={retryLoad}
                      className="glass-btn glass-accent mt-4 h-[52px] w-full rounded-[16px] text-[17px] font-semibold"
                    >
                      Try again
                    </button>
                  </>
                ) : (
                  <>
                    <p className="flex items-center gap-2 text-[20px] font-semibold leading-snug">
                      <Loader2 size={22} className="animate-spin" /> Loading the model
                    </p>
                    <p className="tnum mt-1 text-[15px] text-[var(--dim)]">
                      {progress.stepLabel}
                      {progress.total > 0 ? ` · ${fmtMB(progress.loaded)} of ${fmtMB(progress.total)} · ${percent}%` : ""}
                    </p>
                    <div
                      className="mt-4 h-[12px] overflow-hidden rounded-full border"
                      style={{ background: "rgba(255,255,255,.16)", borderColor: "rgba(255,255,255,.22)" }}
                      role="progressbar"
                      aria-valuenow={percent}
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-label="Model download progress"
                    >
                      <div
                        className="h-full rounded-full transition-all duration-300"
                        style={{
                          width: `${Math.max(3, percent)}%`,
                          background: "linear-gradient(90deg,#2dd4bf,#67e8f9)",
                          boxShadow: "inset 0 1px 0 rgba(255,255,255,.7)",
                        }}
                      />
                    </div>
                    <p className="mt-3 text-[13px] leading-relaxed text-[var(--faint)]">
                      First open downloads LFM2.5-350M once (~258 MB) and caches it on this device. Chat unlocks
                      when it's ready — everything runs on-device after that.
                    </p>
                  </>
                )}
              </div>
            </div>
          </div>
        ) : (
          /* ---- chat ---- */
          <>
            <div ref={scrollRef} className="min-h-0 flex-1 overflow-y-auto pb-2 pr-1" aria-label="Conversation">
              {messages.map((m) => {
                if (m.role === "error") {
                  return (
                    <p key={m.id} className="mx-auto my-2 max-w-[85%] text-center text-[13px] leading-snug" style={{ color: "var(--bad)" }}>
                      {m.text}
                    </p>
                  );
                }
                const isUser = m.role === "user";
                const isStreaming = !isUser && m.id === streamingId;
                return (
                  <div key={m.id} className={`my-2 flex ${isUser ? "justify-end" : "justify-start"}`}>
                    <div
                      className={`glass ${isUser ? "glass-user" : ""} max-w-[82%] rounded-[20px] px-4 py-3`}
                      style={isUser ? { borderBottomRightRadius: 8 } : { borderBottomLeftRadius: 8 }}
                    >
                      <div>
                        {isUser ? (
                          /* The user's own words stay plain text, exactly as typed. */
                          <p className="whitespace-pre-wrap text-[17px] leading-snug">{m.text}</p>
                        ) : (
                          /* Assistant replies render as Markdown (display-only,
                             after the LaTeX/scaffolding cleanup); the stored
                             exchange keeps the raw reply. */
                          <div>
                            {(() => {
                              const display = isStreaming
                                ? cleanDisplayText(cleanReplyText(m.text))
                                : cleanDisplayText(m.text);
                              return display ? (
                                <MarkdownText text={display} />
                              ) : (
                                <p className="text-[17px] leading-snug">…</p>
                              );
                            })()}
                            {isStreaming && <span className="animate-pulse">▍</span>}
                          </div>
                        )}
                        {isStreaming ? (
                          <p className="tnum mt-1 text-[12px]" style={{ color: "var(--accent)" }}>
                            {streamTokens} tokens · {streamTps.toFixed(1)} tok/s
                          </p>
                        ) : (
                          !isUser &&
                          m.tokens != null && (
                            <p className="tnum mt-1 text-[12px]" style={{ color: "var(--faint)" }}>
                              {m.tokens} tokens · {(m.tps ?? 0).toFixed(1)} tok/s
                            </p>
                          )
                        )}
                        {!isUser && !isStreaming && m.cutOff && (
                          <p className="mt-1 text-[12px] leading-snug" style={{ color: "var(--dim)" }}>
                            — cut off at the length limit; ask me to continue —
                          </p>
                        )}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>

            {/* starter prompts: empty-state only, and only when the
                Starter prompts setting is on. The 2 chips are picked
                at random from the pool of 10 once per launch; they
                render while the conversation is completely empty
                (fresh open, no messages); the moment the first message
                is sent — by chip or by keyboard — `messages` is
                non-empty and the row unmounts for the rest of the
                session, so the chat area above reclaims the space with
                no gap left behind. On the Charm the chip row and the
                input bar below it are inset to the design guide's 48px
                safe box (16px column padding + 32px here) and the
                column's 48px bottom padding lifts the bar clear of the
                144px squircle corner curve, so no control is clipped. */}
            {settings.starterPrompts && messages.length === 0 && !keyboardOpen && !generating && (
              <div
                className="flex flex-wrap gap-2 pb-2"
                aria-label="Starter prompts"
                style={isCharm ? { marginLeft: 32, marginRight: 32 } : undefined}
              >
                {starters.map((q) => (
                  <button
                    key={q}
                    type="button"
                    className="glass-btn h-[44px] rounded-full px-4 text-[15px]"
                    onClick={() => void send(q)}
                  >
                    {q}
                  </button>
                ))}
              </div>
            )}

            {/* input bar: message field, keyboard toggle, send — the
                mic button is gone entirely (the Charm gives WebView
                apps no microphone), so the field takes the freed width. */}
            <div
              className="glass rounded-[24px] p-2"
              style={isCharm ? { marginLeft: 32, marginRight: 32 } : undefined}
            >
              <div className="flex items-end gap-2">
                <button
                  type="button"
                  aria-label="Message text — tap to open the keyboard"
                  className="min-h-[48px] min-w-0 flex-1 rounded-[16px] px-3 py-2 text-left"
                  onClick={() => setKeyboardOpen(true)}
                >
                  <span
                    ref={draftViewRef}
                    className="block overflow-hidden whitespace-nowrap text-[17px]"
                    style={draft ? undefined : { color: "var(--faint)" }}
                  >
                    {draft || "Message…"}
                  </span>
                </button>
                <button
                  type="button"
                  aria-label={keyboardOpen ? "Close keyboard" : "Open keyboard"}
                  className="glass-btn flex h-[48px] w-[48px] shrink-0 items-center justify-center rounded-full"
                  onClick={() => {
                    buzz(8);
                    setKeyboardOpen((o) => !o);
                  }}
                >
                  {keyboardOpen ? <X size={22} /> : <KeyboardIcon size={22} />}
                </button>
                <button
                  type="button"
                  aria-label="Send message"
                  disabled={!canSend}
                  className="glass-btn glass-accent flex h-[48px] w-[52px] shrink-0 items-center justify-center rounded-full"
                  onClick={() => void send(draft)}
                >
                  <Send size={22} />
                </button>
              </div>
              {!isCharm && keyboard}
            </div>
            {/* On the Charm the keyboard leaves the inset input bar and
                spans the full 480px stage width: the −16px margins cancel
                the column's px-4 so the keys run edge to edge and grow
                (~42px wide instead of ~31px). The keyboard sits in the
                screen's vertical middle band, clear of the 144px corner
                curve, and the column's 48px bottom padding still lifts
                its last row off the bottom curve. The input bar and the
                quick-prompt chips above keep their 48px safe-box inset. */}
            {isCharm && keyboard && (
              <div style={{ marginLeft: -16, marginRight: -16 }}>{keyboard}</div>
            )}
          </>
        )}
      </div>

      {/* ---- Settings panel: a glass sheet over the stage. On the
          Charm it sits inside the safe box (48px sides, below the
          camera zone, above the bottom corner curve); its body
          scrolls when the sections run long. Every change saves
          server-side at once and applies to the next message. ---- */}
      {settingsOpen && (
        <div
          className="absolute inset-0 z-30"
          style={{
            background: "rgba(0,0,0,0.55)",
            padding: isCharm ? "72px 48px 48px" : "16px",
          }}
        >
          <div className="glass flex max-h-full flex-col rounded-[24px]">
            <div className="flex items-center justify-between px-5 pb-1 pt-4">
              <p className="text-[20px] font-semibold">Settings</p>
              <button
                type="button"
                aria-label="Close settings"
                className="glass-btn flex h-[44px] w-[44px] items-center justify-center rounded-full"
                onClick={() => {
                  buzz(8);
                  setSettingsOpen(false);
                }}
              >
                <X size={22} />
              </button>
            </div>
            <div className="min-h-0 overflow-y-auto px-5 pb-5 pt-2">
              <div className="flex flex-col gap-5">
                <SettingsOptionRow
                  label="Context length (tokens)"
                  options={CONTEXT_PRESETS.map((v) => ({ label: v.toLocaleString("en-US"), value: v }))}
                  value={settings.contextTokens}
                  onPick={(v) => void applySettings({ ...settings, contextTokens: v })}
                />
                <SettingsOptionRow
                  label="Response length (tokens)"
                  options={RESPONSE_PRESETS.map((v) => ({ label: v.toLocaleString("en-US"), value: v }))}
                  value={settings.maxNewTokens}
                  onPick={(v) => void applySettings({ ...settings, maxNewTokens: v })}
                />
                <SettingsOptionRow
                  label="Temperature"
                  options={TEMPERATURE_PRESETS.map((t) => ({ label: t.label, value: t.value }))}
                  value={settings.temperature}
                  onPick={(v) => void applySettings({ ...settings, temperature: v })}
                />
                <div>
                  <p className="text-[15px] font-medium">Starter prompts</p>
                  <div className="mt-2 flex gap-2" role="group" aria-label="Starter prompts">
                    {[
                      { label: "On", value: true },
                      { label: "Off", value: false },
                    ].map((o) => {
                      const selected = settings.starterPrompts === o.value;
                      return (
                        <button
                          key={o.label}
                          type="button"
                          aria-pressed={selected}
                          className={`glass-btn h-[44px] rounded-full px-5 text-[15px] ${selected ? "glass-accent font-semibold" : ""}`}
                          onClick={() => {
                            buzz(8);
                            void applySettings({ ...settings, starterPrompts: o.value });
                          }}
                        >
                          {o.label}
                        </button>
                      );
                    })}
                  </div>
                  <p className="mt-2 text-[13px] leading-relaxed text-[var(--dim)]">
                    Two starter prompts appear above the input bar on an empty chat. Changes apply to your next
                    message.
                  </p>
                </div>

                <div className="border-t pt-4" style={{ borderColor: "var(--border)" }}>
                  <button
                    type="button"
                    className="glass-btn flex h-[48px] w-full items-center justify-center gap-2 rounded-[16px] text-[16px] font-medium"
                    onClick={() => {
                      buzz(10);
                      void applySettings({ ...DEFAULT_SETTINGS });
                    }}
                  >
                    <RotateCcw size={18} />
                    Reset to defaults
                  </button>
                  <p className="mt-2 text-[13px] leading-relaxed text-[var(--dim)]">
                    Restores the tested setup: context 4,062 · response 1,024 · temperature Balanced · starter
                    prompts on. Top-p (0.9) and repetition penalty (1.15) always stay at their tested values.
                  </p>
                  {settingsSaving && (
                    <p className="tnum mt-2 text-[13px]" style={{ color: "var(--accent)" }}>
                      Saving…
                    </p>
                  )}
                  {settingsError && (
                    <p className="mt-2 text-[13px] leading-snug" style={{ color: "var(--bad)" }}>
                      {settingsError}
                    </p>
                  )}
                </div>

                <div className="border-t pt-4" style={{ borderColor: "var(--border)" }}>
                  <p className="text-[15px] font-medium">Model cache</p>
                  <p className="tnum mt-2 text-[14px] leading-relaxed text-[var(--dim)]">
                    Model cache:{" "}
                    {storageInfo === null
                      ? "measuring…"
                      : !storageInfo.cacheAvailable
                        ? "unavailable in this browser"
                        : storageInfo.modelBytes > 0
                          ? `${fmtBytes(storageInfo.modelBytes)} cached (${storageInfo.modelFiles} files)`
                          : "nothing cached"}
                  </p>
                  <p className="tnum mt-1 text-[14px] leading-relaxed text-[var(--dim)]">
                    Browser storage:{" "}
                    {storageInfo === null
                      ? "measuring…"
                      : storageInfo.usage !== null
                        ? `${fmtBytes(storageInfo.usage)} used${storageInfo.quota !== null ? ` of ${fmtBytes(storageInfo.quota)}` : ""}`
                        : "estimate unavailable"}
                  </p>
                  <button
                    type="button"
                    aria-label="Clear cached models"
                    disabled={clearingCache}
                    className="glass-btn mt-3 flex h-[48px] w-full items-center justify-center gap-2 rounded-[16px] text-[16px] font-medium"
                    onClick={() => void handleClearCache()}
                  >
                    <Trash2 size={18} />
                    {clearingCache ? "Clearing…" : "Clear cached models"}
                  </button>
                  {clearNote && (
                    <p className="tnum mt-2 text-[13px]" style={{ color: "var(--accent)" }}>
                      {clearNote}
                    </p>
                  )}
                  <p className="mt-2 text-[13px] leading-relaxed text-[var(--dim)]">
                    Clearing removes only the cached model weights. After clearing, the app returns to its
                    model-download state on next open.
                  </p>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );

  if (!isCharm) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-black">
        <div className="h-[100dvh] w-full max-w-[560px]">{stage}</div>
      </div>
    );
  }
  return (
    <div className="fixed inset-0 overflow-hidden bg-black">
      <div
        style={{
          position: "absolute",
          left: "50%",
          top: "50%",
          width: 480,
          height: 480,
          transform: `translate(-50%, -50%) scale(${scale})`,
        }}
      >
        {stage}
      </div>
    </div>
  );
}
