// A tiny hand-rolled Markdown renderer for the model's replies.
//
// The 350M model often answers in Markdown (headings, bold, lists,
// code) and the bubble used to show the raw markers literally. This
// covers just the subset a small model actually emits — headings
// (# to ###), **bold**, *italic*, `inline code`, fenced code blocks,
// bullet and numbered lists, paragraphs/line breaks — and renders it
// as React elements (no HTML injection, no dependency, a few KB) so
// the page stays light for the 4 GB Charm. Display-only: it runs on
// the already-cleaned reply text (LaTeX + scaffolding cleanup happen
// before it); the stored exchange keeps the raw reply as before.
// User messages never pass through here — they stay plain text.

import type { ReactNode } from "react";

type Block =
  | { kind: "heading"; level: 1 | 2 | 3; text: string }
  | { kind: "para"; text: string }
  | { kind: "ul"; items: string[] }
  | { kind: "ol"; items: string[] }
  | { kind: "code"; text: string }
  | { kind: "hr" };

const HEADING_RE = /^(#{1,6})\s+(.*)$/;
const UL_RE = /^\s*[-*•]\s+(.*)$/;
const OL_RE = /^\s*\d{1,3}[.)]\s+(.*)$/;
const FENCE_RE = /^\s*```/;
const HR_RE = /^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/;

function parseBlocks(text: string): Block[] {
  const lines = text.split("\n");
  const blocks: Block[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i] ?? "";
    if (FENCE_RE.test(line)) {
      const buf: string[] = [];
      i += 1;
      while (i < lines.length && !FENCE_RE.test(lines[i] ?? "")) {
        buf.push(lines[i] ?? "");
        i += 1;
      }
      i += 1; // closing fence (or end of text while streaming)
      blocks.push({ kind: "code", text: buf.join("\n") });
      continue;
    }
    if (line.trim() === "") {
      i += 1;
      continue;
    }
    const heading = HEADING_RE.exec(line);
    if (heading) {
      const level = Math.min(3, (heading[1] ?? "#").length) as 1 | 2 | 3;
      blocks.push({ kind: "heading", level, text: (heading[2] ?? "").trim() });
      i += 1;
      continue;
    }
    if (HR_RE.test(line)) {
      blocks.push({ kind: "hr" });
      i += 1;
      continue;
    }
    if (UL_RE.test(line)) {
      const items: string[] = [];
      while (i < lines.length) {
        const m = UL_RE.exec(lines[i] ?? "");
        if (!m) break;
        items.push((m[1] ?? "").trim());
        i += 1;
      }
      blocks.push({ kind: "ul", items });
      continue;
    }
    if (OL_RE.test(line)) {
      const items: string[] = [];
      while (i < lines.length) {
        const m = OL_RE.exec(lines[i] ?? "");
        if (m) {
          items.push((m[1] ?? "").trim());
          i += 1;
          continue;
        }
        const l = lines[i] ?? "";
        // Loose list: blank lines between numbered items do NOT end
        // the list (the model often separates long items that way, and
        // splitting there restarted every item at "1."). Look past the
        // blanks — only another numbered item continues this list; a
        // paragraph, heading, or other block after the blanks ends it,
        // so a later list starts fresh at 1. Numbering itself comes
        // from the <ol> at render (position in the list), never from
        // the numbers written in the source.
        if (l.trim() === "") {
          let j = i;
          while (j < lines.length && (lines[j] ?? "").trim() === "") j += 1;
          if (j < lines.length && OL_RE.test(lines[j] ?? "")) {
            i = j;
            continue;
          }
          break;
        }
        // Lazy continuation: a plain line directly under an item (no
        // blank line before it) belongs to that item — long items wrap
        // this way. Any real block start ends the list instead.
        if (
          items.length > 0 &&
          !FENCE_RE.test(l) &&
          !HEADING_RE.test(l) &&
          !HR_RE.test(l) &&
          !UL_RE.test(l)
        ) {
          items[items.length - 1] = `${items[items.length - 1] ?? ""}\n${l.trim()}`;
          i += 1;
          continue;
        }
        break;
      }
      blocks.push({ kind: "ol", items });
      continue;
    }
    // Paragraph: consecutive plain lines (soft line breaks preserved
    // by whitespace-pre-wrap at render). Blockquote markers are
    // dropped — the quote renders as a normal paragraph.
    const buf: string[] = [];
    while (i < lines.length) {
      const l = lines[i] ?? "";
      if (
        l.trim() === "" ||
        FENCE_RE.test(l) ||
        HEADING_RE.test(l) ||
        HR_RE.test(l) ||
        UL_RE.test(l) ||
        OL_RE.test(l)
      ) {
        break;
      }
      buf.push(l.replace(/^\s*>\s?/, ""));
      i += 1;
    }
    if (buf.length > 0) blocks.push({ kind: "para", text: buf.join("\n") });
  }
  return blocks;
}

/* Inline spans: **bold**, __bold__, *italic*, _italic_, `code`.
   Bold is matched before italic so ** isn't read as two * markers;
   italic content may not start or end with a space, so a stray
   multiplication like "2 * 3 * 4" stays literal. Anything unmatched
   renders as plain text, which also keeps a half-streamed reply
   (unclosed marker) readable. */
const INLINE_RE =
  /(\*\*(?:\S|\S[\s\S]*?\S)\*\*|__(?:\S|\S[\s\S]*?\S)__|`[^`\n]+`|\*(?:\S|\S[^*\n]*?\S)\*|_(?:\S|\S[^_\n]*?\S)_)/g;

function renderInline(text: string, keyPrefix: string): ReactNode[] {
  const parts = text.split(INLINE_RE);
  return parts.map((part, idx) => {
    const key = `${keyPrefix}-${idx}`;
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={key}>{renderInline(part.slice(2, -2), key)}</strong>;
    }
    if (part.startsWith("__") && part.endsWith("__") && part.length > 4) {
      return <strong key={key}>{renderInline(part.slice(2, -2), key)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code
          key={key}
          className="rounded-[6px] px-1 font-mono text-[15px]"
          style={{ background: "rgba(0,0,0,0.35)" }}
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    if (
      (part.startsWith("*") && part.endsWith("*") && part.length > 2) ||
      (part.startsWith("_") && part.endsWith("_") && part.length > 2)
    ) {
      return <em key={key}>{renderInline(part.slice(1, -1), key)}</em>;
    }
    return <span key={key}>{part}</span>;
  });
}

const HEADING_CLASS: Record<1 | 2 | 3, string> = {
  1: "text-[21px] font-semibold leading-snug",
  2: "text-[19px] font-semibold leading-snug",
  3: "text-[17px] font-semibold leading-snug",
};

export function MarkdownText({ text }: { text: string }) {
  const blocks = parseBlocks(text);
  return (
    <div className="flex min-w-0 flex-col gap-[6px] text-[17px] leading-snug">
      {blocks.map((b, i) => {
        const key = `b-${i}`;
        switch (b.kind) {
          case "heading": {
            const inner = renderInline(b.text, key);
            if (b.level === 1) return <h3 key={key} className={HEADING_CLASS[1]}>{inner}</h3>;
            if (b.level === 2) return <h4 key={key} className={HEADING_CLASS[2]}>{inner}</h4>;
            return <h5 key={key} className={HEADING_CLASS[3]}>{inner}</h5>;
          }
          case "para":
            return (
              <p key={key} className="whitespace-pre-wrap">
                {renderInline(b.text, key)}
              </p>
            );
          case "ul":
            return (
              <ul key={key} className="list-disc space-y-[2px] pl-5">
                {b.items.map((item, j) => (
                  <li key={`${key}-${j}`}>{renderInline(item, `${key}-${j}`)}</li>
                ))}
              </ul>
            );
          case "ol":
            return (
              <ol key={key} className="list-decimal space-y-[2px] pl-5">
                {b.items.map((item, j) => (
                  <li key={`${key}-${j}`}>{renderInline(item, `${key}-${j}`)}</li>
                ))}
              </ol>
            );
          case "code":
            return (
              <pre
                key={key}
                className="max-w-full overflow-x-auto rounded-[10px] px-3 py-2 font-mono text-[14px] leading-relaxed"
                style={{ background: "rgba(0,0,0,0.35)" }}
              >
                <code>{b.text}</code>
              </pre>
            );
          case "hr":
            return <hr key={key} className="border-0 border-t" style={{ borderColor: "var(--border)" }} />;
        }
      })}
    </div>
  );
}
