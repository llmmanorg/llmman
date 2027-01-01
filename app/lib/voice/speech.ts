// Turns a markdown reply into spoken words, and a streaming reply into sentences to speak as they complete.

import { parseInline, parseMarkdown, type Block, type Inline } from "@/lib/markdown";

const EMOJI = /[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}\u{2B00}-\u{2BFF}\u{FE0F}\u{200D}]/gu;

function inlineText(nodes: Inline[]): string {
  return nodes
    .map((n) => {
      switch (n.type) {
        case "text":
          return n.text;
        case "br":
          return " ";
        case "code":
          return n.text;
        case "link":
          return n.image ? "" : inlineText(n.children);
        default:
          return inlineText(n.children);
      }
    })
    .join("");
}

/** Headings and list items need a closing mark so the voice pauses. */
function ended(text: string): string {
  const t = text.trim();
  return !t || /[.!?…:;]$/.test(t) ? t : `${t}.`;
}

function blockLines(block: Block): string[] {
  switch (block.type) {
    case "paragraph":
      return [inlineText(parseInline(block.text))];
    case "heading":
      return [ended(inlineText(parseInline(block.text)))];
    case "code":
    case "hr":
      return [];
    case "quote":
      return block.children.flatMap(blockLines);
    case "list":
      return block.items.map((item, i) => {
        // Spoken replies carry a task's state too, as the boxes do.
        const task = block.checked[i];
        const state = task == null ? "" : task ? "Done, " : "Not done, ";
        return ended(state + item.flatMap(blockLines).join(" "));
      });
    case "table":
      return block.rows.map((row) => ended(row.map((c) => inlineText(parseInline(c))).join(", ")));
  }
}

export function speechText(markdown: string): string {
  return parseMarkdown(markdown)
    .flatMap(blockLines)
    .map((l) => l.replace(EMOJI, "").replace(/\s+/g, " ").trim())
    .filter(Boolean)
    .join("\n");
}

const ABBREVIATIONS = /\b(?:e\.g|i\.e|etc|vs|mr|mrs|ms|dr|prof|sr|jr|st|no|fig|approx)\.$/i;

/** Shorter fragments wait for their neighbour. */
const MIN_SENTENCE = 24;
const MAX_SENTENCE = 220;

/** A full stop only ends a sentence before whitespace (3.14 is one number) and not after an abbreviation. */
export class SpeechStream {
  private pending = "";
  private prose = "";

  push(delta: string): string[] {
    this.pending += delta;
    this.takeProse();
    return this.sentences(false);
  }

  flush(): string[] {
    // An unclosed fence is code: dropped.
    const fence = this.pending.indexOf("```");
    this.prose += fence < 0 ? this.pending : this.pending.slice(0, fence);
    this.pending = "";
    return this.sentences(true);
  }

  private takeProse() {
    for (;;) {
      const open = this.pending.indexOf("```");
      if (open < 0) {
        // A partial fence marker waits for its next character.
        const keep = /`{1,2}$/.exec(this.pending)?.[0].length ?? 0;
        this.prose += this.pending.slice(0, this.pending.length - keep);
        this.pending = this.pending.slice(this.pending.length - keep);
        return;
      }
      const close = this.pending.indexOf("```", open + 3);
      if (close < 0) {
        this.prose += this.pending.slice(0, open);
        this.pending = this.pending.slice(open);
        return;
      }
      this.prose += this.pending.slice(0, open);
      const lineEnd = this.pending.indexOf("\n", close + 3);
      this.prose += "\n";
      if (lineEnd < 0) {
        this.pending = "";
        return;
      }
      this.pending = this.pending.slice(lineEnd + 1);
    }
  }

  private sentences(final: boolean): string[] {
    const out: string[] = [];
    const emit = (raw: string) => {
      const text = speechText(raw);
      if (text) out.push(text);
    };
    let start = 0;
    const text = this.prose;
    for (let i = 0; i < text.length; i++) {
      const c = text[i]!;
      const next = text[i + 1];
      let cut = false;
      if (c === "\n") cut = text[i - 1] === "\n" || /^\s*([-*+]|\d+[.)])\s/.test(text.slice(i + 1, i + 8));
      else if (c === "." || c === "!" || c === "?" || c === "…")
        cut = next !== undefined && /\s/.test(next) && !ABBREVIATIONS.test(text.slice(start, i + 1));
      if (!cut) {
        if (i - start >= MAX_SENTENCE && (c === "," || c === ";" || c === " ")) cut = true;
        else continue;
      }
      const piece = text.slice(start, i + 1);
      // Short fragments ("Yes." "Sure.") wait for their neighbour unless a line ended.
      if (piece.trim().length < MIN_SENTENCE && c !== "\n") continue;
      emit(piece);
      start = i + 1;
    }
    const rest = text.slice(start);
    if (final) {
      emit(rest);
      this.prose = "";
    } else {
      this.prose = rest;
    }
    return out;
  }
}
