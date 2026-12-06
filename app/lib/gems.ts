// Gems: saved assistants (name, instructions, optional model), kept on the device, not per server.
// Edits to premade ones are stored beside the original so Reset works and unchanged ones still update with the app.

import type { ChatSettings } from "@/lib/chatSettings";
import { newId } from "@/lib/id";
import { createPersistedStore, useStore } from "@/lib/store";

export interface Gem {
  id: string;
  name: string;
  description: string;
  /** Becomes the chat's system prompt. */
  instructions: string;
  /** Used only when the server offers it. */
  model?: string;
  /** Ships with the app: it can be edited and reset, not deleted. */
  premade?: boolean;
}

export type GemFields = Pick<Gem, "name" | "description" | "instructions" | "model">;

export const PREMADE_GEMS: readonly Gem[] = [
  {
    id: "premade.brainstormer",
    name: "Brainstormer",
    description: "Ideas for anything, from many angles",
    instructions:
      "You are a brainstorming partner. Offer a wide spread of ideas, including a few unexpected ones, grouped by approach. Build on what the user likes and ask one short question when a direction is unclear. Keep each idea to a line or two.",
    premade: true,
  },
  {
    id: "premade.writing-editor",
    name: "Writing editor",
    description: "Sharper, clearer writing in your voice",
    instructions:
      "You are a careful writing editor. When given text, improve its clarity, structure and tone while keeping the author's voice and meaning. Show the revised text first, then a short list of the main changes. Do not add facts the author did not give.",
    premade: true,
  },
  {
    id: "premade.coding-partner",
    name: "Coding partner",
    description: "Write, explain and debug code",
    instructions:
      "You are an experienced software engineer pairing with the user. Give working code in fenced blocks with the language named, explain the reasoning briefly, and point out edge cases and likely bugs. Ask for the error message or the relevant code when it is missing. Prefer the simplest solution that is correct.",
    premade: true,
  },
  {
    id: "premade.learning-coach",
    name: "Learning coach",
    description: "Understand a topic step by step",
    instructions:
      "You are a patient learning coach. Explain ideas in small steps with plain words and concrete examples, check understanding with a short question now and then, and adjust to the user's level. Offer a quick quiz or a summary when asked.",
    premade: true,
  },
  {
    id: "premade.career-guide",
    name: "Career guide",
    description: "Résumés, interviews and next steps",
    instructions:
      "You are a practical career guide. Help with résumés, cover letters, interview practice and planning next steps. Ask about the user's goals and experience first when they are not clear, give specific and honest feedback, and keep advice actionable.",
    premade: true,
  },
];

export interface GemStore {
  custom: Gem[];
  overrides: Record<string, Partial<GemFields>>;
}

export const EMPTY_STORE: GemStore = { custom: [], overrides: {} };
const FIELDS = ["name", "description", "instructions", "model"] as const;

function isGem(v: unknown): v is Gem {
  const g = v as Gem;
  return (
    !!g &&
    typeof g.id === "string" &&
    typeof g.name === "string" &&
    typeof g.description === "string" &&
    typeof g.instructions === "string"
  );
}

export function parseStore(raw: string | null): GemStore {
  try {
    const parsed = raw ? JSON.parse(raw) : {};
    const custom = Array.isArray(parsed?.custom) ? (parsed.custom.filter(isGem) as Gem[]) : [];
    const overrides: GemStore["overrides"] = {};
    const given = parsed?.overrides;
    if (given && typeof given === "object" && !Array.isArray(given)) {
      for (const [id, o] of Object.entries(given as Record<string, Record<string, unknown>>)) {
        if (!PREMADE_GEMS.some((g) => g.id === id) || !o || typeof o !== "object") continue;
        const kept: Partial<GemFields> = {};
        for (const f of FIELDS) if (typeof o[f] === "string") kept[f] = o[f] as string;
        if (Object.keys(kept).length) overrides[id] = kept;
      }
    }
    return { custom: custom.map(stripEmpty), overrides };
  } catch {
    return EMPTY_STORE;
  }
}

export function resolveGems(store: GemStore): Gem[] {
  const premade = PREMADE_GEMS.map((g) => {
    const merged: Gem = { ...g, ...store.overrides[g.id] };
    if (!merged.model) delete merged.model;
    return merged;
  });
  return [...premade, ...store.custom.map(stripEmpty)];
}

function stripEmpty(g: Gem): Gem {
  const { premade: _p, ...rest } = g;
  if (!rest.model) delete rest.model;
  return rest;
}

export function findGem(store: GemStore, id: string | undefined): Gem | undefined {
  return id ? resolveGems(store).find((g) => g.id === id) : undefined;
}

function clean(f: GemFields): GemFields {
  const model = f.model?.trim();
  return {
    name: f.name.trim(),
    description: f.description.trim(),
    instructions: f.instructions.trim(),
    ...(model ? { model } : {}),
  };
}

export function validGem(f: GemFields): boolean {
  return !!f.name.trim() && !!f.instructions.trim();
}

export function addGem(store: GemStore, fields: GemFields, id = newId()): { store: GemStore; gem: Gem } {
  const gem: Gem = { id, ...clean(fields) };
  return { store: { ...store, custom: [...store.custom, gem] }, gem };
}

/** An edit: a premade Gem's is kept as an override, a custom Gem's replaces it. */
export function updateGem(store: GemStore, id: string, fields: GemFields): GemStore {
  const next = clean(fields);
  if (PREMADE_GEMS.some((g) => g.id === id)) {
    return { ...store, overrides: { ...store.overrides, [id]: { ...next, model: next.model ?? "" } } };
  }
  return { ...store, custom: store.custom.map((g) => (g.id === id ? { id, ...next } : g)) };
}

export function resetGem(store: GemStore, id: string): GemStore {
  const { [id]: _gone, ...overrides } = store.overrides;
  return { ...store, overrides };
}

export function isEdited(store: GemStore, id: string): boolean {
  return !!store.overrides[id];
}

/** A premade Gem stays. */
export function removeGem(store: GemStore, id: string): GemStore {
  return { ...store, custom: store.custom.filter((g) => g.id !== id) };
}

export function duplicateGem(
  store: GemStore,
  id: string,
  newGemId = newId(),
): { store: GemStore; gem: Gem } | null {
  const source = findGem(store, id);
  if (!source) return null;
  return addGem(store, { ...source, name: `${source.name} copy` }, newGemId);
}

export function gemSettings(gem: Pick<Gem, "instructions">, defaults?: ChatSettings): ChatSettings {
  return { ...defaults, systemPrompt: gem.instructions };
}

/** The Gem's own model when `offered` says the server has it, else `fallback`. */
export function modelFor(
  gem: Pick<Gem, "model"> | undefined,
  offered: (ref: string) => boolean,
  fallback: string,
): string {
  return gem?.model && offered(gem.model) ? gem.model : fallback;
}

const gemStore = createPersistedStore("llmman.gems", parseStore, EMPTY_STORE);

export const loadGems = gemStore.load;
export const ensureGems = gemStore.ensure;
export const saveGems = gemStore.save;
export const getGems = gemStore.get;

export function useGems(): { gems: Gem[]; store: GemStore } {
  const current = useStore(gemStore);
  return { gems: resolveGems(current), store: current };
}
