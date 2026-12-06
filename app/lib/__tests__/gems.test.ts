import AsyncStorage from "@react-native-async-storage/async-storage";

import {
  addGem,
  duplicateGem,
  ensureGems,
  EMPTY_STORE,
  findGem,
  gemSettings,
  getGems,
  isEdited,
  loadGems,
  modelFor,
  parseStore,
  PREMADE_GEMS,
  removeGem,
  resetGem,
  resolveGems,
  saveGems,
  updateGem,
  validGem,
} from "@/lib/gems";

const fields = { name: " Poet ", description: " Verse ", instructions: " Write poems. ", model: "" };

beforeEach(async () => {
  await AsyncStorage.clear();
  await loadGems();
});

it("ships the five premade Gems", () => {
  expect(resolveGems(EMPTY_STORE).map((g) => g.name)).toEqual([
    "Brainstormer",
    "Writing editor",
    "Coding partner",
    "Learning coach",
    "Career guide",
  ]);
  expect(PREMADE_GEMS.every((g) => g.instructions.length > 40 && g.premade)).toBe(true);
});

it("adds a custom Gem, trimmed, after the premade ones", () => {
  const { store, gem } = addGem(EMPTY_STORE, fields, "g1");
  expect(gem).toEqual({ id: "g1", name: "Poet", description: "Verse", instructions: "Write poems." });
  expect(resolveGems(store).at(-1)).toEqual(gem);
});

it("edits a custom Gem in place", () => {
  const { store } = addGem(EMPTY_STORE, fields, "g1");
  const next = updateGem(store, "g1", { ...fields, name: "Bard", model: "m1" });
  expect(findGem(next, "g1")).toMatchObject({ name: "Bard", model: "m1" });
  expect(next.custom).toHaveLength(1);
});

it("keeps a premade Gem's edit apart, and resets it", () => {
  const id = "premade.brainstormer";
  const edited = updateGem(EMPTY_STORE, id, {
    name: "Ideas",
    description: "d",
    instructions: "Do it.",
    model: "x",
  });
  expect(findGem(edited, id)).toMatchObject({
    name: "Ideas",
    instructions: "Do it.",
    model: "x",
    premade: true,
  });
  expect(isEdited(edited, id)).toBe(true);
  const back = resetGem(edited, id);
  expect(findGem(back, id)).toEqual(PREMADE_GEMS[0]);
  expect(isEdited(back, id)).toBe(false);
});

it("clearing a premade Gem's model leaves it without one", () => {
  const id = "premade.career-guide";
  const s = updateGem(EMPTY_STORE, id, { ...PREMADE_GEMS[4]!, model: "" });
  expect(findGem(s, id)!.model).toBeUndefined();
});

it("deletes a custom Gem, not a premade one", () => {
  const { store } = addGem(EMPTY_STORE, fields, "g1");
  expect(resolveGems(removeGem(store, "g1"))).toHaveLength(5);
  expect(resolveGems(removeGem(EMPTY_STORE, "premade.brainstormer"))).toHaveLength(5);
});

it("duplicates any Gem as a custom one", () => {
  const dup = duplicateGem(EMPTY_STORE, "premade.coding-partner", "d1")!;
  expect(dup.gem).toMatchObject({
    id: "d1",
    name: "Coding partner copy",
    instructions: PREMADE_GEMS[2]!.instructions,
  });
  expect(dup.gem.premade).toBeUndefined();
  expect(duplicateGem(EMPTY_STORE, "nope")).toBeNull();
});

it("a Gem needs a name and instructions", () => {
  expect(validGem(fields)).toBe(true);
  expect(validGem({ ...fields, name: " " })).toBe(false);
  expect(validGem({ ...fields, instructions: "" })).toBe(false);
});

it("applies its instructions as the system prompt, over the server's defaults", () => {
  expect(gemSettings({ instructions: "Be brief." }, { temperature: 0.2, systemPrompt: "old" })).toEqual({
    temperature: 0.2,
    systemPrompt: "Be brief.",
  });
});

it("uses its model only when the server offers it", () => {
  const offered = (ref: string) => ref === "have";
  expect(modelFor({ model: "have" }, offered, "current")).toBe("have");
  expect(modelFor({ model: "gone" }, offered, "current")).toBe("current");
  expect(modelFor({}, offered, "current")).toBe("current");
  expect(modelFor(undefined, offered, "current")).toBe("current");
});

describe("storage", () => {
  it("saves to one device-wide key and loads it back", async () => {
    const { store } = addGem(EMPTY_STORE, fields, "g1");
    await saveGems(
      updateGem(store, "premade.brainstormer", { name: "Ideas", description: "d", instructions: "i" }),
    );
    expect(await AsyncStorage.getAllKeys()).toEqual(["llmman.gems"]);
    getGems();
    const again = await loadGems();
    expect(findGem(again, "g1")!.name).toBe("Poet");
    expect(findGem(again, "premade.brainstormer")!.name).toBe("Ideas");
    expect((await ensureGems()).custom).toHaveLength(1);
  });

  it("survives junk", () => {
    expect(parseStore("nonsense")).toEqual(EMPTY_STORE);
    expect(parseStore(null)).toEqual(EMPTY_STORE);
    const s = parseStore(
      JSON.stringify({
        custom: [{ id: "a", name: "A", description: "", instructions: "x" }, { id: 3 }, null],
        overrides: {
          "premade.brainstormer": { name: "N", bogus: 1 },
          "not.premade": { name: "X" },
          "premade.career-guide": 5,
        },
      }),
    );
    expect(s.custom.map((g) => g.id)).toEqual(["a"]);
    expect(s.overrides).toEqual({ "premade.brainstormer": { name: "N" } });
  });
});
