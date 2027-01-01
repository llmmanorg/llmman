import AsyncStorage from "@react-native-async-storage/async-storage";

import {
  __resetAssistants,
  createAssistant,
  editedAssistant,
  getAssistants,
  getAssistantsState,
  loadAssistants,
  parseAssistants,
  updateAssistant,
  updateAssistants,
} from "@/lib/assistants/store";

const draft = {
  name: " Editor ",
  instructions: " Keep it concise. ",
  notes: " Prefers primary sources. ",
  model: "m",
};

beforeEach(async () => {
  __resetAssistants();
  await AsyncStorage.clear();
  await loadAssistants();
});

it("creates a trimmed assistant profile", () => {
  const a = createAssistant(draft, 100, "a1");
  expect(a).toEqual({
    id: "a1",
    name: "Editor",
    instructions: "Keep it concise.",
    notes: "Prefers primary sources.",
    model: "m",
    createdAt: 100,
    updatedAt: 100,
  });
});

it("saves, reloads and edits while keeping serialized writes", async () => {
  await updateAssistants((list) => [...list, createAssistant(draft, 100, "a")]);
  expect(JSON.parse((await AsyncStorage.getItem("llmman.assistants"))!)).toHaveLength(1);
  await loadAssistants();
  expect(getAssistants().map((a) => a.id)).toEqual(["a"]);

  await updateAssistant("a", (a) => editedAssistant(a, { ...draft, name: "Writer", notes: "" }, 200));
  expect(getAssistants()[0]).toMatchObject({
    name: "Writer",
    notes: "",
    createdAt: 100,
    updatedAt: 200,
  });

  await Promise.all([
    updateAssistants((list) => [...list, createAssistant(draft, 300, "b")]),
    updateAssistant("a", (a) => ({ ...a, notes: "Updated" })),
  ]);
  expect(getAssistants().map((a) => a.id)).toEqual(["a", "b"]);
  expect(getAssistants().find((a) => a.id === "a")?.notes).toBe("Updated");
});

it("drops stored values that are not assistant profiles", async () => {
  expect(parseAssistants("not json")).toEqual([]);
  expect(parseAssistants(JSON.stringify([{ id: 1 }, createAssistant(draft, 0, "ok")]))).toHaveLength(1);
  await AsyncStorage.setItem("llmman.assistants", JSON.stringify([{ nope: true }]));
  expect(await loadAssistants()).toEqual([]);
});

it("reports a failed read during an update instead of wiping stored profiles", async () => {
  const a = createAssistant(draft, 100, "a");
  await updateAssistants(() => [a]);
  jest.mocked(AsyncStorage.getItem).mockRejectedValueOnce(new Error("Storage blocked"));
  await expect(updateAssistants((list) => [...list, createAssistant(draft, 200, "b")])).rejects.toThrow(
    "Storage blocked",
  );
  expect(getAssistants()).toEqual([a]);
  expect(JSON.parse((await AsyncStorage.getItem("llmman.assistants"))!)).toEqual([a]);
});

it("reports a failed write and keeps the previous profiles", async () => {
  const a = createAssistant(draft, 100, "a");
  await updateAssistants(() => [a]);
  jest.mocked(AsyncStorage.setItem).mockRejectedValueOnce(new Error("Disk full"));
  await expect(updateAssistants((list) => [...list, createAssistant(draft, 200, "b")])).rejects.toThrow(
    "Disk full",
  );
  expect(getAssistants()).toEqual([a]);
  expect(JSON.parse((await AsyncStorage.getItem("llmman.assistants"))!)).toEqual([a]);
});

it("reports a load failure and retries cleanly", async () => {
  __resetAssistants();
  jest.mocked(AsyncStorage.getItem).mockRejectedValueOnce(new Error("Storage blocked"));
  await expect(loadAssistants()).rejects.toThrow("Storage blocked");
  expect(getAssistantsState()).toMatchObject({ status: "error", error: "Storage blocked" });
  await AsyncStorage.setItem("llmman.assistants", JSON.stringify([createAssistant(draft, 1, "a")]));
  expect((await loadAssistants()).map((a) => a.id)).toEqual(["a"]);
  expect(getAssistantsState().status).toBe("ready");
});
