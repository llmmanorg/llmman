import { listSections } from "@/app/(drawer)/models";

jest.mock("expo-router", () => ({}));

test.each([
  { popular: "loading" as const, key: "popular-loading" },
  { popular: new Error("Offline"), key: "popular-error" },
  { popular: [], key: "popular-none" },
])("keeps installed models and the search hint before $key", ({ popular, key }) => {
  const sections = listSections({
    filter: "all",
    local: [{ id: "docker.io/ai/qwen3.5:0.8b", loaded: false }],
    localError: null,
    text: "q",
    reference: null,
    searching: false,
    hits: null,
    popular,
  });

  expect(sections.map((section) => section.key)).toEqual(["installed", "too-short", key]);
});
