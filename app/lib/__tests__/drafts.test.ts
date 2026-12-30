import { clearDraft, getDraft, setDraft } from "../drafts";

const empty = { text: "", images: [], files: [] };

it("clears one draft without affecting another chat", () => {
  setDraft("a", { ...empty, text: "hello" });
  setDraft("b", { ...empty, text: "world" });
  clearDraft("a");
  expect(getDraft("a")).toBeUndefined();
  expect(getDraft("b")?.text).toBe("world");
});

it("keeps an attachment on its own and forgets a draft when emptied", () => {
  const image = { ...empty, images: ["data:image/png;base64,YQ=="] };
  const file = { ...empty, files: [{ name: "note", text: "hi", bytes: 2, truncated: false }] };
  setDraft("chat", image);
  expect(getDraft("chat")).toEqual(image);
  setDraft("chat", file);
  expect(getDraft("chat")).toEqual(file);
  setDraft("chat", empty);
  expect(getDraft("chat")).toBeUndefined();
});
