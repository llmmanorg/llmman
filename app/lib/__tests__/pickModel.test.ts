import { pickModel } from "../pickModel";

test("the flagship the catalogue marks, else the first model that chats", () => {
  expect(pickModel([{ id: "a" }, { id: "b", flagship: true }, { id: "c" }])).toBe("b");
  expect(pickModel([{ id: "embed", chat: false }, { id: "a" }, { id: "b" }])).toBe("a");
  // A flagship that cannot chat is not one to start a chat with.
  expect(pickModel([{ id: "x", chat: false, flagship: true }, { id: "a" }])).toBe("a");
  expect(pickModel([{ id: "only-embeddings", chat: false }])).toBe("only-embeddings");
  expect(pickModel([])).toBeNull();
});
