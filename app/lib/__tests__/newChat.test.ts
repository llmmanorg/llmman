import { consumeRequest, isPendingRequest, requestNewChat } from "../newChat";

test("a request made before the home screen first showed is still pending", () => {
  requestNewChat({ prompt: "hi" });
  const made = { id: 1, prompt: "hi" };
  expect(isPendingRequest(made)).toBe(true);
  consumeRequest(made);
  expect(isPendingRequest(made)).toBe(false);
  expect(isPendingRequest({ id: 2 })).toBe(true);
});
