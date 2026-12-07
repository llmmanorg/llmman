import { consumeRequest, isPendingRequest, requestNewChat } from "../newChat";

jest.mock("expo-router", () => ({ router: { navigate: jest.fn() } }));

test("a request made before the home screen first showed is still pending", () => {
  requestNewChat({ gem: "g1" });
  const made = { id: 1, gem: "g1" };
  expect(isPendingRequest(made)).toBe(true);
  consumeRequest(made);
  expect(isPendingRequest(made)).toBe(false);
  expect(isPendingRequest({ id: 2 })).toBe(true);
});
