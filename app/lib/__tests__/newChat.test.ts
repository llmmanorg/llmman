import { act, renderHook } from "@testing-library/react-native";

import {
  __resetNewChat,
  consumeRequest,
  isPendingRequest,
  requestNewChat,
  useNewChatRequest,
} from "../newChat";

test("a request made before the home screen first showed is still pending", () => {
  __resetNewChat();
  requestNewChat({ prompt: "hi" });
  const made = { id: 1, prompt: "hi" };
  expect(isPendingRequest(made)).toBe(true);
  consumeRequest(made);
  expect(isPendingRequest(made)).toBe(false);
  expect(isPendingRequest({ id: 2 })).toBe(true);
});

test("a new chat request can name the assistant to start with", async () => {
  __resetNewChat();
  const { result } = await renderHook(() => useNewChatRequest());
  await act(async () => {
    requestNewChat({ assistant: "a1" });
  });
  expect(result.current).toMatchObject({ id: 1, assistant: "a1" });
  expect(isPendingRequest(result.current)).toBe(true);
});
