import { act, renderHook } from "@testing-library/react-native";
import type { ReactNode } from "react";

import { ApiError } from "@/api/client";
import { explain } from "@/api/errors";

import { ModelsProvider, useModels, useProviderLists } from "../ModelsContext";

const mockClient = {
  url: "https://example.test",
  listLocal: async () => [],
  listLocalDetailed: async () => [],
  listProviders: async () => [
    { id: "a", name: "A", key_usable: true },
    { id: "b", name: "B", key_usable: true },
  ],
  providerModels: jest.fn(),
};
let mockActive = mockClient;
jest.mock("@/lib/ServersContext", () => ({
  useServers: () => ({ client: mockActive, active: { url: mockActive.url } }),
}));
beforeEach(() => {
  mockActive = mockClient;
});

const wrapper = ({ children }: { children: ReactNode }) => <ModelsProvider>{children}</ModelsProvider>;

test.each([false, true])("a failed list can be retried (refresh first: %s)", async (refresh) => {
  mockClient.providerModels.mockReset().mockRejectedValueOnce(new Error("Busy")).mockResolvedValueOnce([]);
  const { result } = await renderHook(() => useModels(), { wrapper });
  await act(async () => result.current.loadProvider("a"));
  expect(result.current.providers[0]).toMatchObject({ models: [], error: new Error("Busy") });

  // A successful empty response from another provider stays cached.
  await act(async () => result.current.loadProvider("b"));
  if (refresh) {
    await act(async () => result.current.refresh());
    expect(result.current.providers[0]?.models).toBeNull();
    expect(result.current.providers[0]?.error).toBeUndefined();
    expect(result.current.providers[1]?.models).toEqual([]);
  }

  mockClient.providerModels.mockResolvedValueOnce([{ id: "ready" }]);
  await act(async () => result.current.loadProvider("a"));
  expect(result.current.providers[0]?.models).toEqual([{ id: "ready" }]);
  expect(result.current.providers[0]?.error).toBeUndefined();
  expect(mockClient.providerModels.mock.calls).toEqual([["a"], ["b"], ["a"]]);
});

test("a selected provider stops on error until reopened", async () => {
  mockClient.providerModels
    .mockReset()
    .mockRejectedValueOnce(new Error("Busy"))
    .mockResolvedValueOnce([{ id: "ready" }]);
  const { result, rerender } = await renderHook(
    () => ({ lists: useProviderLists("a", true), models: useModels() }),
    { wrapper },
  );
  await rerender({});
  expect(mockClient.providerModels).toHaveBeenCalledTimes(1);
  expect(result.current.models.providers[0]?.error?.message).toBe("Busy");

  await act(async () => result.current.lists.toggle("a"));
  expect(mockClient.providerModels).toHaveBeenCalledTimes(1);
  await act(async () => result.current.lists.toggle("a"));
  expect(mockClient.providerModels).toHaveBeenCalledTimes(2);
  expect(result.current.models.providers[0]?.models).toEqual([{ id: "ready" }]);
  expect(result.current.models.providers[0]?.error).toBeUndefined();
});

test("two pickers can share one in-flight request", async () => {
  mockClient.providerModels.mockReset().mockResolvedValue([{ id: "ready" }]);
  const { result } = await renderHook(() => useModels(), { wrapper });
  await act(async () => {
    await Promise.all([result.current.loadProvider("a"), result.current.loadProvider("a")]);
  });
  expect(mockClient.providerModels).toHaveBeenCalledTimes(1);
  expect(result.current.providers[0]?.models).toEqual([{ id: "ready" }]);
});

test("a new server can load the same provider while the old request is pending", async () => {
  let fail!: (error: Error) => void;
  mockClient.providerModels.mockReset().mockReturnValueOnce(
    new Promise((_, reject) => {
      fail = reject;
    }),
  );
  const { result, rerender } = await renderHook(
    () => ({ lists: useProviderLists("a", true), models: useModels() }),
    { wrapper },
  );
  expect(mockClient.providerModels).toHaveBeenCalledTimes(1);
  mockActive = {
    ...mockClient,
    url: "https://other.test",
    providerModels: jest.fn().mockResolvedValue([{ id: "new" }]),
  };
  await rerender({});
  await act(async () => fail(new Error("Old server")));
  expect(mockActive.providerModels).toHaveBeenCalledTimes(1);
  expect(result.current.models.providers[0]?.models).toEqual([{ id: "new" }]);
  expect(result.current.models.providers[0]?.error).toBeUndefined();
});

test("a rejected daemon key keeps the repair action", async () => {
  mockClient.providerModels.mockReset().mockRejectedValueOnce(new ApiError("Rejected", 401, "http", true));
  const { result } = await renderHook(() => useModels(), { wrapper });
  await act(async () => result.current.loadProvider("a"));
  expect(explain(result.current.providers[0]?.error, mockClient).keyRejected).toBe(true);
});

function pending(models: string[]) {
  let answer!: () => void;
  const client = {
    ...mockClient,
    showModel: async () => ({ capabilities: ["completion"] }),
    listLocal: () =>
      new Promise<{ id: string; loaded: boolean }[]>(
        (r) => (answer = () => r(models.map((id) => ({ id, loaded: false })))),
      ),
  } as unknown as typeof mockClient;
  return { client, answer: () => answer() };
}

test("a late answer from the previous server leaves the new server's models", async () => {
  const old = pending(["old-model"]);
  mockActive = old.client;
  const { result, rerender } = await renderHook(() => useModels(), { wrapper });
  const next = pending(["new-model"]);
  mockActive = { ...next.client, url: "https://other.test" };
  await rerender({});

  await act(async () => old.answer());
  expect(result.current.local).toEqual([]);
  expect(result.current.loading).toBe(true);

  await act(async () => next.answer());
  expect(result.current.local.map((m) => m.id)).toEqual(["new-model"]);
  expect(result.current.loading).toBe(false);
});

test("switching away and back drops the first answer from the same server", async () => {
  const first = pending(["first"]);
  mockActive = first.client;
  const { result, rerender } = await renderHook(() => useModels(), { wrapper });
  mockActive = { ...pending([]).client, url: "https://other.test" };
  await rerender({});
  const again = pending(["again"]);
  mockActive = again.client;
  await rerender({});

  await act(async () => again.answer());
  await act(async () => first.answer());
  expect(result.current.local.map((m) => m.id)).toEqual(["again"]);
});
