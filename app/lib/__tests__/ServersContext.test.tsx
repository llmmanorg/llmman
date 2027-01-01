import { act, render } from "@testing-library/react-native";
import { useEffect, useRef } from "react";

import { ServersProvider, useServers, type ServersState } from "@/lib/ServersContext";
import { loadServers, renameServer, saveServer, type ServerList } from "@/lib/servers";

jest.mock("@/lib/servers", () => ({
  ...jest.requireActual("@/lib/servers"),
  loadServers: jest.fn(),
  saveServer: jest.fn(),
  renameServer: jest.fn(),
  getServerKey: jest.fn(async () => undefined),
}));

const load = loadServers as jest.MockedFunction<typeof loadServers>;
const store = saveServer as jest.MockedFunction<typeof saveServer>;
const rename = renameServer as jest.MockedFunction<typeof renameServer>;

it("a save before the stored list is read builds on that list", async () => {
  const stored: ServerList = { servers: [{ id: "a", url: "http://a:1", addedAt: 1 }], active: "http://a:1" };
  let finishLoad: (l: ServerList) => void = () => {};
  load.mockReturnValue(new Promise((r) => (finishLoad = r)));
  store.mockImplementation(async (l) => l);

  function SaveAtOnce() {
    const { save } = useServers();
    const saved = useRef(false);
    useEffect(() => {
      if (saved.current) return;
      saved.current = true;
      void save({ url: "http://b:2", key: "llmd_x" });
    }, [save]);
    return null;
  }
  await render(
    <ServersProvider>
      <SaveAtOnce />
    </ServersProvider>,
  );
  expect(store).not.toHaveBeenCalled();
  await act(async () => finishLoad(stored));
  expect(store).toHaveBeenCalledWith(stored, { url: "http://b:2", key: "llmd_x" }, undefined);
});

it("renaming the active server keeps its client, and a new key replaces it", async () => {
  const stored: ServerList = { servers: [{ id: "a", url: "http://a:1", addedAt: 1 }], active: "http://a:1" };
  load.mockResolvedValue(stored);
  rename.mockImplementation(async (l, url, name) => ({
    ...l,
    servers: l.servers.map((s) => (s.url === url ? { ...s, name } : s)),
  }));
  const clients: ServersState["client"][] = [];
  let api: ServersState | null = null;
  function Probe() {
    api = useServers();
    clients.push(api.client);
    return null;
  }
  await render(
    <ServersProvider>
      <Probe />
    </ServersProvider>,
  );
  await act(async () => {});
  const before = api!.client;
  expect(before).not.toBeNull();
  clients.length = 0;
  await act(async () => api!.rename("http://a:1", "Laptop"));
  expect(api!.active?.name).toBe("Laptop");
  // Settings saves the name with the key it already had.
  store.mockImplementation(async (l, e) => ({
    ...l,
    servers: l.servers.map((s) => (s.url === e.url ? { ...s, ...(e.name ? { name: e.name } : {}) } : s)),
  }));
  await act(async () => api!.save({ url: "http://a:1", name: "Desk" }, { activate: false }));
  expect(api!.active?.name).toBe("Desk");
  expect(clients.every((c) => c === before)).toBe(true);

  await act(async () => api!.save({ url: "http://a:1", name: "Desk", key: "llmd_new" }, { activate: false }));
  expect(api!.client).not.toBeNull();
  expect(api!.client).not.toBe(before);
});
