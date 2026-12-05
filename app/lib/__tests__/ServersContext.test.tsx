import { act, render } from "@testing-library/react-native";
import { useEffect, useRef } from "react";

import { ServersProvider, useServers } from "@/lib/ServersContext";
import { loadServers, saveServer, type ServerList } from "@/lib/servers";

jest.mock("@/lib/servers", () => ({
  ...jest.requireActual("@/lib/servers"),
  loadServers: jest.fn(),
  saveServer: jest.fn(),
  getServerKey: jest.fn(async () => undefined),
}));

const load = loadServers as jest.MockedFunction<typeof loadServers>;
const store = saveServer as jest.MockedFunction<typeof saveServer>;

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
