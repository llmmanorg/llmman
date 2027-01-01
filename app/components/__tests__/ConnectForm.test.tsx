import { fireEvent, render, screen, waitFor } from "@testing-library/react-native";
import { Platform } from "react-native";

import { ConnectForm } from "../ConnectForm";
import { checkServer, redeemCode } from "@/lib/connect";

jest.mock("expo-camera", () => ({ CameraView: () => null, useCameraPermissions: () => [null, jest.fn()] }));
jest.mock("expo-symbols", () => ({ SymbolView: () => null }));
jest.mock("@/lib/connect", () => ({ checkServer: jest.fn(), redeemCode: jest.fn() }));

const mockSave = jest.fn(async () => {});
jest.mock("@/lib/ServersContext", () => ({
  useServers: () => ({ save: mockSave, servers: [{ id: "s", url: "http://10.0.0.77:17435", addedAt: 1 }] }),
}));

const check = checkServer as jest.MockedFunction<typeof checkServer>;
const redeem = redeemCode as jest.MockedFunction<typeof redeemCode>;

beforeEach(() => {
  mockSave.mockClear();
  check.mockReset();
  redeem.mockReset();
});

const savedServer = { url: "http://10.0.0.77:17435", key: "bad-key" };

async function fill(address: string, key?: string) {
  await render(<ConnectForm onConnected={onConnected} />);
  await fireEvent.changeText(screen.getByLabelText("Address"), address);
  if (key !== undefined) await fireEvent.changeText(screen.getByLabelText("API key"), key);
}

const onConnected = jest.fn();
beforeEach(() => onConnected.mockClear());

it("never saves a known server's new key when the check fails", async () => {
  check.mockResolvedValue({ ok: false, field: "key", problem: "unauthorized", message: "rejected" });
  await fill(savedServer.url, savedServer.key);
  await fireEvent.press(screen.getByRole("button", { name: "Update server" }));
  expect(await screen.findByText("Wrong API key")).toBeTruthy();
  expect(mockSave).not.toHaveBeenCalled();
  expect(onConnected).not.toHaveBeenCalled();
});

it("says a key is needed when none was sent", async () => {
  check.mockResolvedValue({ ok: false, field: "key", problem: "unauthorized", message: "needs a key" });
  await fill(savedServer.url);
  await fireEvent.press(screen.getByRole("button", { name: "Update server" }));
  expect(await screen.findByText("API key needed")).toBeTruthy();
});

it("saves only what passed the check", async () => {
  check.mockResolvedValue({ ok: true, url: savedServer.url, key: "good", version: "0.1.0" });
  await fill(savedServer.url, "good");
  await fireEvent.press(screen.getByRole("button", { name: "Update server" }));
  await waitFor(() => expect(onConnected).toHaveBeenCalled());
  expect(mockSave).toHaveBeenCalledWith({ url: savedServer.url, key: "good" });
});

async function pairWith(address: string, code: string) {
  await fill(address);
  await fireEvent.press(screen.getByRole("button", { name: "Pairing code" }));
  await fireEvent.changeText(screen.getByLabelText("Pairing code"), code);
  await fireEvent.press(screen.getByRole("button", { name: "Pair" }));
}

describe("where to find a pairing code", () => {
  const hint =
    "On the computer, run llmman pair, or open the web UI's Settings and choose Connect a phone. Then scan the code it shows.";

  it("shows the instruction next to the scan button on a phone", async () => {
    await render(<ConnectForm onConnected={onConnected} />);
    expect(screen.getByText(hint)).toBeTruthy();
    expect(screen.getByRole("button", { name: "Scan QR code" })).toBeTruthy();
  });

  it("shows no instruction on the web, which has no scan button", async () => {
    const os = jest.replaceProperty(Platform, "OS", "web");
    try {
      await render(<ConnectForm onConnected={onConnected} />);
      expect(screen.queryByText(hint)).toBeNull();
      expect(screen.queryByRole("button", { name: "Scan QR code" })).toBeNull();
    } finally {
      os.restore();
    }
  });
});

describe("pairing codes", () => {
  it("pairs with a typed code and saves the token", async () => {
    redeem.mockResolvedValue({ ok: true, url: "http://10.0.0.2:17434", code: "GM5307Z3", token: "llmd_x" });
    check.mockResolvedValue({ ok: true, url: "http://10.0.0.2:17434", key: "llmd_x", version: "0.1.0" });
    await pairWith("10.0.0.2", "gm53-07z3");
    await waitFor(() => expect(onConnected).toHaveBeenCalled());
    expect(redeem.mock.calls[0]![0]).toMatchObject({ address: "10.0.0.2", code: "gm53-07z3" });
    expect(check.mock.calls[0]![0]).toEqual({ address: "http://10.0.0.2:17434", key: "llmd_x" });
    expect(mockSave).toHaveBeenCalledWith({ url: "http://10.0.0.2:17434", key: "llmd_x" });
  });

  it("keeps the token when the check after pairing fails, and retries with it", async () => {
    redeem.mockResolvedValue({ ok: true, url: "http://10.0.0.2:17434", code: "GM5307Z3", token: "llmd_x" });
    check.mockResolvedValueOnce({ ok: false, field: "address", problem: "timeout", message: "slow" });
    check.mockResolvedValueOnce({ ok: true, url: "http://10.0.0.2:17434", key: "llmd_x", version: "0.1.0" });
    await pairWith("10.0.0.2", "gm53-07z3");
    expect(await screen.findByText("No answer")).toBeTruthy();
    // The name went with the code; a retry cannot change it.
    expect(screen.getByLabelText("This device's name").props.editable).toBe(false);
    await fireEvent.press(screen.getByRole("button", { name: "Pair" }));
    await waitFor(() => expect(onConnected).toHaveBeenCalled());
    expect(redeem).toHaveBeenCalledTimes(1);
    expect(check).toHaveBeenLastCalledWith(
      { address: "http://10.0.0.2:17434", key: "llmd_x" },
      expect.anything(),
    );
  });

  it("opens on the code for an llmman://pair link, and waits for Pair", async () => {
    await render(
      <ConnectForm initial={{ url: savedServer.url, code: "AAAA1111" }} onConnected={onConnected} />,
    );
    expect(screen.getByRole("button", { name: "Pair" })).toBeTruthy();
    expect(redeem).not.toHaveBeenCalled();
  });
});
