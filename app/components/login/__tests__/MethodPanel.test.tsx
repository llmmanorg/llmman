import { fireEvent, render, screen } from "@testing-library/react-native";
import { useState } from "react";

import type { LoginMethod } from "@/api/logins";
import { method } from "@/test/loginMethod";
import type { SessionState } from "@/lib/loginSession";

import { Countdown } from "../Countdown";
import { MethodPanel } from "../MethodPanel";

const mockClip = jest.fn(async () => "");
const mockSetClip = jest.fn(async (_text: string) => true);
jest.mock("expo-clipboard", () => ({
  getStringAsync: () => mockClip(),
  setStringAsync: (t: string) => mockSetClip(t),
}));

const mockOpen = jest.fn(async (_url: string) => true);
jest.mock("@/lib/openUrl", () => ({ openUrl: (u: string) => mockOpen(u) }));

const provider = { id: "anthropic", name: "Anthropic" };
const idle: SessionState = { phase: "idle" };

function Panel({
  m,
  state = idle,
  start = jest.fn(),
  now,
}: {
  m: LoginMethod;
  state?: SessionState;
  start?: (request: unknown) => void;
  now?: number;
}) {
  return (
    <MethodPanel
      method={m}
      provider={provider}
      state={state}
      start={start}
      cancel={jest.fn()}
      reset={jest.fn()}
      where="this phone"
      now={now}
    />
  );
}

const key = method("key", "secret", {
  inputs: [{ field: "token", name: "token", label: "API key", required: true }],
});

describe("secret", () => {
  it("shows a masked field, the console link, Paste and Save", async () => {
    await render(<Panel m={key} />);
    const field = screen.getByLabelText("API key");
    expect(field.props.secureTextEntry).toBe(true);
    expect(screen.getByText("Get a key at console.anthropic.com/settings/keys")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Paste" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Save" }).props.accessibilityState.disabled).toBe(true);
  });

  it("opens the console page", async () => {
    await render(<Panel m={key} />);
    await fireEvent.press(screen.getByRole("link", { name: /Get a key at/ }));
    expect(mockOpen).toHaveBeenCalledWith("https://console.anthropic.com/settings/keys");
  });

  it("Paste fills the field from the clipboard; Save sends the key once in the request", async () => {
    mockClip.mockResolvedValueOnce("  sk-ant-api03-abc \n");
    const start = jest.fn();
    await render(<Panel m={key} start={start} />);
    await fireEvent.press(screen.getByRole("button", { name: "Paste" }));
    expect(screen.getByLabelText("API key").props.value).toBe("sk-ant-api03-abc");
    await fireEvent.press(screen.getByRole("button", { name: "Save" }));
    expect(start).toHaveBeenCalledWith({ method: "key", token: "sk-ant-api03-abc" });
  });

  it("the setup-token tab explains the subscription and where the token comes from", async () => {
    const tok = method("setup-token", "secret", {
      inputs: [{ field: "token", name: "token", label: "Setup token", required: true }],
    });
    await render(<Panel m={tok} />);
    expect(screen.getByText(/uses your Claude subscription/)).toBeTruthy();
    expect(screen.getByText("claude setup-token")).toBeTruthy();
    expect(screen.getByPlaceholderText("sk-ant-oat01-")).toBeTruthy();
    expect(screen.queryByText(/Get a key at/)).toBeNull();
  });

  it("the field is empty again once the sign-in is done, and the secret is shown nowhere", async () => {
    function Harness() {
      const [state, setState] = useState<SessionState>(idle);
      return (
        <Panel
          m={key}
          state={state}
          start={() =>
            setState({
              phase: "done",
              method: "key",
              result: { state: "done", id: "anthropic", key_usable: true, env_override: false },
            })
          }
        />
      );
    }
    await render(<Harness />);
    await fireEvent.changeText(screen.getByLabelText("API key"), "sk-ant-secret");
    expect(screen.getByLabelText("API key").props.value).toBe("sk-ant-secret");
    await fireEvent.press(screen.getByRole("button", { name: "Save" }));
    expect(screen.getByLabelText("API key").props.value).toBe("");
    expect(screen.queryByText(/sk-ant-secret/)).toBeNull();
  });

  it("a failed save keeps the error with a field to fix", async () => {
    await render(
      <Panel m={key} state={{ phase: "failed", method: "key", message: "That key was refused." }} />,
    );
    expect(screen.getByText("That key was refused.")).toBeTruthy();
    expect(screen.getByLabelText("API key")).toBeTruthy();
  });

  it("a state about another method is not shown", async () => {
    await render(<Panel m={key} state={{ phase: "failed", method: "device", message: "Other failure" }} />);
    expect(screen.queryByText("Other failure")).toBeNull();
  });
});

describe("device", () => {
  const dev = method("device", "device");
  const pending: SessionState = {
    phase: "pending",
    method: "device",
    flow: "f1",
    step: { kind: "device", user_code: "ABCD-1234", url: "https://auth.example/device", expires_in: 900 },
    expiresAt: 1_000_000 + 125_000,
  };

  it("starts with one button", async () => {
    const start = jest.fn();
    await render(<Panel m={dev} start={start} />);
    await fireEvent.press(screen.getByRole("button", { name: "Sign in with Anthropic" }));
    expect(start).toHaveBeenCalledWith({ method: "device" });
  });

  it("shows the code large, Copy, Open sign-in page, and the countdown", async () => {
    await render(<Panel m={dev} state={pending} now={1_000_000} />);
    expect(screen.getByTestId("device-code").props.children).toBe("ABCD-1234");
    expect(screen.getByText("Waiting for approval")).toBeTruthy();
    expect(screen.getByTestId("countdown-time").props.children).toBe("2:05");
    await fireEvent.press(screen.getByRole("button", { name: "Copy" }));
    expect(mockSetClip).toHaveBeenCalledWith("ABCD-1234");
    await fireEvent.press(screen.getByRole("button", { name: "Open sign-in page" }));
    expect(mockOpen).toHaveBeenCalledWith("https://auth.example/device");
  });

  it("an expired code says so and offers Try again", async () => {
    await render(<Panel m={dev} state={pending} now={1_000_000 + 130_000} />);
    expect(screen.getByText("This code has expired")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Try again" })).toBeTruthy();
  });

  it("a failure shows the daemon's error and Try again", async () => {
    await render(
      <Panel m={dev} state={{ phase: "failed", method: "device", message: "The code was denied." }} />,
    );
    expect(screen.getByText("The code was denied.")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Try again" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Sign in with Anthropic" })).toBeNull();
  });
});

describe("browser", () => {
  const br = method("oauth", "browser");

  it("opens the page once when the flow starts and waits for the browser to come back", async () => {
    mockOpen.mockClear();
    const state: SessionState = {
      phase: "pending",
      method: "oauth",
      flow: "f2",
      step: { kind: "browser", url: "https://openrouter.ai/auth?x=1" },
      expiresAt: null,
    };
    await render(<Panel m={br} state={state} />);
    expect(mockOpen).toHaveBeenCalledTimes(1);
    expect(mockOpen).toHaveBeenCalledWith("https://openrouter.ai/auth?x=1");
    expect(screen.getByText("Waiting for the browser to come back")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Cancel" })).toBeTruthy();
  });

  it("from a client that is not on the computer, the daemon's message replaces the button", async () => {
    await render(
      <Panel m={method("oauth", "browser", { unavailable: "Finish on the computer running llmman." })} />,
    );
    expect(screen.getByText("Finish on the computer running llmman.")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Sign in with Anthropic" })).toBeNull();
  });
});

describe("local", () => {
  it("says it reads this phone's files, and sends the fields the method needs", async () => {
    const start = jest.fn();
    const local = method("token-file", "local", {
      inputs: [{ field: "file", name: "file", label: "Key file path", required: true }],
    });
    await render(<Panel m={local} start={start} />);
    expect(screen.getByText(/reads files and tools on this phone/)).toBeTruthy();
    expect(screen.getByRole("button", { name: "Use this" }).props.accessibilityState.disabled).toBe(true);
    await fireEvent.changeText(screen.getByLabelText("Key file path"), "/data/key");
    await fireEvent.press(screen.getByRole("button", { name: "Use this" }));
    expect(start).toHaveBeenCalledWith({ method: "token-file", file: "/data/key" });
  });

  it("named parameters go in params", async () => {
    const start = jest.fn();
    const aws = method("aws-profile", "local", {
      inputs: [{ field: "param", name: "profile", label: "Profile", required: true }],
    });
    await render(<Panel m={aws} start={start} />);
    await fireEvent.changeText(screen.getByLabelText("Profile"), "work");
    await fireEvent.press(screen.getByRole("button", { name: "Use this" }));
    expect(start).toHaveBeenCalledWith({ method: "aws-profile", params: { profile: "work" } });
  });
});

describe("Countdown", () => {
  it("counts down and expires", async () => {
    const { rerender } = await render(<Countdown expiresAt={100_000} now={40_000} />);
    expect(screen.getByTestId("countdown-time").props.children).toBe("1:00");
    await rerender(<Countdown expiresAt={100_000} now={99_001} />);
    expect(screen.getByTestId("countdown-time").props.children).toBe("0:01");
    await rerender(<Countdown expiresAt={100_000} now={100_000} />);
    expect(screen.getByText("This code has expired")).toBeTruthy();
    expect(screen.queryByTestId("countdown-time")).toBeNull();
  });
});
