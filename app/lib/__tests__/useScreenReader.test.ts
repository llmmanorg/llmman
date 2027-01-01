import { act, renderHook, waitFor } from "@testing-library/react-native";
import { AccessibilityInfo, Platform } from "react-native";

import { useScreenReader } from "../useScreenReader";

describe("useScreenReader", () => {
  const isScreenReaderEnabled = jest.spyOn(AccessibilityInfo, "isScreenReaderEnabled");
  const addEventListener = jest.spyOn(AccessibilityInfo, "addEventListener");
  let screenReaderChanged: ((enabled: boolean) => void) | undefined;
  let remove: jest.Mock;

  beforeEach(() => {
    screenReaderChanged = undefined;
    remove = jest.fn();
    isScreenReaderEnabled.mockReset().mockResolvedValue(false);
    addEventListener.mockReset().mockImplementation((event, listener) => {
      if (event === "screenReaderChanged") screenReaderChanged = listener as (enabled: boolean) => void;
      return { remove } as unknown as ReturnType<typeof AccessibilityInfo.addEventListener>;
    });
  });

  it("reads whether a screen reader is on", async () => {
    isScreenReaderEnabled.mockResolvedValue(true);
    const { result } = await renderHook(() => useScreenReader());
    await waitFor(() => expect(result.current).toBe(true));
  });

  it("ignores the initial answer when a change event arrives first", async () => {
    let resolveInitial: (enabled: boolean) => void = () => {};
    isScreenReaderEnabled.mockImplementationOnce(
      () =>
        new Promise<boolean>((resolve) => {
          resolveInitial = resolve;
        }),
    );
    const { result } = await renderHook(() => useScreenReader());
    await act(async () => screenReaderChanged?.(true));
    expect(result.current).toBe(true);
    await act(async () => resolveInitial(false));
    expect(result.current).toBe(true);
  });

  it("ignores the initial answer after unmount and removes the listener", async () => {
    let resolveInitial: (enabled: boolean) => void = () => {};
    isScreenReaderEnabled.mockImplementationOnce(
      () =>
        new Promise<boolean>((resolve) => {
          resolveInitial = resolve;
        }),
    );
    const { unmount } = await renderHook(() => useScreenReader());
    await unmount();
    expect(remove).toHaveBeenCalledTimes(1);
    await act(async () => resolveInitial(true));
  });

  it("asks nothing on the web", async () => {
    const platform = jest.replaceProperty(Platform, "OS", "web");
    try {
      const { result } = await renderHook(() => useScreenReader());
      expect(result.current).toBe(false);
      expect(isScreenReaderEnabled).not.toHaveBeenCalled();
    } finally {
      platform.restore();
    }
  });
});
