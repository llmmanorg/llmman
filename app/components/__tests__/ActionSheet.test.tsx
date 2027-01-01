import { fireEvent, render, screen } from "@testing-library/react-native";

import { ActionSheet } from "../ActionSheet";

jest.mock("react-native-safe-area-context", () => ({
  useSafeAreaInsets: () => ({ top: 0, bottom: 0, left: 0, right: 0 }),
}));

function inside(node: { parent: unknown }, ancestor: unknown): boolean {
  let parent = node.parent as { parent: unknown } | null;
  while (parent) {
    if (parent === ancestor) return true;
    parent = parent.parent as { parent: unknown } | null;
  }
  return false;
}

it("keeps action rows focusable beside the Close backdrop", async () => {
  const onClose = jest.fn();
  const onCopy = jest.fn();
  await render(
    <ActionSheet
      visible
      title="Reply"
      actions={[
        { label: "Copy", onPress: onCopy },
        { label: "Read aloud", onPress: jest.fn() },
      ]}
      onClose={onClose}
    />,
  );
  const close = screen.getByRole("button", { name: "Close" });
  const copy = screen.getByRole("button", { name: "Copy" });
  const read = screen.getByRole("button", { name: "Read aloud" });
  expect(inside(copy, close)).toBe(false);
  expect(inside(read, close)).toBe(false);

  await fireEvent.press(copy);
  expect(onCopy).toHaveBeenCalledTimes(1);
  expect(onClose).toHaveBeenCalledTimes(1);
  await fireEvent.press(close);
  expect(onClose).toHaveBeenCalledTimes(2);
});
