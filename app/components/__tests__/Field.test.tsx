import { render, screen } from "@testing-library/react-native";
import { Platform } from "react-native";

import { Field } from "../ui";

it("uses error as accessibilityHint on native and omits aria-invalid", async () => {
  await render(<Field label="API key" hint="Optional hint" error="Wrong API key" />);
  const input = screen.getByLabelText("API key");
  expect(input.props.accessibilityHint).toBe("Wrong API key");
  expect(input.props["aria-invalid"]).toBeUndefined();
});

it("keeps hint as accessibilityHint when there is no error", async () => {
  await render(<Field label="API key" hint="Optional hint" />);
  const input = screen.getByLabelText("API key");
  expect(input.props.accessibilityHint).toBe("Optional hint");
  expect(input.props["aria-invalid"]).toBeUndefined();
});

it("sets aria-invalid on web when there is an error", async () => {
  jest.replaceProperty(Platform, "OS", "web");
  await render(<Field label="API key" error="Wrong API key" />);
  const input = screen.getByLabelText("API key");
  expect(input.props["aria-invalid"]).toBe(true);
  expect(input.props.accessibilityHint).toBe("Wrong API key");
});

it("omits aria-invalid on web when there is no error", async () => {
  jest.replaceProperty(Platform, "OS", "web");
  await render(<Field label="API key" hint="Optional hint" />);
  const input = screen.getByLabelText("API key");
  expect(input.props["aria-invalid"]).toBeUndefined();
  expect(input.props.accessibilityHint).toBe("Optional hint");
});

it("keeps error precedence over caller accessibilityHint and aria-invalid", async () => {
  jest.replaceProperty(Platform, "OS", "web");
  await render(
    <Field label="API key" error="Wrong API key" accessibilityHint="Caller hint" aria-invalid={false} />,
  );
  const input = screen.getByLabelText("API key");
  expect(input.props["aria-invalid"]).toBe(true);
  expect(input.props.accessibilityHint).toBe("Wrong API key");
});

it("keeps caller accessibilityHint precedence over hint when there is no error", async () => {
  await render(<Field label="API key" hint="Optional hint" accessibilityHint="Caller hint" />);
  const input = screen.getByLabelText("API key");
  expect(input.props.accessibilityHint).toBe("Caller hint");
});
