import { whereLabel } from "../where";

test("another computer is called by its name or address", () => {
  expect(whereLabel({ name: "studio", url: "http://192.168.1.20:17434" })).toBe("studio");
  expect(whereLabel({ url: "http://192.168.1.20:17434" })).toBe("192.168.1.20:17434");
  expect(whereLabel(null)).toBe("the computer running llmman");
});
