import { speechText } from "../voice/speech";

describe("speechText", () => {
  it("says a task list's states, as the boxes do", () => {
    expect(speechText("- [x] install llmman\n- [ ] pull a model\n- plain")).toBe(
      "Done, install llmman.\nNot done, pull a model.\nplain.",
    );
  });
});
