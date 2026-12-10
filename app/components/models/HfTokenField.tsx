// The optional Hugging Face token for one pull: held in state until the pull
// starts, sent with that request, and kept nowhere else.

import { useState } from "react";

import { Field } from "@/components/ui";

export function useHfToken() {
  const [text, setText] = useState("");
  return { text, setText, clear: () => setText("") };
}

export function HfTokenField({ text, setText }: Pick<ReturnType<typeof useHfToken>, "text" | "setText">) {
  return (
    <Field
      label="Hugging Face token (optional)"
      hint="For a gated or private repository. Sent with this pull only, never saved."
      secure
      value={text}
      onChangeText={setText}
      autoComplete="off"
      textContentType="none"
    />
  );
}
