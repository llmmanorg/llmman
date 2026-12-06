import { useFocusEffect } from "expo-router";
import { useCallback } from "react";

import { stopReading, toggleReading, useReading } from "@/lib/voice/readAloud";
import { useSpeakEngine } from "@/lib/voice/useSpeakEngine";

/** Leaving the screen, including for a page opened over it, stops reading. */
export function useReadAloud(): { reading: string | null; toggle: (key: string, markdown: string) => void } {
  const engine = useSpeakEngine();
  const reading = useReading();
  const toggle = useCallback(
    (key: string, markdown: string) => toggleReading(key, markdown, engine()),
    [engine],
  );
  useFocusEffect(useCallback(() => stopReading, []));
  return { reading, toggle };
}
