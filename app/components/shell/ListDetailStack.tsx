import { Stack } from "expo-router";

import { useMenuHeaderLeft, useStackOptions } from "@/components/shell/Header";
import { usePageHeader } from "@/components/shell/PageHeader";

/** A drawer section with a list page and a `[id]` detail page. */
export function ListDetailStack({ list, detail }: { list: string; detail: string }) {
  const menu = useMenuHeaderLeft();
  const stack = useStackOptions({ sides: true });
  const page = usePageHeader();
  return (
    <Stack screenOptions={{ ...stack, ...page }}>
      <Stack.Screen name="index" options={{ title: list, ...menu }} />
      <Stack.Screen name="[id]" options={{ title: detail, headerBackTitle: list }} />
    </Stack>
  );
}
