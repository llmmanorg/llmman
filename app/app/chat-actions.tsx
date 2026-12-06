// A chat's actions: rename, pin, share as text, delete (long press in the list, or ⋯ on the web).

import { router, Stack, useLocalSearchParams } from "expo-router";
import { useState } from "react";
import { ScrollView } from "react-native";
import { KeyboardAvoidingView } from "react-native-keyboard-controller";

import { Button, Field } from "@/components/ui";
import { alert } from "@/lib/alert";
import { conversationText, exportName } from "@/lib/chatExport";
import { dropConversation, openConversation, renameConversation, setPinned } from "@/lib/chatStore";
import { deleteConversation } from "@/lib/conversations";
import { useModels } from "@/lib/ModelsContext";
import { errorText } from "@/lib/errorText";
import { shareText } from "@/lib/shareText";
import { readable, spacing, useTheme, useTextSizeKey } from "@/lib/theme";

export default function ChatActions() {
  const c = useTheme();
  const sizeKey = useTextSizeKey();
  const {
    id = "",
    title = "",
    open,
    pinned,
  } = useLocalSearchParams<{ id: string; title: string; open?: string; pinned?: string }>();
  const [name, setName] = useState(title);
  const models = useModels();

  const pin = async () => {
    await setPinned(id, pinned !== "1");
    router.back();
  };

  const share = async () => {
    try {
      const conv = await openConversation(id);
      if (!conv) throw new Error("This chat could not be read.");
      await shareText(conversationText(conv, models.displayName), exportName(conv.title || title));
      router.back();
    } catch (e) {
      alert("Could not share", errorText(e));
    }
  };

  const rename = async () => {
    await renameConversation(id, name);
    router.back();
  };

  const remove = () =>
    alert(`Delete "${title}"?`, "It is removed from this device.", [
      { text: "Cancel", style: "cancel" },
      {
        text: "Delete",
        style: "destructive",
        onPress: async () => {
          dropConversation(id);
          await deleteConversation(id);
          router.back();
          // Leaving the chat on screen, which no longer exists, for a new one.
          if (open === "1") router.navigate("/");
        },
      },
    ]);

  return (
    <KeyboardAvoidingView key={sizeKey} style={{ flex: 1, backgroundColor: c.background }} behavior="padding">
      <Stack.Screen options={{ title: "Chat" }} />
      <ScrollView
        contentContainerStyle={[{ padding: spacing.xl, gap: spacing.lg }, readable]}
        keyboardShouldPersistTaps="handled"
      >
        <Field
          label="Title"
          value={name}
          onChangeText={setName}
          onSubmitEditing={() => void rename()}
          autoFocus
          selectTextOnFocus
          returnKeyType="done"
        />
        <Button title="Rename" onPress={() => void rename()} disabled={name.trim() === title.trim()} />
        <Button
          title={pinned === "1" ? "Unpin chat" : "Pin chat"}
          kind="secondary"
          onPress={() => void pin()}
          accessibilityHint="Pinned chats stay at the top of the list"
        />
        <Button
          title="Share chat as text"
          kind="secondary"
          onPress={() => void share()}
          accessibilityHint="Opens the share sheet, or downloads a text file in a browser"
        />
        <Button title="Delete chat" kind="danger" onPress={remove} />
      </ScrollView>
    </KeyboardAvoidingView>
  );
}
