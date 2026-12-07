// A Gem's editor; its model is used only when the active server offers it. `new` makes a Gem.

import { router, Stack, useLocalSearchParams } from "expo-router";
import { useState } from "react";
import { ScrollView, StyleSheet, Text } from "react-native";
import { KeyboardAvoidingView } from "react-native-keyboard-controller";

import { Button, Field } from "@/components/ui";
import { addGem, findGem, isEdited, resetGem, saveGems, updateGem, useGems, validGem } from "@/lib/gems";
import { chooseModel } from "@/lib/modelChoice";
import { useModels } from "@/lib/ModelsContext";
import { startGemChat } from "@/lib/newChat";
import { font, readable, spacing, useTheme, useTextSizeKey } from "@/lib/theme";

export default function GemEditor() {
  const c = useTheme();
  const sizeKey = useTextSizeKey();
  const { id = "new" } = useLocalSearchParams<{ id: string }>();
  const { store } = useGems();
  const models = useModels();
  const gem = id === "new" ? undefined : findGem(store, id);
  const [name, setName] = useState(gem?.name ?? "");
  const [description, setDescription] = useState(gem?.description ?? "");
  const [instructions, setInstructions] = useState(gem?.instructions ?? "");
  const [model, setModel] = useState(gem?.model ?? "");
  const fields = { name, description, instructions, model };
  const ok = validGem(fields);

  const pickModel = async () => {
    const ref = await chooseModel({
      filter: "chat",
      current: model,
      automatic: "Whatever model the chat has",
      title: "Preferred model",
    });
    if (ref !== null) setModel(ref);
  };

  const save = async (then?: (id: string) => void) => {
    if (!ok) return;
    let savedId = id;
    if (id === "new") {
      const added = addGem(store, fields);
      await saveGems(added.store);
      savedId = added.gem.id;
    } else {
      await saveGems(updateGem(store, id, fields));
    }
    if (then) then(savedId);
    else router.back();
  };

  return (
    <KeyboardAvoidingView key={sizeKey} style={{ flex: 1, backgroundColor: c.background }} behavior="padding">
      <Stack.Screen options={{ title: id === "new" ? "New Gem" : (gem?.name ?? "Gem") }} />
      <ScrollView contentContainerStyle={[styles.content, readable]} keyboardShouldPersistTaps="handled">
        <Field
          label="Name"
          value={name}
          onChangeText={setName}
          autoCapitalize="sentences"
          autoCorrect
          placeholder="Writing editor"
        />
        <Field
          label="Description"
          value={description}
          onChangeText={setDescription}
          autoCapitalize="sentences"
          autoCorrect
          placeholder="One line about what it does"
        />
        <Field
          label="Instructions"
          value={instructions}
          onChangeText={setInstructions}
          multiline
          autoCapitalize="sentences"
          autoCorrect
          style={styles.instructions}
          placeholder="How it should behave, what it knows, how it should answer"
          hint="Sent to the model as the system prompt of every chat started with this Gem."
        />
        <Field
          label="Preferred model"
          value={model ? models.displayName(model) : "Whatever model the chat has"}
          editable={false}
          hint="Used only when the server you are connected to has it."
        />
        <Button title="Choose a model" kind="secondary" onPress={() => void pickModel()} />
        {model ? (
          <Button title="Clear the preferred model" kind="plain" onPress={() => setModel("")} />
        ) : null}
        <Button title="Save" onPress={() => void save()} disabled={!ok} />
        <Button
          title="Save and chat"
          kind="secondary"
          onPress={() => void save((gemId) => startGemChat(gemId))}
          disabled={!ok}
        />
        {gem?.premade && isEdited(store, id) ? (
          <Button
            title="Reset to the original"
            kind="plain"
            onPress={() => {
              void saveGems(resetGem(store, id));
              router.back();
            }}
          />
        ) : null}
        {gem?.premade ? (
          <Text style={{ color: c.textMuted, fontSize: font.small }}>
            This Gem comes with the app. Your changes are kept beside the original, which can be put back.
          </Text>
        ) : null}
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  content: { padding: spacing.lg, gap: spacing.md, paddingBottom: spacing.xl * 2 },
  instructions: { minHeight: 140, textAlignVertical: "top" },
});
