// A conversation; the home screen shows a fresh one, and Task mode turns the text into a new task.

import * as Haptics from "expo-haptics";
import { router, Stack } from "expo-router";
import { useIsFocused } from "expo-router/react-navigation";
import { useEffect, useRef, useState } from "react";
import {
  FlatList,
  Platform,
  Pressable,
  StyleSheet,
  Text,
  View,
  type NativeSyntheticEvent,
  type TextInputInstance,
  type TextInputKeyPressEvent,
  type ViewInstance,
} from "react-native";
import { KeyboardAvoidingView } from "react-native-keyboard-controller";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { hostLabel } from "@/api/serverUrl";
import { AttachSheet } from "@/components/chat/AttachSheet";
import { Composer } from "@/components/chat/Composer";
import { HomeEmpty, hello, SUGGESTIONS } from "@/components/chat/HomeEmpty";
import { KindToggle } from "@/components/chat/KindToggle";
import type { PromptMode } from "@/components/chat/ModeToggle";
import { MessageView } from "@/components/chat/MessageView";
import { Icon } from "@/components/Icon";
import { ModelTitle, usePageSides, useWide } from "@/components/shell/Header";
import { alert } from "@/lib/alert";
import { MAX_IMAGES, pickImages, prepareImage } from "@/lib/attachments";
import { exportName } from "@/lib/chatExport";
import {
  editFrom,
  openConversation,
  retry,
  send,
  setMediaOptions,
  setModel,
  stop,
  useConversation,
} from "@/lib/chatStore";
import { errorText } from "@/lib/errorText";
import { pickTextFiles, readTextFiles } from "@/lib/fileAttach";
import { MAX_FILES, type AttachedFile } from "@/lib/files";
import { useGems } from "@/lib/gems";
import { optionsFor, PLACEHOLDERS, type MediaKind } from "@/lib/media";
import type { Modification } from "@/lib/modify";
import { isAvailable } from "@/lib/modelName";
import { useModels } from "@/lib/ModelsContext";
import { startGemChat } from "@/lib/newChat";
import { usePrefs } from "@/lib/prefs";
import { useServers } from "@/lib/ServersContext";
import { shareText } from "@/lib/shareText";
import { suggestTitle } from "@/lib/tasks/form";
import { getTasks } from "@/lib/tasks/store";
import { setTemporary } from "@/lib/temporaryChat";
import { font, radius, spacing, useTheme, useTextSizeKey } from "@/lib/theme";
import { useKeyboardShown } from "@/lib/useKeyboardShown";
import { useReadAloud } from "@/lib/voice/useReadAloud";

/** With a media generation model: prompts that show what it does. */
const MEDIA_SUGGESTIONS: Record<MediaKind, string[]> = {
  image: [
    "A lighthouse on a cliff at dusk, oil painting",
    "A red fox in fresh snow, soft morning light",
    "An isometric cozy reading nook, pastel colors",
  ],
  video: [
    "Waves rolling onto a sandy beach at sunset",
    "A paper boat drifting down a rainy street",
    "Time-lapse of clouds over a mountain lake",
  ],
  audio: [
    "Rain on a tin roof with distant thunder",
    "A crackling campfire at night",
    "Birdsong in a quiet forest",
  ],
};

const MEDIA_GREETING: Record<MediaKind, string> = {
  image: "What should I draw?",
  video: "What should the video show?",
  audio: "What should it sound like?",
};

export function ChatScreen({
  id,
  initialDraft,
  autoSend,
  onTaskMode,
}: {
  id: string;
  initialDraft?: string;
  autoSend?: boolean;
  /** Home uses this so "New chat" does not ignore a bar left in Task mode. */
  onTaskMode?: (task: boolean) => void;
}) {
  const c = useTheme();
  const sizeKey = useTextSizeKey();
  const insets = useSafeAreaInsets();
  const shell = useRef<ViewInstance>(null);
  const [top, setTop] = useState(0);
  const keyboardShown = useKeyboardShown();
  // Each part keeps to the safe area at the sides, with its own gap at least.
  const sides = usePageSides(spacing.md);
  const emptySides = usePageSides(spacing.sm);
  const listSides = usePageSides(spacing.lg);
  const { client: activeClient, active, servers, activate } = useServers();
  const server = active ? { name: active.name, url: active.url } : undefined;
  const models = useModels();
  const prefs = usePrefs();
  const { gems } = useGems();
  const { conv, phase, generation } = useConversation(id);
  const focused = useIsFocused();
  const readAloud = useReadAloud();
  // A chat goes only to the server it was had with. Opened from a link
  // while another server is active, it switches to its own (when it is the
  // screen in front: a chat left open behind must not undo a switch made
  // elsewhere); one whose server is not added here can be read, not continued.
  const elsewhere = !!conv && !!active && conv.server !== active.url;
  const known = elsewhere && servers.some((s) => s.url === conv.server);
  const client = elsewhere ? null : activeClient;
  useEffect(() => {
    if (known && focused && conv) void activate(conv.server);
  }, [known, focused, conv, activate]);
  const [draft, setDraft] = useState(initialDraft ?? "");
  const [images, setImages] = useState<string[]>([]);
  const [files, setFiles] = useState<AttachedFile[]>([]);
  const [attaching, setAttaching] = useState(false);
  const [sheet, setSheet] = useState(false);
  const [missing, setMissing] = useState(false);
  // Not kept: a new chat starts in Chat (the home screen remounts this per chat).
  const [picked, setPicked] = useState<PromptMode>("chat");
  const composer = useRef<TextInputInstance>(null);
  const wide = useWide();

  useEffect(() => {
    let cancelled = false;
    openConversation(id).then((found) => {
      if (!cancelled && !found) setMissing(true);
    });
    return () => {
      cancelled = true;
    };
  }, [id]);

  const busy = phase !== "idle";
  const model = conv?.model || "";
  // A media generation model turns the composer into a prompt for it.
  const mediaKinds = models.mediaKinds(model);
  const generating = mediaKinds.length > 0;
  const media = optionsFor(conv?.media, mediaKinds);
  const canAttach = !generating && models.acceptsImages(model);
  const hasMessage = !!draft.trim() || images.length > 0 || files.length > 0;

  // Tasks use the chat's model on the active server; media generation and other-server chats have none.
  const taskable = !!active && !!model && !generating && !elsewhere;
  const mode: PromptMode = taskable ? picked : "chat";
  const task = mode === "task";
  const canSend = task
    ? !!draft.trim()
    : !!client &&
      !!model &&
      hasMessage &&
      !busy &&
      (canAttach || !images.length) &&
      (!generating || !files.length);
  useEffect(() => {
    onTaskMode?.(task);
  }, [task, onTaskMode]);

  // Back from the form with a task saved: the text is a task now, not a draft.
  const tasksBefore = useRef<number | null>(null);
  useEffect(() => {
    if (!focused || tasksBefore.current === null) return;
    if (getTasks().length > tasksBefore.current) setDraft("");
    tasksBefore.current = null;
  }, [focused]);

  // Task mode: the text goes to the New task form; nothing is sent until it is saved there.
  const startTask = () => {
    const prompt = draft.trim();
    if (!taskable || !prompt) return;
    tasksBefore.current = getTasks().length;
    router.push({
      pathname: "/tasks/[id]",
      params: { id: "new", prompt, title: suggestTitle(prompt), model },
    });
  };

  const turn = () => ({ loaded: models.isLoaded(model), server, mediaKinds });

  const submit = (text = draft, withImages = images, withFiles = files) => {
    if (task) return startTask();
    if (!client || !model || (!text.trim() && !withImages.length && !withFiles.length) || busy || !conv)
      return;
    if (withImages.length && !canAttach) return;
    setDraft("");
    setImages([]);
    setFiles([]);
    if (Platform.OS === "ios") void Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
    void send(client, conv.id, text, turn(), withImages, { files: withFiles }).then(() =>
      models.markLoaded(model),
    );
  };

  // A link's prompt (llmman://new?prompt=…&send=1) is sent once the chat can take it.
  const autoSent = useRef(false);
  useEffect(() => {
    if (!autoSend || autoSent.current || !initialDraft || !client || !model || !conv) return;
    autoSent.current = true;
    submit(initialDraft, [], []);
    // Once.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoSend, client, model, conv]);

  const edit = async (index: number) => {
    if (!conv) return;
    const back = await editFrom(conv.id, index);
    if (!back) return;
    setDraft(back.text);
    setImages(back.images);
    setFiles(back.files ?? []);
    composer.current?.focus();
  };

  // A chat whose model the server no longer offers says so, as the web UI does.
  const gone =
    !elsewhere &&
    !!model &&
    !!conv?.messages.length &&
    models.loadedAt > 0 &&
    !models.error &&
    !models.loading &&
    !isAvailable(model, models.local, models.providers);

  const attach = async (what: string, run: () => Promise<void>) => {
    setAttaching(true);
    try {
      await run();
    } catch (e) {
      alert(`Could not attach the ${what}`, errorText(e));
    } finally {
      setAttaching(false);
    }
  };

  const addImages = (load: () => Promise<string[]>) =>
    attach("image", async () => {
      const added = await load();
      setImages((list) => [...list, ...added].slice(0, MAX_IMAGES));
    });

  const addFiles = (load: (have: AttachedFile[]) => Promise<{ files: AttachedFile[]; problems: string[] }>) =>
    attach("file", async () => {
      const { files: added, problems } = await load(files);
      if (added.length) setFiles((list) => [...list, ...added].slice(0, MAX_FILES));
      if (problems.length) alert("Some files were not attached", problems.join("\n"));
    });

  // The web also takes a pasted or dropped image or text file, as long as this chat is on screen.
  useEffect(() => {
    if (Platform.OS !== "web" || !focused || generating) return;
    const take = (list: FileList | null | undefined) => {
      const all = [...(list ?? [])];
      const pictures = canAttach ? all.filter((f) => f.type.startsWith("image/")) : [];
      const others = all.filter((f) => !f.type.startsWith("image/"));
      if (!pictures.length && !others.length) return false;
      if (pictures.length)
        void addImages(() =>
          Promise.all(
            pictures.slice(0, MAX_IMAGES).map(async (f) => {
              const url = URL.createObjectURL(f);
              try {
                return await prepareImage(url, f.type);
              } finally {
                URL.revokeObjectURL(url);
              }
            }),
          ),
        );
      if (others.length)
        void addFiles((have) =>
          readTextFiles(
            others.map((f) => ({ name: f.name, size: f.size, mimeType: f.type, text: () => f.text() })),
            have,
          ),
        );
      return true;
    };
    const onPaste = (e: ClipboardEvent) => {
      // Pasted text stays text; only files are taken.
      if (e.clipboardData?.files.length && take(e.clipboardData.files)) e.preventDefault();
    };
    const onDragOver = (e: DragEvent) => e.preventDefault();
    const onDrop = (e: DragEvent) => {
      e.preventDefault();
      take(e.dataTransfer?.files);
    };
    document.addEventListener("paste", onPaste);
    window.addEventListener("dragover", onDragOver);
    window.addEventListener("drop", onDrop);
    return () => {
      document.removeEventListener("paste", onPaste);
      window.removeEventListener("dragover", onDragOver);
      window.removeEventListener("drop", onDrop);
    };
    // The handlers read the lists as they are when a file arrives.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focused, canAttach, generating, files]);

  // On the web, Enter sends (Shift+Enter is a newline), or Cmd/Ctrl+Enter
  // does when Settings says so, as in the web UI.
  const onKeyPress = (
    e: NativeSyntheticEvent<
      TextInputKeyPressEvent["nativeEvent"] & { shiftKey?: boolean; metaKey?: boolean; ctrlKey?: boolean }
    >,
  ) => {
    const k = e.nativeEvent;
    if (Platform.OS !== "web" || k.key !== "Enter") return;
    const mod = !!(k.metaKey || k.ctrlKey);
    if (prefs.sendWith === "mod-enter" ? !mod : k.shiftKey) return;
    e.preventDefault();
    submit();
  };

  const header = <Stack.Screen options={{ headerTitle: () => <ModelTitle conversation={id} /> }} />;

  if (missing) {
    return (
      <View style={[styles.center, { backgroundColor: c.background }]}>
        {header}
        <Text style={{ color: c.textMuted }}>This conversation no longer exists.</Text>
      </View>
    );
  }

  const messages = conv?.messages ?? [];
  const lastIndex = messages.length - 1;
  // Newest first: the list is inverted so it stays pinned to the bottom.
  const reversed = [...messages].reverse();
  const createModel = models.local.find((m) => m.kinds.includes("image") || m.kinds.includes("video"));
  const live = !!client && !!model && !generating && !elsewhere;

  return (
    <View
      key={sizeKey}
      ref={shell}
      style={{ flex: 1, backgroundColor: c.background }}
      onLayout={() => shell.current?.measureInWindow((_x, y) => setTop(y))}
    >
      {header}
      {/* The keyboard offset is where this screen starts on screen, measured:
        the header height is short of the drawn header in Android landscape. */}
      <KeyboardAvoidingView style={{ flex: 1 }} behavior="padding" keyboardVerticalOffset={top}>
        {conv?.temporary ? (
          <View
            style={[styles.temporary, sides, { backgroundColor: c.surface }]}
            accessibilityLiveRegion="polite"
            accessibilityRole="alert"
          >
            <Icon name={{ ios: "bubble.left.fill", android: "chat_bubble" }} color={c.accent} size={16} />
            <Text style={{ color: c.text, fontSize: font.small + 1, flexShrink: 1 }}>
              Temporary chat: not saved, gone when you leave.
            </Text>
            <Pressable
              onPress={() => setTemporary(false)}
              accessibilityRole="button"
              accessibilityLabel="Turn off temporary chat"
              hitSlop={8}
              style={[styles.goneButton, { borderColor: c.border }]}
            >
              <Text style={{ color: c.text, fontSize: font.small, fontWeight: "600" }}>Turn off</Text>
            </Pressable>
          </View>
        ) : null}
        {messages.length === 0 ? (
          // Not the inverted list's empty view: Android inverts that on both axes.
          <View style={[styles.empty, emptySides]}>
            <HomeEmpty
              title={
                !model
                  ? "Choose a model to start"
                  : generating
                    ? MEDIA_GREETING[media.kind]
                    : hello(prefs.name)
              }
              subtitle={!model ? "" : generating ? "" : conv?.gem ? conv.gem.name : "Where should we start?"}
              cards={
                !model
                  ? []
                  : generating
                    ? MEDIA_SUGGESTIONS[media.kind].map((label) => ({ label, prompt: label }))
                    : SUGGESTIONS
              }
              onCard={(prompt) => {
                setDraft(prompt);
                composer.current?.focus();
              }}
              gems={model && !generating && !conv?.gem ? gems : undefined}
              onGem={(gem) => startGemChat(gem.id)}
              onAddProvider={!model ? () => router.push("/setup") : undefined}
            />
          </View>
        ) : (
          <FlatList
            inverted
            data={reversed}
            keyExtractor={(_, i) => String(messages.length - 1 - i)}
            contentContainerStyle={[
              styles.list,
              listSides,
              { maxWidth: 720, width: "100%", alignSelf: "center" },
            ]}
            keyboardDismissMode="interactive"
            keyboardShouldPersistTaps="handled"
            renderItem={({ item, index }) => {
              const k = messages.length - 1 - index;
              const isLast = k === lastIndex;
              const key = `${id}:${k}`;
              const reply = item.role === "assistant" && !!item.content;
              return (
                <MessageView
                  message={item}
                  live={busy && isLast && item.role === "assistant"}
                  last={isLast}
                  phase={phase}
                  generation={isLast ? generation : undefined}
                  modelName={item.model ? models.displayName(item.model) : undefined}
                  onRetry={
                    !busy && item.role === "assistant" && client
                      ? () => void retry(client, conv!.id, turn(), k)
                      : undefined
                  }
                  onEdit={!busy && item.role === "user" ? () => void edit(k) : undefined}
                  onFixKey={
                    active
                      ? () => router.push({ pathname: "/server/[id]", params: { id: active.id } })
                      : undefined
                  }
                  reading={readAloud.reading === key}
                  onRead={reply ? () => readAloud.toggle(key, item.content) : undefined}
                  onShare={
                    reply
                      ? () =>
                          void shareText(item.content, exportName(conv?.title || "reply")).catch((e) =>
                            alert("Could not share", errorText(e)),
                          )
                      : undefined
                  }
                  onModify={
                    reply && isLast && !busy && client && !generating
                      ? (m: Modification) =>
                          void send(client, conv!.id, m.instruction, turn()).then(() =>
                            models.markLoaded(model),
                          )
                      : undefined
                  }
                />
              );
            }}
          />
        )}

        {elsewhere && !known ? (
          <View style={[styles.gone, sides]} accessibilityLiveRegion="polite">
            <Text style={{ color: c.textMuted, fontSize: font.small + 1, flexShrink: 1 }}>
              This chat was with {hostLabel(conv!.server)}, which is not one of your servers here
            </Text>
          </View>
        ) : gone ? (
          <View style={[styles.gone, sides]} accessibilityLiveRegion="polite">
            <Text style={{ color: c.textMuted, fontSize: font.small + 1, flexShrink: 1 }}>
              {models.displayName(model)} is no longer available; pick a model
            </Text>
            <Pressable
              onPress={() => router.push({ pathname: "/model-picker", params: { conversation: id } })}
              accessibilityRole="button"
              hitSlop={8}
              style={[styles.goneButton, { borderColor: c.border }]}
            >
              <Text style={{ color: c.text, fontSize: font.small, fontWeight: "600" }}>Pick a model</Text>
            </Pressable>
          </View>
        ) : null}
        <View
          style={{
            ...sides,
            paddingTop: spacing.xs,
            // The keyboard covers the home indicator area while it is up.
            paddingBottom: keyboardShown ? spacing.sm : Math.max(insets.bottom, spacing.md),
          }}
        >
          <Composer
            draft={draft}
            setDraft={setDraft}
            ref={composer}
            inputLabel={task ? "Task" : generating ? "Prompt" : "Message"}
            inputProps={{
              // A desktop page is for typing: the composer has the focus from the start.
              autoFocus: Platform.OS === "web" && wide,
              onKeyPress,
            }}
            placeholder={
              !model
                ? "Choose a model first"
                : generating
                  ? PLACEHOLDERS[media.kind]
                  : task
                    ? "Describe a task"
                    : "Ask llmman"
            }
            images={images}
            onRemoveImage={(i) => setImages((list) => list.filter((_, k) => k !== i))}
            files={files}
            onRemoveFile={(i) => setFiles((list) => list.filter((_, k) => k !== i))}
            onPlus={() => setSheet(true)}
            plusDisabled={!model || task}
            attaching={attaching}
            busy={busy}
            onStop={() => conv && stop(conv.id)}
            canSend={canSend}
            onSend={() => submit()}
            sendLabel={task ? "Create task" : generating ? "Generate" : "Send"}
            onLive={live ? () => router.push({ pathname: "/live", params: { conversation: id } }) : undefined}
            mode={taskable ? mode : undefined}
            onMode={taskable ? setPicked : undefined}
            note={
              task && (images.length || files.length)
                ? "Attached files and images are not part of a task."
                : undefined
            }
            mediaTools={
              generating ? (
                <>
                  <Pressable
                    onPress={() =>
                      conv &&
                      router.push({ pathname: "/generate-settings", params: { conversation: conv.id } })
                    }
                    accessibilityRole="button"
                    accessibilityLabel="Generation settings"
                    hitSlop={6}
                    style={styles.plus}
                  >
                    <Icon name={{ ios: "slider.horizontal.3", android: "tune" }} color={c.text} size={19} />
                  </Pressable>
                  <KindToggle
                    kinds={mediaKinds}
                    value={media.kind}
                    onChange={(kind) => conv && setMediaOptions(conv.id, { ...media, kind })}
                  />
                </>
              ) : undefined
            }
          />
        </View>
      </KeyboardAvoidingView>
      <AttachSheet
        visible={sheet}
        onClose={() => setSheet(false)}
        canAttachImages={canAttach && images.length < MAX_IMAGES}
        canCreate={!!createModel}
        createLabel={createModel ? models.displayName(createModel.id) : undefined}
        onCamera={() => void addImages(() => pickImages("camera", 1))}
        onPhotos={() => void addImages(() => pickImages("library", MAX_IMAGES - images.length))}
        onFiles={() => void addFiles((have) => pickTextFiles(have))}
        onCreate={() => conv && createModel && setModel(conv.id, createModel.id)}
      />
    </View>
  );
}

const styles = StyleSheet.create({
  center: { flex: 1, alignItems: "center", justifyContent: "center" },
  temporary: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: spacing.sm,
    paddingVertical: spacing.xs + 2,
  },
  gone: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    flexWrap: "wrap",
    gap: spacing.sm,
    paddingVertical: spacing.xs,
  },
  goneButton: {
    borderWidth: StyleSheet.hairlineWidth,
    borderRadius: radius.pill,
    paddingHorizontal: spacing.md,
    paddingVertical: 4,
  },
  list: { paddingHorizontal: spacing.lg, paddingVertical: spacing.lg, gap: spacing.xl, flexGrow: 1 },
  // No vertical padding (emptySides at the sides): in landscape with the keyboard up it must shrink to nothing.
  empty: { flex: 1, overflow: "hidden" },
  plus: { width: 36, height: 36, borderRadius: 18, alignItems: "center", justifyContent: "center" },
});
