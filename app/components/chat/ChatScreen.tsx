// A conversation; the home screen shows a fresh one, and Task mode turns the text into a new task.

import * as Haptics from "expo-haptics";
import { activateKeepAwakeAsync, deactivateKeepAwake } from "expo-keep-awake";
import { router, Stack } from "expo-router";
import { useIsFocused } from "expo-router/react-navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  FlatList,
  Platform,
  Pressable,
  StyleSheet,
  Text,
  View,
  type NativeScrollEvent,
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
import { HomeEmpty } from "@/components/chat/HomeEmpty";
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
  retrySave,
  send,
  setMediaOptions,
  setModel,
  stop,
  useConversation,
} from "@/lib/chatStore";
import { onConversationsChanged } from "@/lib/conversations";
import { attachToDraft, clearDraft, getDraft, setDraft, useDraft } from "@/lib/drafts";
import { errorText } from "@/lib/errorText";
import { fitTextFiles, pickTextFiles, readTextFiles, type PickedFiles } from "@/lib/fileAttach";
import { SMALL_MODEL } from "@/lib/firstRun";
import { optionsFor, PLACEHOLDERS, type MediaKind } from "@/lib/media";
import { CONTINUE_INSTRUCTION, type Modification } from "@/lib/modify";
import { isAvailable } from "@/lib/modelName";
import { useModels } from "@/lib/ModelsContext";
import { greeting, usePrefs } from "@/lib/prefs";
import { useServers } from "@/lib/ServersContext";
import { shareText } from "@/lib/shareText";
import { suggestTitle } from "@/lib/tasks/form";
import { getTasks } from "@/lib/tasks/store";
import { setTemporary } from "@/lib/temporaryChat";
import { font, radius, spacing, useTheme, useTextSizeKey } from "@/lib/theme";
import { useKeyboardShown } from "@/lib/useKeyboardShown";
import { useReadAloud } from "@/lib/voice/useReadAloud";

const MEDIA_GREETING: Record<MediaKind, string> = {
  image: "What should I draw?",
  video: "What should the video show?",
  audio: "What should it sound like?",
};

// The box an edit's text is typed in, apart from the chat's own draft.
const editBoxOf = (chat: string) => `${chat}:edit`;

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
  const { conv, phase, generation, saveError, indexError, saving } = useConversation(id);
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
  const autoSent = useRef(false);
  // The message being edited. Its text is in a box of its own, so the chat's draft is left as it was.
  const [editing, setEditing] = useState<{ index: number } | null>(null);
  const draftId = editing ? editBoxOf(id) : id;
  const { text: draft, images, files, attaching } = useDraft(draftId);
  const setText = (text: string | ((previous: string) => string)) =>
    setDraft(draftId, { text: typeof text === "function" ? text(getDraft(draftId)?.text ?? "") : text });
  useEffect(() => {
    if (initialDraft !== undefined && !autoSent.current) setDraft(id, { text: initialDraft });
  }, [id, initialDraft]);
  const [sheet, setSheet] = useState(false);
  const [missing, setMissing] = useState(false);
  // Not kept: a new chat starts in Chat (the home screen remounts this per chat).
  const [picked, setPicked] = useState<PromptMode>("chat");
  const composer = useRef<TextInputInstance>(null);
  const list = useRef<FlatList<NonNullable<typeof conv>["messages"][number]>>(null);
  const [showJump, setShowJump] = useState(false);
  const wasAway = useRef(false);

  const attachList = useCallback((instance: typeof list.current) => {
    list.current = instance;
    if (instance && wasAway.current) {
      wasAway.current = false;
      setShowJump(false);
    }
  }, []);

  function onScroll(e: NativeSyntheticEvent<NativeScrollEvent>) {
    const away = e.nativeEvent.contentOffset.y > JUMP_THRESHOLD;
    if (away === wasAway.current) return;
    wasAway.current = away;
    setShowJump(away);
  }
  const wide = useWide();

  useEffect(() => {
    let cancelled = false;
    openConversation(id).then((found) => {
      if (!cancelled && !found) setMissing(true);
    });
    // A deleted chat may come back from an import.
    const stopWatching = onConversationsChanged(() => {
      void openConversation(id).then((found) => {
        if (!cancelled && found) setMissing(false);
      });
    });
    return () => {
      cancelled = true;
      stopWatching();
    };
  }, [id]);

  const busy = phase !== "idle";
  // The phone stays awake while a reply is on its way and this chat is in front. The tag is
  // this chat's own, so releasing it does not switch off the Live screen's.
  const awake = Platform.OS !== "web" && busy && focused;
  useEffect(() => {
    if (!awake) return;
    const tag = `chat-${id}`;
    activateKeepAwakeAsync(tag).catch(() => {});
    return () => {
      deactivateKeepAwake(tag).catch(() => {});
    };
  }, [awake, id]);
  // Keeps the greeting current; paused while the chat is hidden.
  const [hour, setHour] = useState(() => new Date().getHours());
  useEffect(() => {
    if (!focused) return;
    const tick = () => setHour(new Date().getHours());
    tick();
    const timer = setInterval(tick, 60_000);
    return () => clearInterval(timer);
  }, [focused]);
  const model = conv?.model || "";
  // A media generation model turns the composer into a prompt for it.
  const mediaKinds = models.mediaKinds(model);
  const generating = mediaKinds.length > 0;
  const media = optionsFor(conv?.media, mediaKinds);
  const canAttach = !generating && models.acceptsImages(model);
  const hasMessage = !!draft.trim() || images.length > 0 || files.length > 0;

  // Tasks use the chat's model on the active server; media generation, other-server chats and an edit have none.
  const taskable = !!active && !!model && !generating && !elsewhere && !editing;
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
    if (getTasks().length > tasksBefore.current) setDraft(id, { text: "" });
    tasksBefore.current = null;
  }, [focused, id]);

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
    if (Platform.OS === "ios") void Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
    list.current?.scrollToOffset({ offset: 0, animated: true });
    const sendNow = () =>
      send(client, conv.id, text, turn(), withImages, { files: withFiles }).then(() =>
        models.markLoaded(model),
      );
    if (!editing) {
      clearDraft(id);
      void sendNow();
      return;
    }
    // An edit cuts the chat at its message, then sends the new text in its place. If the chat
    // cannot be cut (a reply is running), nothing changes: the text and the edit stay in the box.
    void editFrom(conv.id, editing.index).then((cut) => {
      if (!cut) return;
      clearDraft(draftId);
      setEditing(null);
      return sendNow();
    });
  };

  // A link's prompt (llmman://new?prompt=…&send=1) is sent once the chat can take it.
  useEffect(() => {
    if (!autoSend || autoSent.current || !initialDraft || !client || !model || !conv) return;
    autoSent.current = true;
    submit(initialDraft, [], []);
    // Once.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoSend, client, model, conv]);

  // Editing copies a message into its own box; the chat is cut only when the edit is sent.
  const edit = (index: number) => {
    const msg = conv?.messages[index];
    if (!msg || msg.role !== "user") return;
    clearDraft(editBoxOf(id));
    setDraft(editBoxOf(id), { text: msg.content, images: msg.images ?? [], files: msg.files ?? [] });
    setEditing({ index });
    composer.current?.focus();
  };
  const cancelEdit = () => {
    clearDraft(editBoxOf(id));
    setEditing(null);
  };
  // Leaving the chat, or switching it, ends an edit: its box goes, and the chat's draft is as it was.
  useEffect(
    () => () => {
      clearDraft(editBoxOf(id));
      setEditing(null);
    },
    [id],
  );

  // A chat whose model the server no longer offers says so, as the web UI does.
  const gone =
    !elsewhere &&
    !!model &&
    !!conv?.messages.length &&
    models.loadedAt > 0 &&
    !models.error &&
    !models.loading &&
    !isAvailable(model, models.local, models.providers);

  const addImages = (load: () => Promise<string[]>) =>
    attachToDraft(draftId, load, (current, added) => {
      if (added.length) setDraft(draftId, { images: [...current.images, ...added].slice(0, MAX_IMAGES) });
    }).catch((e) => alert("Could not attach the image", errorText(e)));

  const addFiles = (load: () => Promise<PickedFiles>) =>
    attachToDraft(draftId, load, (current, picked) => {
      const { files: added, problems } = fitTextFiles(picked, current.files);
      if (added.length) setDraft(draftId, { files: [...current.files, ...added] });
      if (problems.length) alert("Some files were not attached", problems.join("\n"));
    }).catch((e) => alert("Could not attach the file", errorText(e)));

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
        void addFiles(() =>
          readTextFiles(
            others.map((f) => ({ name: f.name, size: f.size, mimeType: f.type, text: () => f.text() })),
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
    // The handlers only need to change with the chat, its box or its attachment capabilities.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id, draftId, focused, canAttach, generating]);

  // On the web, Enter sends (Shift+Enter is a newline), or Cmd/Ctrl+Enter
  // does when Settings says so, as in the web UI.
  const onKeyPress = (
    e: NativeSyntheticEvent<
      TextInputKeyPressEvent["nativeEvent"] & {
        shiftKey?: boolean;
        metaKey?: boolean;
        ctrlKey?: boolean;
        isComposing?: boolean;
        keyCode?: number;
      }
    >,
  ) => {
    const k = e.nativeEvent;
    if (Platform.OS !== "web" || k.key !== "Enter") return;
    // This Enter accepts an input method's word. Safari reports it after the
    // composition has ended, with keyCode 229.
    if (k.isComposing || k.keyCode === 229) return;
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
  const removalFailed = !!saveError && messages.length === 0;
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
                    : greeting(prefs.name, hour)
              }
              onAddProvider={!model ? () => router.push("/setup") : undefined}
              onDownloadModel={
                !model
                  ? () => router.navigate({ pathname: "/models", params: { q: SMALL_MODEL } })
                  : undefined
              }
            />
          </View>
        ) : (
          <View style={styles.messages}>
            <FlatList
              ref={attachList}
              testID="message-list"
              inverted
              data={reversed}
              onScroll={onScroll}
              scrollEventThrottle={100}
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
                const followUp =
                  reply && isLast && !busy && client && !generating
                    ? (instruction: string) =>
                        void send(client, conv!.id, instruction, turn()).then(() => models.markLoaded(model))
                    : undefined;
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
                    onEdit={!busy && item.role === "user" ? () => edit(k) : undefined}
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
                    onModify={followUp && ((m: Modification) => followUp(m.instruction))}
                    onContinue={followUp && (() => followUp(CONTINUE_INSTRUCTION))}
                  />
                );
              }}
            />
            {showJump ? (
              <View pointerEvents="box-none" style={styles.jumpWrap}>
                <Pressable
                  onPress={() => list.current?.scrollToOffset({ offset: 0, animated: true })}
                  accessibilityRole="button"
                  accessibilityLabel="Jump to the latest message"
                  hitSlop={6}
                  style={({ pressed }) => [
                    styles.jump,
                    {
                      backgroundColor: c.surface,
                      borderColor: c.border,
                      shadowColor: "#000",
                      opacity: pressed ? 0.7 : 1,
                    },
                  ]}
                >
                  <Icon name={{ ios: "arrow.down", android: "arrow_downward" }} color={c.text} size={18} />
                </Pressable>
              </View>
            ) : null}
          </View>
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
          {editing ? (
            <View style={styles.gone} accessibilityLiveRegion="polite">
              <Text style={{ color: c.textMuted, fontSize: font.small + 1 }}>Editing your message</Text>
              <Pressable
                onPress={cancelEdit}
                accessibilityRole="button"
                hitSlop={8}
                style={[styles.goneButton, { borderColor: c.border }]}
              >
                <Text style={{ color: c.text, fontSize: font.small, fontWeight: "600" }}>Cancel</Text>
              </Pressable>
            </View>
          ) : null}
          {(saveError || indexError) && !conv?.temporary ? (
            <View style={styles.gone}>
              <Text
                accessibilityLiveRegion="polite"
                accessibilityRole="alert"
                style={{ color: c.danger, fontSize: font.small + 1, flexShrink: 1 }}
              >
                {removalFailed
                  ? "This empty chat could not be removed from storage."
                  : indexError
                    ? "This chat was saved, but the chat list could not be updated."
                    : "This chat could not be saved and will be lost when you close llmman."}{" "}
                {indexError ?? saveError}
              </Text>
              <Pressable
                onPress={() => void retrySave(id)}
                accessibilityRole="button"
                accessibilityLabel={
                  removalFailed
                    ? "Retry removing empty chat"
                    : indexError
                      ? "Retry updating chat list"
                      : "Retry saving chat"
                }
                disabled={busy || saving}
                accessibilityState={{ disabled: busy || saving, busy: saving }}
                hitSlop={8}
                style={[styles.goneButton, { borderColor: c.border }]}
              >
                <Text
                  style={{
                    color: busy || saving ? c.textMuted : c.text,
                    fontSize: font.small,
                    fontWeight: "600",
                  }}
                >
                  {removalFailed ? (saving ? "Removing…" : "Retry removal") : saving ? "Saving…" : "Retry"}
                </Text>
              </Pressable>
            </View>
          ) : null}
          <Composer
            draft={draft}
            setDraft={setText}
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
            onRemoveImage={(i) => setDraft(draftId, { images: images.filter((_, k) => k !== i) })}
            files={files}
            onRemoveFile={(i) => setDraft(draftId, { files: files.filter((_, k) => k !== i) })}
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
        onFiles={() => void addFiles(pickTextFiles)}
        onCreate={() => conv && createModel && setModel(conv.id, createModel.id)}
      />
    </View>
  );
}

const JUMP_THRESHOLD = 300;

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
  messages: { flex: 1 },
  jumpWrap: {
    position: "absolute",
    left: 0,
    right: 0,
    bottom: spacing.md,
    alignItems: "center",
  },
  jump: {
    width: 36,
    height: 36,
    borderRadius: 18,
    borderWidth: StyleSheet.hairlineWidth,
    alignItems: "center",
    justifyContent: "center",
    shadowOpacity: 0.08,
    shadowRadius: 3,
    shadowOffset: { width: 0, height: 1 },
    elevation: 1,
  },
});
