// The drawer (phones) and sidebar (wide screens): New chat, the
// conversations by date, then Models and Servers, and the server in use.

import type { DrawerContentComponentProps } from "expo-router/drawer";
import { router, usePathname } from "expo-router";
import { useCallback, useEffect, useMemo, useState } from "react";
import { Image, Platform, Pressable, SectionList, StyleSheet, Text, TextInput, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { Icon, type IconName } from "@/components/Icon";
import { onDrawerToggleRequest, useSidebar } from "@/components/shell/Header";
import { searchConversations, type ChatHit } from "@/lib/chatSearch";
import { groupChats } from "@/lib/chatGroups";
import { useDaemon } from "@/lib/DaemonContext";
import { listConversations, onConversationsChanged, type ConversationSummary } from "@/lib/conversations";
import { useModels } from "@/lib/ModelsContext";
import { serverName, shortVersion } from "@/lib/serverName";
import { useServers } from "@/lib/ServersContext";
import { endTemporary } from "@/lib/temporaryChat";
import { font, radius, spacing, useTheme } from "@/lib/theme";
import { useOpenChat } from "@/lib/useOpenChat";

export function DrawerContent({ state, navigation }: DrawerContentComponentProps) {
  const c = useTheme();
  const insets = useSafeAreaInsets();
  // With no safe area above or beside it (iPhone Duo, whose status bar is in
  // the vertical bar at its side), the logo keeps off the rounded corner.
  const corner = Platform.OS === "ios" && insets.top === 0 && insets.left === 0;
  const { docked, setCollapsed } = useSidebar();
  const { active } = useServers();
  const models = useModels();
  const openChat = useOpenChat();
  const [chats, setChats] = useState<ConversationSummary[]>([]);
  const [hovered, setHovered] = useState<string | null>(null);
  const [focused, setFocused] = useState<string | null>(null);
  const daemon = useDaemon();
  const shell = daemon.features?.shell ?? null;

  const reload = useCallback(() => {
    if (active) void listConversations(active.url).then(setChats);
  }, [active]);
  useEffect(() => {
    reload();
    return onConversationsChanged(reload);
  }, [reload]);
  const sections = useMemo(() => groupChats(chats), [chats]);

  // Search: the title and every message's text, on this server's chats.
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<ChatHit[] | null>(null);
  useEffect(() => {
    const q = query.trim();
    if (!q || !active) return;
    const token = { cancelled: false };
    const timer = setTimeout(() => {
      void searchConversations(active.url, q, token).then((found) => !token.cancelled && setHits(found));
    }, 200);
    return () => {
      token.cancelled = true;
      clearTimeout(timer);
    };
    // A change to the chats (a new message) is searched again too.
  }, [query, active, chats]);
  // Results of an earlier query are not shown once it is cleared.
  const results = query.trim() ? hits : null;
  const searchSections = useMemo(
    () => (results?.length ? [{ title: "Results", data: results.map((h) => h.chat) }] : null),
    [results],
  );
  const snippetOf = (id: string) => results?.find((h) => h.chat.id === id)?.snippet;

  const route = state.routes[state.index];
  // The chat shown, from its path: the route's own params are its stack's.
  const pathname = usePathname();
  const current = route?.name === "c" ? /^\/c\/([^/]+)$/.exec(pathname)?.[1] : undefined;
  const section = route?.name;

  const close = () => {
    if (!docked) navigation.closeDrawer();
  };

  // The web's keys: Cmd/Ctrl+\ on a narrow page, and Escape, for the drawer over the page.
  useEffect(() => {
    if (docked) return;
    const offToggle = onDrawerToggleRequest(() => navigation.toggleDrawer());
    if (Platform.OS !== "web" || typeof document === "undefined") return offToggle;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") navigation.closeDrawer();
    };
    document.addEventListener("keydown", onKey);
    return () => {
      offToggle();
      document.removeEventListener("keydown", onKey);
    };
  }, [docked, navigation]);
  const go = (fn: () => void) => {
    // Leaving a temporary chat for anywhere else ends it.
    endTemporary();
    fn();
    close();
  };

  // Rename, pin, share or delete: a small sheet, the same on every platform. It is told
  // whether the chat is the one on screen, which a delete then leaves.
  const openActions = (chat: ConversationSummary) =>
    router.push({
      pathname: "/chat-actions",
      params: {
        id: chat.id,
        title: chat.title || "New chat",
        ...(chat.id === current ? { open: "1" } : {}),
        ...(chat.pinned ? { pinned: "1" } : {}),
      },
    });

  // The 15 s /api/version poll, as llmman's web UI drives its dot; the
  // model list's answer until the first poll is in.
  const reachable = daemon.reachable ?? (models.error ? false : models.loading ? null : true);
  const status =
    reachable === false
      ? "Not reachable"
      : reachable === null
        ? "Connecting…"
        : `Connected${daemon.version?.version ? ` · ${shortVersion(daemon.version.version)}` : ""}`;
  const dot = reachable === false ? c.danger : reachable === null ? c.textMuted : c.success;

  return (
    <View style={[styles.root, { paddingTop: insets.top + spacing.sm, paddingBottom: insets.bottom }]}>
      <View style={[styles.brand, corner && styles.corner]}>
        <Image
          source={require("@/assets/llmman-mark.png")}
          style={styles.mark}
          resizeMode="contain"
          accessible={false}
        />
        <Text style={[styles.brandText, { color: c.text, flex: 1 }]}>llmman</Text>
        {docked ? (
          <Pressable
            onPress={() => setCollapsed(true)}
            accessibilityRole="button"
            accessibilityLabel="Hide the sidebar"
            hitSlop={8}
            style={({ pressed, hovered }: { pressed: boolean; hovered?: boolean }) => [
              styles.collapse,
              { backgroundColor: pressed || hovered ? c.surfaceAlt : "transparent" },
            ]}
          >
            <Icon name={{ ios: "sidebar.left", android: "left_panel_close" }} color={c.textMuted} size={20} />
          </Pressable>
        ) : null}
      </View>
      <Row
        icon={{ ios: "square.and.pencil", android: "edit_square" }}
        label="New chat"
        selected={section === "(home)"}
        onPress={() => go(() => openChat())}
      />
      <Row
        icon={{ ios: "clock", android: "schedule" }}
        label="Tasks"
        selected={section === "tasks"}
        onPress={() => go(() => router.navigate("/tasks"))}
      />
      <Row
        icon={{ ios: "sparkles", android: "auto_awesome" }}
        label="Assistants"
        selected={section === "assistants"}
        onPress={() => go(() => router.navigate("/assistants"))}
      />
      <View style={[styles.search, { backgroundColor: c.surface }]}>
        <Icon name={{ ios: "magnifyingglass", android: "search" }} color={c.textMuted} size={18} />
        <TextInput
          value={query}
          onChangeText={setQuery}
          placeholder="Search chats"
          placeholderTextColor={c.textMuted}
          accessibilityLabel="Search chats"
          returnKeyType="search"
          autoCapitalize="none"
          autoCorrect={false}
          style={[styles.searchInput, { color: c.text }]}
        />
        {query ? (
          <Pressable
            onPress={() => setQuery("")}
            accessibilityRole="button"
            accessibilityLabel="Clear search"
            hitSlop={8}
          >
            <Icon name={{ ios: "xmark.circle.fill", android: "cancel" }} color={c.textMuted} size={18} />
          </Pressable>
        ) : null}
      </View>
      <SectionList
        style={styles.list}
        keyboardShouldPersistTaps="handled"
        sections={query.trim() ? (searchSections ?? []) : sections}
        keyExtractor={(s) => s.id}
        stickySectionHeadersEnabled={false}
        renderSectionHeader={({ section: s }) => (
          <Text style={[styles.group, { color: c.textMuted }]} accessibilityRole="header">
            {s.title}
          </Text>
        )}
        renderItem={({ item }) => (
          <Pressable
            onPress={() => go(() => router.navigate({ pathname: "/c/[id]", params: { id: item.id } }))}
            onLongPress={() => openActions(item)}
            onHoverIn={() => setHovered(item.id)}
            onHoverOut={() => setHovered((h) => (h === item.id ? null : h))}
            accessibilityRole="button"
            accessibilityLabel={item.title || "New chat"}
            accessibilityState={{ selected: current === item.id }}
            accessibilityHint="Long press to rename, pin or delete"
            accessibilityActions={[{ name: "actions", label: "Rename, pin or delete" }]}
            onAccessibilityAction={(e) => e.nativeEvent.actionName === "actions" && openActions(item)}
            style={({ pressed }) => [
              styles.chat,
              { backgroundColor: current === item.id ? c.surfaceAlt : pressed ? c.surface : "transparent" },
            ]}
          >
            <View style={{ flex: 1 }}>
              <Text style={{ color: c.text, fontSize: font.body - 1 }} numberOfLines={1}>
                {item.title || "New chat"}
              </Text>
              {query.trim() && snippetOf(item.id) ? (
                <Text style={{ color: c.textMuted, fontSize: font.small }} numberOfLines={1}>
                  {snippetOf(item.id)}
                </Text>
              ) : null}
            </View>
            {item.pinned && !query.trim() ? (
              <Icon name={{ ios: "pin.fill", android: "push_pin" }} color={c.textMuted} size={14} />
            ) : null}
            {/* The web has no long press to speak of: a ⋯ shown on the row under the pointer or with focus. */}
            {Platform.OS === "web" ? (
              <Pressable
                onPress={() => openActions(item)}
                onFocus={() => setFocused(item.id)}
                onBlur={() => setFocused((f) => (f === item.id ? null : f))}
                accessibilityRole="button"
                accessibilityLabel={`Rename, pin or delete ${item.title || "New chat"}`}
                hitSlop={6}
                // Hidden, it takes no taps: they open the chat, as on a touch screen without hover.
                style={
                  hovered === item.id || focused === item.id || current === item.id
                    ? { opacity: 1 }
                    : { opacity: 0, pointerEvents: "none" }
                }
              >
                <Icon name={{ ios: "ellipsis", android: "more_horiz" }} color={c.textMuted} size={18} />
              </Pressable>
            ) : null}
          </Pressable>
        )}
        ListEmptyComponent={
          <Text style={[styles.none, { color: c.textMuted }]}>
            {query.trim() ? (results ? "No chats match." : "Searching…") : "Your chats will show up here."}
          </Text>
        }
      />
      <View style={[styles.footer, { borderTopColor: c.border }]}>
        <Row
          icon={{ ios: "square.stack.3d.up", android: "deployed_code" }}
          label="Models"
          selected={section === "models"}
          onPress={() => go(() => router.navigate("/models"))}
        />
        {shell ? (
          <Row
            icon={{ ios: "apple.terminal", android: "terminal" }}
            label="Shell"
            selected={section === "shell"}
            muted={!shell.enabled}
            hint={shell.enabled ? "A terminal on the computer" : `Unavailable: ${shell.reason ?? ""}`}
            onPress={() => go(() => router.navigate("/shell"))}
          />
        ) : null}
        <Row
          icon={{ ios: "key", android: "key" }}
          label="Providers"
          selected={section === "providers"}
          onPress={() => go(() => router.navigate("/providers"))}
        />
        <Row
          icon={{ ios: "gearshape", android: "settings" }}
          label="Settings"
          selected={section === "settings"}
          onPress={() => go(() => router.navigate("/settings"))}
        />
        <Pressable
          onPress={() => go(() => router.navigate("/servers"))}
          accessibilityRole="button"
          accessibilityLabel={`Servers. Using ${active ? serverName(active) : "none"}, ${status}`}
          accessibilityState={{ selected: section === "servers" }}
          style={({ pressed }) => [
            styles.row,
            {
              backgroundColor: section === "servers" ? c.surfaceAlt : pressed ? c.surface : "transparent",
            },
          ]}
        >
          <Icon name={{ ios: "desktopcomputer", android: "computer" }} color={c.text} size={20} />
          <View style={{ flex: 1 }}>
            <Text style={{ color: c.text, fontSize: font.body - 1 }} numberOfLines={1}>
              {active ? serverName(active) : "Servers"}
            </Text>
            <View style={styles.status}>
              <View style={[styles.dot, { backgroundColor: dot }]} />
              <Text style={{ color: c.textMuted, fontSize: font.small }}>{status}</Text>
            </View>
          </View>
          <Icon name={{ ios: "chevron.right", android: "chevron_right" }} color={c.textMuted} size={14} />
        </Pressable>
      </View>
    </View>
  );
}

function Row({
  icon,
  label,
  selected,
  onPress,
  muted = false,
  hint,
}: {
  icon: IconName;
  label: string;
  selected: boolean;
  onPress: () => void;
  /** Shown but unavailable here: greyed, and the screen says why. */
  muted?: boolean;
  hint?: string;
}) {
  const c = useTheme();
  const color = muted ? c.textMuted : c.text;
  return (
    <Pressable
      onPress={onPress}
      accessibilityRole="button"
      accessibilityLabel={muted ? `${label}, unavailable` : label}
      accessibilityHint={hint}
      accessibilityState={{ selected }}
      style={({ pressed }) => [
        styles.row,
        { backgroundColor: selected ? c.surfaceAlt : pressed ? c.surface : "transparent" },
      ]}
    >
      <Icon name={icon} color={color} size={20} />
      <Text style={{ color, fontSize: font.body - 1, fontWeight: "500", flex: 1 }}>{label}</Text>
      {muted ? <Text style={{ color: c.textMuted, fontSize: font.small }}>Off</Text> : null}
    </Pressable>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, paddingHorizontal: spacing.sm },
  brand: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
    paddingHorizontal: spacing.sm,
    paddingBottom: spacing.md,
  },
  corner: { paddingTop: spacing.sm, paddingLeft: spacing.md },
  mark: { width: 30, height: 22 },
  collapse: { padding: 6, borderRadius: radius.sm },
  brandText: { fontSize: font.body, fontWeight: "700" },
  row: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.md,
    paddingHorizontal: spacing.sm + 2,
    paddingVertical: spacing.sm + 2,
    borderRadius: radius.md,
    minHeight: 44,
  },
  list: { flex: 1, marginTop: spacing.sm },
  search: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
    marginTop: spacing.sm,
    marginHorizontal: spacing.sm,
    paddingHorizontal: spacing.md,
    height: 40,
    borderRadius: radius.pill,
  },
  searchInput: {
    flex: 1,
    fontSize: font.body - 1,
    paddingVertical: 0,
    outlineWidth: 0,
    ...(Platform.OS === "web" ? ({ outlineStyle: "none" } as object) : {}),
  },
  group: {
    fontSize: font.small - 1,
    fontWeight: "600",
    paddingHorizontal: spacing.sm + 2,
    paddingTop: spacing.lg,
    paddingBottom: spacing.xs,
  },
  chat: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
    paddingHorizontal: spacing.sm + 2,
    paddingVertical: spacing.sm + 2,
    borderRadius: radius.md,
    minHeight: 40,
    justifyContent: "center",
  },
  none: { paddingHorizontal: spacing.sm + 2, paddingTop: spacing.lg, fontSize: font.small },
  footer: { borderTopWidth: StyleSheet.hairlineWidth, paddingTop: spacing.sm, gap: 2 },
  status: { flexDirection: "row", alignItems: "center", gap: 6, marginTop: 1 },
  dot: { width: 7, height: 7, borderRadius: 4 },
});
