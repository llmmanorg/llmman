// Android launcher shortcuts that open the same llmman:// links an iOS Shortcut can.
// Static: an XML resource named in the main activity's manifest entry, labels as strings.

const {
  AndroidConfig,
  withAndroidManifest,
  withDangerousMod,
  withStringsXml,
} = require("expo/config-plugins");
const fs = require("node:fs");
const path = require("node:path");

const SHORTCUTS = [
  { id: "new_chat", label: "New chat", long: "Start a new chat", data: "llmman://new" },
  { id: "live", label: "Live", long: "Talk with the model, hands free", data: "llmman://live" },
  { id: "tasks", label: "Tasks", long: "Scheduled tasks", data: "llmman://tasks" },
];

function xml(pkg) {
  const items = SHORTCUTS.map(
    (s) => `  <shortcut
      android:shortcutId="${s.id}"
      android:enabled="true"
      android:icon="@mipmap/ic_launcher"
      android:shortcutShortLabel="@string/shortcut_${s.id}_short"
      android:shortcutLongLabel="@string/shortcut_${s.id}_long">
    <intent
        android:action="android.intent.action.VIEW"
        android:data="${s.data}"
        android:targetPackage="${pkg}"
        android:targetClass="${pkg}.MainActivity" />
  </shortcut>`,
  ).join("\n");
  return `<?xml version="1.0" encoding="utf-8"?>\n<shortcuts xmlns:android="http://schemas.android.com/apk/res/android">\n${items}\n</shortcuts>\n`;
}

module.exports = function withAndroidShortcuts(config) {
  config = withStringsXml(config, (cfg) => {
    for (const s of SHORTCUTS) {
      cfg.modResults = AndroidConfig.Strings.setStringItem(
        [
          { $: { name: `shortcut_${s.id}_short` }, _: s.label },
          { $: { name: `shortcut_${s.id}_long` }, _: s.long },
        ],
        cfg.modResults,
      );
    }
    return cfg;
  });
  config = withAndroidManifest(config, (cfg) => {
    const activity = AndroidConfig.Manifest.getMainActivityOrThrow(cfg.modResults);
    const meta = (activity["meta-data"] ??= []);
    if (!meta.some((m) => m.$["android:name"] === "android.app.shortcuts")) {
      meta.push({ $: { "android:name": "android.app.shortcuts", "android:resource": "@xml/shortcuts" } });
    }
    return cfg;
  });
  return withDangerousMod(config, [
    "android",
    async (cfg) => {
      const dir = path.join(cfg.modRequest.platformProjectRoot, "app/src/main/res/xml");
      fs.mkdirSync(dir, { recursive: true });
      fs.writeFileSync(path.join(dir, "shortcuts.xml"), xml(cfg.android?.package ?? "org.llmman.mobile"));
      return cfg;
    },
  ]);
};
