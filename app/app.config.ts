import type { ExpoConfig } from "expo/config";

// The manatee's backdrop, shared with scripts/make-icons.mjs.
import brand from "./assets/brand.json";

// What the microphone is for, said once for both platforms' permission prompts.
const MICROPHONE =
  "llmman listens while you dictate or talk in Live. The audio is sent to the llmman server you chose (and to the model provider it uses, if you pick a hosted speech model) and is not kept.";

const config: ExpoConfig = {
  name: "llmman",
  slug: "llmman-mobile",
  version: "1.0.0",
  // All orientations: iPad apps are expected to rotate, and landscape helps on a phone too.
  orientation: "default",
  icon: "./assets/icon.png",
  userInterfaceStyle: "automatic",
  scheme: "llmman",
  ios: {
    // Light on the pale teal, dark as the mark alone on the system's dark
    // backdrop, tinted as a grayscale mark the system colours.
    icon: {
      light: "./assets/icon.png",
      dark: "./assets/icon-dark.png",
      tinted: "./assets/icon-tinted.png",
    },
    supportsTablet: true,
    bundleIdentifier: "org.llmman.mobile",
    // Only the system's HTTPS, so no export compliance question on each upload.
    config: { usesNonExemptEncryption: false },
    // The required-reason APIs the libraries use, declared in the app's own
    // manifest too: App Store Connect checks the app's, not only theirs.
    // Nothing is collected or tracked: chats go to the user's own server.
    privacyManifests: {
      NSPrivacyTracking: false,
      NSPrivacyTrackingDomains: [],
      NSPrivacyCollectedDataTypes: [],
      NSPrivacyAccessedAPITypes: [
        {
          NSPrivacyAccessedAPIType: "NSPrivacyAccessedAPICategoryUserDefaults",
          NSPrivacyAccessedAPITypeReasons: ["CA92.1"],
        },
        {
          NSPrivacyAccessedAPIType: "NSPrivacyAccessedAPICategoryFileTimestamp",
          NSPrivacyAccessedAPITypeReasons: ["C617.1", "0A2A.1", "3B52.1"],
        },
        {
          NSPrivacyAccessedAPIType: "NSPrivacyAccessedAPICategorySystemBootTime",
          NSPrivacyAccessedAPITypeReasons: ["35F9.1"],
        },
        {
          NSPrivacyAccessedAPIType: "NSPrivacyAccessedAPICategoryDiskSpace",
          NSPrivacyAccessedAPITypeReasons: ["E174.1", "85F4.1"],
        },
      ],
    },
    infoPlist: {
      // llmman serve speaks plain HTTP on the LAN: allow it for local
      // addresses only, not the internet.
      NSAppTransportSecurity: { NSAllowsLocalNetworking: true },
      NSLocalNetworkUsageDescription:
        "llmman connects to the computer running llmman serve on your local network.",
      NSMicrophoneUsageDescription: MICROPHONE,
    },
  },
  android: {
    package: "org.llmman.mobile",
    adaptiveIcon: {
      backgroundColor: brand.background,
      foregroundImage: "./assets/android-icon-foreground.png",
      monochromeImage: "./assets/android-icon-monochrome.png",
    },
    predictiveBackGestureEnabled: false,
    // POST_NOTIFICATIONS for tasks; RECORD_AUDIO comes with the audio plugins below.
    // No exact alarms: a slightly late reminder needs no special permission.
    permissions: ["android.permission.POST_NOTIFICATIONS"],
  },
  web: {
    // One page: llmman serve answers only `/` with index.html.
    output: "single",
    favicon: "./assets/favicon.png",
    name: "llmman",
    themeColor: brand.background,
  },
  plugins: [
    // On the web each route is its own chunk, loaded when it is opened: the
    // page starts with the chat alone, not the shell, models or settings.
    // Native apps load routes up front, as before.
    ["expo-router", { asyncRoutes: { web: true, default: false } }],
    "expo-secure-store",
    [
      "expo-splash-screen",
      {
        image: "./assets/llmman-mark.png",
        imageWidth: 160,
        resizeMode: "contain",
        backgroundColor: brand.background,
        dark: { image: "./assets/llmman-mark.png", backgroundColor: brand.darkBackground },
      },
    ],
    // Photos and codes only, but its plugin strips RECORD_AUDIO unless told the app
    // records, which dictation and Live need.
    [
      "expo-camera",
      {
        cameraPermission:
          "llmman uses the camera to scan the pairing code your computer shows and to take photos for a chat.",
        microphonePermission: MICROPHONE,
        recordAudioAndroid: true,
      },
    ],
    [
      "expo-image-picker",
      {
        photosPermission: "llmman attaches the photos you choose to a chat.",
        cameraPermission:
          "llmman uses the camera to scan the pairing code your computer shows and to take photos for a chat.",
        microphonePermission: MICROPHONE,
      },
    ],
    [
      "expo-media-library",
      {
        photosPermission: "llmman saves the images and videos it generates to your photo library.",
        savePhotosPermission: "llmman saves the images and videos it generates to your photo library.",
        isAccessMediaLocationEnabled: false,
        granularPermissions: ["photo", "video"],
      },
    ],
    [
      "expo-build-properties",
      {
        // llmman serve speaks plain HTTP on the LAN. Android's network
        // security config matches domains only, not IP ranges, so cleartext
        // cannot be limited to private addresses and is allowed app-wide
        // (iOS limits it to local networks, above).
        android: {
          usesCleartextTraffic: true,
          // R8 strips the no-argument constructor WorkManager's Room database (from
          // expo-background-task) is created from by reflection, crashing at launch.
          extraProguardRules: "-keep class * extends androidx.room.RoomDatabase { <init>(); }",
        },
      },
    ],
    // Generated video and sound play in the chat, in the foreground only.
    ["expo-video", { supportsBackgroundPlayback: false, supportsPictureInPicture: false }],
    // Server speech playback and the microphone permission. No background audio: Live
    // ends when the app leaves the screen.
    [
      "expo-audio",
      { microphonePermission: MICROPHONE, recordAudioAndroid: true, enableBackgroundPlayback: false },
    ],
    // Streams 16 kHz mono PCM, since expo-audio cannot record a WAV the server reads on
    // Android. Everything beyond the microphone is off.
    [
      "@siteed/audio-studio",
      {
        enablePhoneStateHandling: false,
        enableNotifications: false,
        enableBackgroundAudio: false,
        enableDeviceDetection: false,
        iosConfig: { microphoneUsageDescription: MICROPHONE },
      },
    ],
    // Local notifications for tasks (due, run done); nothing is pushed from a server.
    [
      "expo-notifications",
      { icon: "./assets/android-icon-monochrome.png", color: "#1F7A72", defaultChannel: "tasks" },
    ],
    // Runs due tasks in the background (WorkManager, BGTaskScheduler); adds iOS's
    // `processing` background mode.
    "expo-background-task",
    // Launcher shortcuts that open llmman://new, llmman://live and llmman://tasks.
    "./plugins/withAndroidShortcuts",
    // Font or display size changes must not recreate the activity.
    "./plugins/withActivityConfigChanges",
  ],
  // Set by scripts/export-web.mjs only: a placeholder base path it swaps
  // for one found at run time, so the page works under any path prefix.
  experiments: process.env.LLMMAN_EXPORT_BASE ? { baseUrl: process.env.LLMMAN_EXPORT_BASE } : undefined,
  // No typed routes: they are generated into .expo/ by a running dev
  // server, so `tsc` on a fresh checkout would see a different program.
};

export default config;
