# llmman app

The web UI `llmman serve` serves at `/`, and the iOS and Android apps, built
from one Expo (React Native) source. What the page does is in
[docs/webui.md](../docs/webui.md).

```
npm ci                          # also downloads the mark and makes the icons
npm start                       # dev server: w opens a browser, i/a a simulator
npm run check                   # typecheck, lint, format, tests
npm run export-web -- ../webui  # the web UI llmman embeds; commit the result
```

CI fails when `webui/` is not the export of this source, so run the export
and commit `webui/` with any change here. To try a change in llmman without
rebuilding it, export to a directory and run
`LLMMAN_WEBUI_DIR=<that dir> llmman serve`.

The native apps build with `npx expo run:ios` or `npx expo run:android`
(Xcode or Android Studio), or with EAS; `ios/` and `android/` are generated,
never edited. Expo changes between SDKs: check the docs for the SDK in
`package.json` rather than memory.

Store builds go through EAS (`eas.json`): `eas build --profile production`
then `eas submit`. EAS keeps the build number and raises it on each
production build; `version` in `app.config.ts` is the one users see.
`preview` makes an installable build for testers. The project is linked to
EAS once with `eas init`, which prints the `extra.eas.projectId` to add to
`app.config.ts` by hand, since it cannot edit a TypeScript config.

`api/` is the only code that talks HTTP (lint enforces it), and API keys
live in the platform's secure store (localStorage on the web), never in
AsyncStorage or logs.

## First run and signing in

The first screen is decided in `app/(drawer)/_layout.tsx` with
`lib/firstRun.ts` and `lib/useSetupGate.ts`: no server (iOS, a plain Android
build) is Connect, whose lead says llmman runs on a computer or on an Android
phone with the llmman app; no usable hosted provider and no local model is
**Set up** (`app/setup.tsx`, [docs/webui.md](../docs/webui.md)); otherwise the
home chat. A page served by the daemon (web export, Android WebView) has its
server, so it never starts at Connect. A skip is remembered per server in
AsyncStorage (no secret in it).

Signing in is the daemon's login API ([docs/api.md](../docs/api.md#signing-in-to-a-provider)):

- `api/logins.ts`: typed client (methods, start, follow, cancel, sign out)
- `lib/loginSession.ts`, `lib/useLoginSession.ts`: one sign-in as plain
  TypeScript state: starting, pending (polled every 3 s), done, failed,
  cancelled
- `lib/loginMethods.ts`, `lib/providerLinks.ts`, `lib/credentialText.ts`: the
  method shown first, the console-link table, what a credential is called
- `components/login/` (`SignIn`, `MethodPanel`, `Countdown`): a method drawn
  by its kind
- `components/providers/ProviderList.tsx`: the Providers list and Set up's
  "More providers"
- `app/provider-key.tsx`, `app/setup.tsx`: the sign-in screen and Set up

The app stores and logs no key and clears the field on success.
`signOutProvider` also removes a key the older `PUT
/llmman/providers/:id/key` put in `llmman.conf`.

## Voice, Tasks and Assistants

Features: [docs/webui.md](../docs/webui.md). Where things are:

- `lib/voice/`: `wav.ts` (16 kHz mono PCM16 WAV, resampling), `vad.ts` (end of
  speech from loudness), `clip.ts` (trims silence; no clip without speech),
  `heard.ts` (non-speech answers), `speech.ts` (markdown to spoken sentences),
  `models.ts` (which model hears and speaks), `useMicRecorder.ts` / `.web.ts`,
  `useDictation.ts`, `useLive.ts`, `speaker.ts`, `readAloud.ts`
- `lib/assistants/`: `types.ts`, `store.ts` (local profiles), `prompt.ts`
  (instructions and notes copied into a chat's system prompt), `chat.ts`
  (a conversation started with an assistant), and `lib/useOpenAssistantChat.ts`;
  screens in `app/(drawer)/assistants`. Tasks are not linked to assistants yet.
- `lib/tasks/`: `schedule.ts` (next run, DST, catch-up, what a run leaves: pure
  and tested), `store.ts`, `runner.ts`, `notify.ts` / `.web.ts`, `background.ts`
  / `.web.ts`, `useTaskLifecycle.ts`
- `lib/files.ts`, `lib/chatSearch.ts`, `lib/temporaryChat.ts`, `lib/newChat.ts`:
  attached text files, chat search, the temporary chat, new chats from links
- `api/audio.ts`: `/v1/audio/transcriptions` (multipart, built by hand) and
  `/v1/audio/speech`
- `app/live.tsx`, `app/(drawer)/tasks`, `app/choose-model.tsx`,
  `app/new.tsx`: the new screens

**Prompt bar.** `components/chat/Composer.tsx` is one rounded row about 56 dp
high ([docs/webui.md](../docs/webui.md)). The field is one line at rest and
grows to five (`fieldMetrics`: line height follows text size); the buttons sit
in a one-line box at the bottom of the row, level with the last line. On the
web the field follows its content's height itself (a textarea does not grow).
`ModeToggle.tsx` is per chat screen; Live has no bar. In Task mode Send opens
`app/(drawer)/tasks/[id]` as `new` with `prompt`, `title` and `model`
parameters (`suggestTitle` in `lib/tasks/form.ts`); returning after a save
empties the field, otherwise the text stays.

**Recording.** The server wants WAV (Nemotron: 16 kHz mono PCM16). expo-audio
records WAV on iOS but only compressed formats on Android, so a phone streams
PCM with [`@siteed/audio-studio`](https://github.com/deeeed/audiolab) (Expo SDK
58 and React Native 0.88 peers, a config plugin, last release December 2026,
MIT) and `lib/voice/wav.ts` makes the WAV; its plugin options turn off all but
the microphone (no foreground service, notification, phone state or Bluetooth
permission). The web uses an AudioWorklet (`useMicRecorder.web.ts`), so the
library is not in the web bundle. `expo-speech-recognition` was not used: on
Android it uses the system recognizer (Google's on most phones) and would not
work with the server's own models.

**Testing on a device.** `npx expo prebuild` then `npx expo run:android` (or
`run:ios`); Expo Go cannot load the audio module. Try dictation, Live, the
Tasks page's _Run now_, and a task a few minutes ahead with the app in the
background (the system decides when it fires: at most every 15 minutes, often
later; a debug build can force it with
`BackgroundTask.triggerTaskWorkerForTestingAsync()` from expo-background-task).
Links: `adb shell am start -a android.intent.action.VIEW -d "llmman://live"`,
`xcrun simctl openurl booted "llmman://new?prompt=Hello&send=1"`.

**Android release builds.** Expo SDK 58 builds release with R8
(`android.enableMinifyInReleaseBuilds`). WorkManager (from
expo-background-task) creates its Room database by reflection on the generated
constructor, so without a keep rule the release app crashes at launch
(`NoSuchMethodException: androidx.work.impl.WorkDatabase_Impl.<init>`).
`app.config.ts` gives expo-build-properties `android.extraProguardRules` with
`-keep class * extends androidx.room.RoomDatabase { <init>(); }`, which `expo
prebuild` writes into `android/app/proguard-rules.pro`, `--clean` too. The
other native modules (audio-studio, notifications, speech, document-picker,
keep-awake, task-manager) ship their own rules or use no reflection; the JNI
methods of audio-studio are kept by the default `proguard-android-optimize.txt`.

**iOS.** `app.config.ts` sets `NSMicrophoneUsageDescription`, and
expo-background-task's plugin adds the `processing` background mode and the
`BGTaskSchedulerPermittedIdentifiers` entry. iOS runs background tasks when it
chooses, if at all. This repository's checks run no iOS native build; they run
`npx expo prebuild --platform ios --no-install`.
