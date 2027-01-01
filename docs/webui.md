# Web UI

`llmman serve` serves a web UI at `/` (`http://127.0.0.1:17434/` by
default). It is built into the binary — no separate install, nothing
fetched from the network — and talks to the daemon over the same HTTP API
every other client uses, so anything it shows is something `llmman`'s
CLI or an Ollama/OpenAI client could ask for too.

A browser asking for any other path outside the daemon's APIs gets the
same page, so a UI route can be reloaded or linked to. The API prefixes
(`/api`, `/v1`, `/llmman`, `/ui`, `/gemini`, `/audio`, `/props`,
`/metrics`, `/infill`) never get it: an unknown path there is a `404`, as it is for
any client that does not ask for HTML.

The sidebar lists past chats and opens the other pages. It has a search
box (title and every message's text, any case, on the server in use); a chat's
⋯ or long press renames, pins (pinned chats come first), shares as text, or
deletes it. A header button starts a _temporary chat_: a banner says it is not
saved, nothing is written to storage, and it is gone when you turn it off,
start another chat or open another page.

- **Chat** — a conversation with any model the daemon can reach. The
  model picker lists the local store (`/v1/models`, with which ones are
  loaded) and every hosted provider the daemon holds a usable key for
  (`/llmman/providers`; see [providers.md](providers.md)). If a provider's list
  fails to load, choose **Try again** or reopen that provider. Replies stream
  over `/v1/chat/completions`; a model's reasoning, when it emits any,
  is shown collapsed above the answer. Each chat keeps unsent text, images and
  files in memory while you switch chats. Images and files still loading stay
  with the chat where you added them. Sending the message, deleting the chat
  or reloading the page clears the draft. The home screen is a new chat. **+**
  offers Camera, Photos, Files and, with a media model, _Create image or
  video_. The field grows to about five lines, then scrolls; empty it shows a
  microphone and **Live**, with text Send, while a reply is written Stop. A
  **Chat** / **Task**
  toggle above the bar (default Chat, not kept; hidden while recording and with
  a media generation model) sets what Send does: in Task mode ("Describe a
  task") Live and **+** are off (no attachments in a task), dictation works,
  and Send opens the New task form with the text as prompt, a title from its
  first words and the chat's model; nothing is sent to a model until the task
  is saved. Images can be attached (chosen, pasted or dropped) when the model
  takes images; text files (txt, md, json, csv, source code, logs; not PDFs or
  documents) with any model, as fenced blocks named after each file in the same
  message, cut at 48,000 characters a file and 120,000 a message with a visible
  _truncated_ note. Under a reply: Copy, Read aloud, Share, Regenerate and
  _Modify response_ (Shorter, Longer, Simpler, More professional, More casual,
  sent as a follow-up, so the earlier reply stays).

  HTTP and HTTPS addresses in replies become links. Balanced parentheses
  stay in the address, and Markdown links like `<https://example.com>`
  display without the angle brackets.

  Diffusion models (`/api/show` capabilities `image`, `video` or `audio`
  rather than `completion`) are listed under *Generate* in the same
  picker. With one selected the composer generates instead, as `llmman
  run` does: an Image / Video / Audio toggle picks what the prompt
  becomes, and the settings button holds `run`'s flags — size, seconds,
  steps, seed, guidance, negative prompt; blank is the model's default.
  Images stream over `/v1/images/generations` with a step counter; a
  video is one `/v1/videos` request and then its `content_url`; audio is
  `/v1/audio/speech`. The result is the reply, with a Download button
  that names the file as `run` does. Each prompt stands alone: a
  diffusion model has no conversation. *Stop* abandons the request; a
  video or audio generation already running finishes on the daemon.

- **Voice** - dictation and **Live** work with whichever model you pick;
  nothing is sent anywhere but the server in use.
  - _Dictation_: the page records 16 kHz mono PCM16 WAV (the app: see
    `app/README.md`) and posts it to `/v1/audio/transcriptions`, which the
    daemon passes to a hosted provider or answers from a local audio model
    (Nemotron Transcribe, Canary, a chat model with an audio projector such as
    Gemma 4; see [api.md](api.md)).
    The audio stays in memory, never written to a file. A browser needs a
    secure context for the microphone: `localhost` (the default address) or
    https, else the page says so.
  - _Which model hears you_: Settings → Voice. On automatic, in order: a local
    speech model, by name (`whisper`, `transcribe`, `parakeet`, `canary`,
    `voxtral`, `asr`, LFM Audio, Qwen Audio…) or by capabilities (`audio` and
    no chat), smallest first; a chat model whose `/api/show` capabilities say
    `audio` (Gemma 4), smallest first (a big one is slow and may answer the
    audio instead of transcribing it); a hosted provider's catalog entry that
    looks like speech-to-text (`whisper`, `transcribe`, `stt`, `parakeet`…).
    Picture, video and text-to-speech models are never picked. Without a
    match, dictation says what to pull. A model the lists miss can be typed in
    the chooser.
  - _Silence_: silence before and after your words is cut (300 ms is kept),
    and a recording with no speech is not sent ("I did not hear anything"). An
    answer that is not speech (the model reading the instruction back, "No
    audio was provided") is dropped the same way.
  - _Read aloud_: the device's voice (browser speech synthesis), or a
    text-to-speech model of the server (`/v1/audio/speech`, played sentence by
    sentence as it arrives; the device voice takes over if the model cannot
    speak). Markdown is reduced to its words first (no symbols, addresses, code
    or emoji). Tapping again stops.
  - _Live_ (`/live`, `llmman://live`): a full-screen hands-free call. About
    1.2 s of quiet after speech ends your turn (loudness alone decides, no
    model); the turn is transcribed and sent in the same chat, marked as
    spoken, and the reply is spoken sentence by sentence while it streams, then
    it listens again. Tap the orb to cut the reply off, or to send at once while
    you talk. A long silence pauses it. It works with any text chat model, keeps
    the screen awake, and stops when the app leaves the screen.
  - Settings → Voice also has the language hint (`en`, `fr-CA`), whether Live
    speaks, and _Try it_.
- **Assistants** (`/assistants`) — local profiles kept on this device:
  a name, standing instructions, notes (with their size shown) and a preferred
  chat model. Starting a chat from an assistant copies its instructions and
  notes, after any server default system prompt, into the chat's own system
  prompt at that moment; later edits to the profile do not change existing
  chats. A chat started with an assistant shows its name in the chat, and
  deleting the assistant leaves its chats in place. No daemon storage or
  endpoint is involved.
- **Tasks** (`/tasks`) - a prompt that runs later with any
  model: once at a date and time, daily at a time, or weekly on chosen days.
  Each run is a normal chat titled "<task> · <date>". The page shows each
  task's last run, status (OK, failed with the error, or _server not
  reachable_, retried with a growing wait, task kept) and next run, and has
  _Run now_. The time is the device's wall clock and keeps its hour through
  daylight saving changes. A task runs when due with the app open, when the app
  comes to the front (once for everything missed), and, on a phone, from a
  background task the system starts when it sees fit. In the browser tasks run
  only while the page is open, with no notifications. On the phone a local
  notification marks each due time and another says when a run is done or
  failed; a tap opens the result.
- **Models** (`/models`) — opens on popular models
  (`/llmman/search/popular`: Docker Hub's most pulled, then Hugging
  Face's most downloaded GGUF), searches Docker Hub and Hugging Face
  (`/llmman/search`, the rows `llmman search` prints), and has a *Pulled*
  tab for what this machine already has. Selecting a model opens its card
  (`/llmman/search/model`): each tag or quantization with its size, a
  rough fit against this machine's model memory (`/llmman/node`; weights
  only, not context), *Pull*, which streams `/api/pull`'s progress, and
  the repo's README. A Hugging Face card has an optional, masked *Hugging
  Face token* field for a gated or private repository: it goes with that
  one pull over https or to this computer (never plain http to another one)
  and is kept nowhere. It is also offered, with *Pull*, when the card cannot
  load (401, 403, 404) and when a pull is refused with 401 or 403. *Stop
  watching* only stops following a pull: the daemon finishes the download.
  The README's HTML is reduced to its
  links, headings and text, and its images are left out, so it renders
  like a reply. A model already here can be chatted with, loaded,
  unloaded or deleted; the Models page also shows a **Local storage**
  summary (model count, repositories and summed model size), the delete
  confirmation names the local copy's size and whether it is loaded, and a
  dismissible banner confirms the removal and the model copy's size. The
  search box also takes a full reference, with
  its registry or scheme — an OCI image, `hf.co/…`, `ms://…`, `ngc://…`,
  `s3://…`, `gs://…`, a `magnet:?…` link or an https `.torrent` URL — and
  pulls it. Owners' pictures load from Hugging
  Face and Gravatar through `/llmman/search/avatar`, the one thing the
  page fetches from outside the daemon; without one, or with an API key
  the browser cannot attach to an image request, the row shows initials.
- **Shell** (`/shell`) — a terminal on the machine running `llmman
  serve`, as the user running it: the login shell in a pty, bridged over
  a WebSocket at `/llmman/shell`. `llmman` itself is on `PATH` there, so
  `llmman launch claude --model …` or `llmman ps` work as they would in
  any terminal. Shift- or cmd/ctrl-click a URL in the output to open it
  in a new tab.
- **Set up** (`/setup`): the first screen when the daemon has nothing to chat
  with (no usable hosted provider, no local model): "Choose how to chat", with
  Anthropic, OpenAI and Google, *More providers* (the catalogue, searchable),
  *Run a model on* `<label>` (the connected server's name, or its host and port
  if it has no name; *this computer* on the same machine, or *this phone* on
  Android; the Models page with a small model searched for) and a quiet
  *Use another computer running llmman* link. *Skip for now*
  goes to the chat, which then offers *Add a provider*. It is decided once per
  server per launch; a skip is remembered, and *Providers* has an *Open Set up*
  link. A page served by the daemon itself (this UI, the Android app) never
  starts at the Connect form.
- **Providers**: the hosted providers the daemon knows, each with what the
  daemon holds (key, OAuth, expired). A provider's screen lists its login methods (`GET
  /llmman/providers/:id/login`, see [api.md](api.md#signing-in-to-a-provider)):
  the first open (a key with the provider's console link, a Claude subscription
  token, a device code, or a browser sign-in), the others under *Other ways to
  sign in*, those that read files or run commands on the daemon's computer
  under *Advanced*. The secret goes once to the daemon in a POST body, which
  keeps it (`credentials.json`, or `llmman.conf` for the older `PUT`/`DELETE
  /llmman/providers/:id/key`, which still works); the browser keeps nothing
  and the field is cleared on success. A device code shows the time left while
  the app polls `/llmman/logins/:flow`; a browser sign-in from a page not on
  the daemon's computer is refused (409) and the screen shows the message.
  After a sign-in the model picker has the provider's models and a new chat
  starts on its flagship (else its first chat model).
- **Settings** — theme (the system's unless set), the name the greeting
  uses, whether Enter or Cmd/Ctrl+Enter sends, this daemon's API key, and
  the conversations: export as JSON (without images or generated media),
  import such a file into the server in use (a chat that is already here is
  skipped), or delete.
  *Connect a phone* pairs the llmman app on a phone as `llmman pair` does
  ([api.md](api.md#pairing-devices)): *Pair a phone* shows a one-time code
  and its QR code for the address picked, the server's own or one
  `/llmman/connect` reports, and the paired devices are listed with
  *Revoke*. A daemon that only listens on this computer says how to
  restart it on the network instead.
  *About* names the daemon's version and executable.
- **Servers** — the daemon that served the page, and any other `llmman
  serve` added by address and key, or by a pairing code on a daemon that
  pairs; the page talks to the one selected. The iOS and Android apps add
  a server the same way, and can also scan the pairing QR code or open an
  `llmman://pair` link, which fills in the address and code and pairs on
  *Pair*.
  That daemon's CORS has to allow the page's origin: localhost is allowed
  by default, anything else through `LLMMAN_ORIGINS`
  ([configuration.md](configuration.md)).

Every page is a path, so it can be reloaded or linked to. The phone apps
also open `llmman://new?prompt=…` (a new chat with that prompt in the bar;
`&send=1` sends it), `llmman://live`,
`llmman://tasks` and `llmman://tasks/new?prompt=…` (the New task form, title
from the prompt's first words), usable from an iOS Shortcut ("Open URL") or an
Android launcher shortcut (long press the icon); old `#/models`
and `#/c/<id>` links still land where they did. Cmd/Ctrl+Shift+O starts a
new chat, `Cmd/Ctrl+\` shows or hides the sidebar, and Escape closes a
sheet.

Conversations and generated media are stored in the browser (IndexedDB),
not by the daemon. Chats kept by the earlier built-in UI on the same
origin are imported once, and its theme and settings carry over.
If a chat cannot be saved, a warning above the message box explains why.
The reply stays on screen. Copy anything you need before closing or reloading
the page. The warning disappears when the chat saves successfully.
If only the chat list fails to update, the warning says the chat was saved
but may be missing from the list.

A daemon that requires an API key ([api.md](api.md#authentication))
serves the page itself without one — it is only files — and the page
asks for the key on its first `401` from llmman, keeps it in the
browser's local storage (scoped to the page's path, so two daemons behind
one gateway never share one), and sends it on every call thereafter; a
`401` relayed from a hosted provider is shown as that provider's error,
not as a wrong key. *Settings* shows and changes it. The shell's WebSocket
carries it as a subprotocol, since a browser cannot set a header on an
upgrade.

## The shell's guard rails

A shell endpoint is only acceptable because the daemon is, by default,
reachable only from the machine it runs on. Four checks keep it that
way:

1. **Loopback only.** When `LLMMAN_HOST` binds beyond loopback
   (`0.0.0.0`, a LAN address), the shell is off: a WebSocket upgrade gets
   `403` and the UI greys out *Shell* with the reason. Inference over the
   network behind an API key is a choice an operator can make; a shell
   is not, even behind one. On loopback, a daemon with keys requires one
   for the shell as for every other route.
2. **The daemon's token.** `llmman serve` makes a random token the first
   time it starts on an address and writes it, readable only by its user,
   to `shell-<host>-<port>.token`
   (`<host>` as `LLMMAN_HOST` spells it, so `shell-127.0.0.1-17434.token`
   by default; an IPv6 host loses its brackets and its colons become `_`,
   so `[::1]` gives `shell-__1-17434.token`; `<port>` the one it listens
   on, which the OS picks for `LLMMAN_HOST=127.0.0.1:0`) in llmman's data
   directory (`~/.local/share/llmman`, `%LOCALAPPDATA%\llmman` on Windows).
   An upgrade must offer it as the subprotocol `llmman.shell.<token>`, API
   keys or not; without it the upgrade gets `401`. When its stderr is a
   terminal, `serve` prints a link to the UI that carries the token in its
   fragment (`http://127.0.0.1:17434/#shell-token=<token>`); a detached
   daemon does not, since its log may be readable by other users. A daemon
   that cannot save the token and has no terminal to print the link to
   turns the shell off and says why, since no client could learn the token.
   The page takes the token from the fragment, which the browser never
   sends, keeps it in local storage like the key, and takes it off the
   address. Without one, *Shell* says how to get it. A restart reuses the
   saved token, so a page that has it keeps working, unless the file is
   gone, malformed or (on Unix) readable by others. Turning the shell off
   deletes it; delete it yourself to get a new one. Processes running as
   the same user can read the file, so the token keeps out other users of the machine and anything
   that reaches the port from elsewhere (a forwarded port, a container's or
   VM's route to the host).
3. **Same-site browsers only.** Browsers do not apply CORS to WebSockets,
   so a page on any site could otherwise open
   `ws://127.0.0.1:17434/llmman/shell` from a visitor's browser. The
   route checks the `Origin` header itself against the same patterns as
   the CORS layer — every localhost spelling plus `LLMMAN_ORIGINS`
   ([configuration.md](configuration.md)) — except patterns whose `*`
   covers the host (`*`, `https://*.example.com`), which are fine for CORS
   and refused here. A request with no `Origin` (not a browser) passes
   this check; it still needs the token.
4. **`LLMMAN_SHELL=off`** removes it entirely for an operator who wants
   the UI without it. Any other value is the program to run instead of
   the login shell, split like `LLMMAN_VLLM_ARGS`, so a quoted argument
   keeps its spaces (`LLMMAN_SHELL="tmux new -A -s llmman"`,
   `LLMMAN_SHELL="sh -c 'exec tmux new -A -s llmman'"`).

`GET /llmman/shell` without a WebSocket upgrade always answers `200` with
`{"enabled": true, "token_required": true}` or `{"enabled": false,
"reason": "…", "token_required": true}`; only the upgrade itself is
refused, with `403`, or `401` without the token. That is how the UI knows
before it tries. A daemon older than the token omits `token_required`,
and the UI opens its shell without one. `serve` logs the same at startup:
`[llmman] shell: on (bound to loopback; LLMMAN_SHELL=off removes it), its
token is in <file>` or `[llmman] shell: off (<reason>)`. The page is also served with `frame-ancestors 'none'`, so another
site cannot frame it and reach the shell through the trusted origin, and
`base-uri 'self'`, so its base cannot move to another site.

### Protocol

For anyone wiring up another terminal: the client sends binary frames of
keystrokes and text frames of `{"resize":{"cols":N,"rows":N}}`; the
daemon sends binary frames of pty output and, when the program exits, a
final text frame `{"exit":CODE}` before closing. Closing the socket kills
the program.

## Working on it

The page is a React Native app (Expo, with Expo Router), whose source is
under `app/`; the iOS and Android apps are built from the same source.
What `cargo build` embeds is its web export, committed under `webui/`, so
building llmman needs no Node.js: `build.rs` gzips every file there into
the binary (`src/webui/`). CI checks that `webui/` is the export of
`app/`, so a change to `app/` is committed with a fresh export:

```
cd app
npm ci
npm run check
npm run export-web -- ../webui
```

The export has no absolute paths, so the page works under a gateway's
path prefix ([compose.md](compose.md)), and no binaries: the manatee
mark is downloaded by `build.rs` from the `docs-assets` GitHub release,
pinned by SHA-256 (`FETCHED_ASSETS`), and served as `ui/manatee.png`; an
offline build warns and ships a blank image in its place. `npm ci`
downloads the same file for the app's icons.

To iterate without rebuilding llmman, run the export into any directory
and point the daemon at it:

```
LLMMAN_WEBUI_DIR=/tmp/webui cargo run -- serve
```

Files are then read from disk on every request, uncompressed and
uncached, so an export and a reload is the whole loop; `npm start` and
`w` also serve the page from Expo's development server, which reaches
the daemon as another server would. Markdown from models is rendered by
`app/lib/markdown.ts` into plain components, never as HTML — with a shell
on the same origin, an HTML injection in a model's reply would be a
remote shell.
