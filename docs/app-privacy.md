# llmman app privacy

The llmman app for iOS and Android (`org.llmman.mobile`) is a client for
`llmman serve`, which you run on your own computer. This page says what the
app does with your data. The Android APK that runs the daemon on the phone
itself is described in [android.md](android.md).

## What we collect

Nothing. The app has no analytics, no crash reporting, no ads and no
account, and the llmman project runs no server that it talks to.

## Where your data goes

- **Your llmman server.** Chats, prompts, attached photos and files,
  dictation and Live audio, and pairing codes go to the server you added,
  at the address you typed or scanned. So does a hosted provider's API key
  or sign-in you set in the app: the server keeps it and uses it for that
  provider's requests. What happens there is up to that server: a model it
  runs locally keeps it on that computer, and a hosted model you pick
  (OpenAI, Anthropic and the like) sends the request on to that provider,
  under its terms. Dictation and Live audio go to the speech model you pick
  in Settings, Voice. On Automatic that is a local one the server has, else
  a connected hosted provider's.
- **Model search.** Your server sends what you search for and the models
  you open to Docker Hub and Hugging Face, which see the server's IP
  address. It looks up the owners' pictures there too, and the app then
  loads each picture from where the registry says it is (Hugging Face or
  Gravatar), which sees the phone's IP address as for any image. Your API
  key is never sent with them.

## What stays on the phone

Conversations, generated images and videos, tasks and settings are stored
in the app's own storage, which the system may include in your iCloud or
Google backup if you have backups on. Server API keys and pairing tokens
are kept in the system's secure storage (Keychain on iOS, Keystore on
Android). Deleting the app deletes its storage, and on Android the keys;
on iOS the Keychain can keep them after the app is gone, so remove a server
in the app first, or revoke its device on the computer
(`llmman pair --revoke <id>`, or the web UI's Settings). Images you save go to
your photo library.

## Permissions

- **Camera:** to scan a pairing QR code and take photos for a chat.
- **Microphone:** for dictation and Live, while you use them.
- **Photos:** to save what you generate. Photos you attach are picked in
  the system's picker, which needs no permission.
- **Local network:** to reach your server on your network.
- **Notifications:** to tell you when a task is due or done. They show the
  task's title and the start of its reply or error, which the system can
  show on the lock screen. They are scheduled on the phone; nothing is
  pushed from a server.

Each can be refused; only the feature that needs it stops working.

## Children

The app is not directed at children under 13.

## Changes and contact

Changes to this page are in the
[llmman repository](https://github.com/llmmanorg/llmman/commits/main/docs/app-privacy.md).
Questions go to the
[issue tracker](https://github.com/llmmanorg/llmman/issues).
