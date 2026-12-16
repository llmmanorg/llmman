# llmman app privacy

The llmman app for iOS and Android is a client for `llmman serve`, which
you run on your own computer. This page says what the app does with your
data.

## What we collect

Nothing. The app has no analytics, no crash reporting, no ads and no
account, and the llmman project runs no server that it talks to.

## Where your data goes

- **Your llmman server.** Chats, prompts, attached photos and files,
  dictation and Live audio, and pairing codes go to the server you added,
  at the address you typed or scanned. What happens there is up to that
  server: a model it runs locally keeps it on that computer, and a hosted
  model you pick (OpenAI, Anthropic and the like) sends the request on to
  that provider, under its terms.
- **Model pictures.** When you browse models, owners' pictures load from
  Hugging Face and Gravatar, which see your IP address as for any image.
  Your API key is never sent with them.

## What stays on the phone

Conversations, generated images and videos, tasks and settings are stored
on the device. Server API keys and pairing tokens are kept in the system's
secure storage (Keychain on iOS, Keystore on Android). Deleting the app
deletes them. Images you save go to your photo library.

## Permissions

- **Camera:** to scan a pairing QR code and take photos for a chat.
- **Microphone:** for dictation and Live, while you use them.
- **Photos:** to attach the photos you pick and save what you generate.
- **Local network:** to reach your server on your network.
- **Notifications:** to tell you when a task is due or done. They are
  scheduled on the phone; nothing is pushed from a server.

Each can be refused; only the feature that needs it stops working.

## Children

The app is not directed at children under 13.

## Changes and contact

Changes to this page are in the
[llmman repository](https://github.com/llmmanorg/llmman/commits/main/docs/app-privacy.md).
Questions go to the
[issue tracker](https://github.com/llmmanorg/llmman/issues).
