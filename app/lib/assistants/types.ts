// A local assistant profile. Instructions and notes are copied into a chat's
// system prompt when the chat starts, so editing the profile later does not
// change conversations that already exist.

export interface Assistant {
  id: string;
  name: string;
  /** Standing instructions copied into the system prompt of chats started with it. */
  instructions: string;
  /** Notes for the assistant, copied after the instructions when a chat starts. Stored on this device only. */
  notes: string;
  /** A model ref, local or hosted, as the model picker has them. */
  model: string;
  createdAt: number;
  updatedAt: number;
}

export interface AssistantDraft {
  name: string;
  instructions: string;
  notes: string;
  model: string;
}
