// "Modify response": a follow-up that asks for the reply again in another
// shape. It is sent as the next user message, so the earlier reply stays.

export interface Modification {
  label: string;
  instruction: string;
}

export const MODIFICATIONS: readonly Modification[] = [
  { label: "Shorter", instruction: "Make your previous response shorter." },
  { label: "Longer", instruction: "Expand your previous response with more detail." },
  { label: "Simpler", instruction: "Rewrite your previous response in simpler words." },
  { label: "More professional", instruction: "Rewrite your previous response in a more professional tone." },
  { label: "More casual", instruction: "Rewrite your previous response in a more casual, friendly tone." },
];

export const CONTINUE_INSTRUCTION =
  "Continue exactly where your last response stopped. Do not repeat what you already wrote.";
