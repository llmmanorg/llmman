// Asked to transcribe silence, chat models answer the request ("No audio was provided") or read the
// instruction back; that must not reach the message.

export const NOT_HEARD = "I did not hear anything";

/** Mirrors DEFAULT_TRANSCRIPTION_PROMPT in src/cmd/serve/openai.rs. */
export const TRANSCRIPTION_INSTRUCTION =
  "Transcribe the speech in this audio. Reply with only the words spoken, with no introduction, heading or quotation marks.";

function plain(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim();
}

const INSTRUCTION = plain(TRANSCRIPTION_INSTRUCTION);
/** An echo can stop short, so the first sentence is enough to match. */
const INSTRUCTION_START = plain(TRANSCRIPTION_INSTRUCTION.split(".")[0]!);

const REFUSALS = [
  /^no audio\b/,
  /^no (speech|spoken words|audible (speech|audio|sound|content|words)|transcri\w+)\b/,
  /^(there is|there s|there was|there were|there seems to be|there appears to be) no (audio|speech|sound|spoken|voice|audible)/,
  /^(there is|there s) nothing to transcribe/,
  /^(i )?(m )?(did not|didn t|do not|don t|can not|cannot|can t|could not|couldn t|am unable to|m unable to|was unable to) (hear|detect|find|process|transcribe|listen|make out)\b.*\b(audio|speech|anything|voice|recording|words)\b/,
  /^(i )?(m )?(sorry|apologi[sz]e)\b.*\b(audio|speech|recording|transcri\w*|hear)\b/,
  /^(the )?(audio|recording) (is|was|appears|seems|has|contains|does not|doesn t|did not|didn t)\b.*\b(silent|empty|blank|silence|inaudible|no speech|no audio|nothing|not (been )?(provided|included|attached)|missing)\b/,
  /^(audio|recording) (not|was not|wasn t) (provided|included|attached)/,
  /^unfortunately\b.*\b(no audio|no speech|hear anything|nothing to transcribe)\b/,
];

/** Recogniser markers such as [BLANK_AUDIO], (silence), *music*. */
const MARKER = /^[[(*]\s*([^\])*]{1,30}?)\s*[\])*]$/;
const MARKER_WORDS = /\b(blank|silence|silent|no audio|no speech|inaudible|music|noise|no sound)\b/;

/** A long text that merely begins like a refusal is speech. */
const REFUSAL_MAX_CHARS = 240;

export function isNotSpeech(text: string): boolean {
  const trimmed = text.trim();
  if (!trimmed) return true;
  const said = plain(trimmed);
  if (!said) return true;
  if (said === INSTRUCTION || said.startsWith(INSTRUCTION_START)) return true;
  const marker = MARKER.exec(trimmed);
  if (marker) return MARKER_WORDS.test(plain(marker[1]!));
  if (trimmed.length > REFUSAL_MAX_CHARS) return false;
  return REFUSALS.some((re) => re.test(said));
}

export function heardText(text: string): string {
  return isNotSpeech(text) ? "" : text.trim();
}
