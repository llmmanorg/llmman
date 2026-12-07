// Transcription and speech on the daemon (docs/api.md); the multipart upload is built here as bytes so every fetch sends it alike.

import { ApiError, errorFrom, parseJson, type ApiClient } from "./client";
import { speech } from "./media";

const encoder = new TextEncoder();

export function multipartBody(
  fields: Record<string, string>,
  file: { field: string; name: string; type: string; bytes: Uint8Array },
  boundary: string,
): Uint8Array {
  const quote = (s: string) => s.replace(/["\r\n]/g, "_");
  const head: string[] = [];
  for (const [name, value] of Object.entries(fields)) {
    head.push(`--${boundary}\r\nContent-Disposition: form-data; name="${quote(name)}"\r\n\r\n${value}\r\n`);
  }
  head.push(
    `--${boundary}\r\nContent-Disposition: form-data; name="${quote(file.field)}"; filename="${quote(file.name)}"\r\n` +
      `Content-Type: ${file.type}\r\n\r\n`,
  );
  const start = encoder.encode(head.join(""));
  const end = encoder.encode(`\r\n--${boundary}--\r\n`);
  const out = new Uint8Array(start.length + file.bytes.length + end.length);
  out.set(start, 0);
  out.set(file.bytes, start.length);
  out.set(end, start.length + file.bytes.length);
  return out;
}

function boundary(): string {
  const random = Array.from({ length: 16 }, () => Math.floor(Math.random() * 36).toString(36)).join("");
  return `----llmman${random}`;
}

export interface TranscribeRequest {
  model: string;
  /** 16 kHz mono PCM16 WAV, the format every server model takes. */
  wav: Uint8Array;
  language?: string;
  signal?: AbortSignal;
  timeoutMs?: number;
}

export async function transcribe(
  client: ApiClient,
  { model, wav, language, signal, timeoutMs }: TranscribeRequest,
): Promise<string> {
  const edge = boundary();
  const lang = language?.trim();
  const body = multipartBody(
    { model, response_format: "json", ...(lang ? { language: lang } : {}) },
    { field: "file", name: "audio.wav", type: "audio/wav", bytes: wav },
    edge,
  );
  const r = await client.request(
    "v1/audio/transcriptions",
    { method: "POST", headers: { "content-type": `multipart/form-data; boundary=${edge}` }, bytes: body },
    { signal, timeoutMs },
  );
  if (!r.ok) throw await errorFrom(r);
  const text = await r.text();
  // Some servers answer plain text despite response_format=json.
  let out: unknown;
  try {
    out = parseJson<{ text?: unknown }>(text).text;
  } catch {
    out = text;
  }
  if (typeof out !== "string") throw new ApiError("the transcription had no text", r.status, "protocol");
  return out.trim();
}

export interface SpeakRequest {
  model: string;
  input: string;
  voice?: string;
  signal?: AbortSignal;
}

export const synthesizeSpeech = (client: ApiClient, { model, input, voice, signal }: SpeakRequest) =>
  speech(client, { model, input, ...(voice?.trim() ? { voice: voice.trim() } : {}) }, signal);
