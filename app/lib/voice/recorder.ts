// The recorder interface shared by useMicRecorder.ts (phone) and useMicRecorder.web.ts (browser).

export interface RecordStart {
  /** `level` is 0 to 1; `ms` is the block's length. */
  onLevel?: (level: number, ms: number) => void;
  /** Called when MAX_RECORD_MS ends the recording. */
  onLimit?: () => void;
}

export interface MicRecorder {
  /** Throws, with the reason, when the microphone cannot be opened. */
  start(options?: RecordStart): Promise<void>;
  /** A 16 kHz mono PCM16 WAV trimmed to the speech; null when too short or without speech (clip.ts). */
  stop(): Promise<Uint8Array | null>;
  cancel(): Promise<void>;
}

export const MAX_RECORD_MS = 5 * 60 * 1000;
export const MIN_RECORD_MS = 300;
