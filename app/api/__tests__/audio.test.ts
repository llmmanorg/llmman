/** @jest-environment node */

import { ApiClient, ApiError } from "../client";
import { multipartBody, synthesizeSpeech, transcribe } from "../audio";
import { fakeFetch, response } from "@/test/fakeFetch";

const URL = "http://10.0.0.5:17434";
const text = (b: Uint8Array) => new TextDecoder("latin1").decode(b);

describe("multipartBody", () => {
  it("writes the fields, then the file's bytes untouched, then the closing boundary", () => {
    const bytes = Uint8Array.from([0, 255, 13, 10, 45, 45, 7]);
    const body = multipartBody(
      { model: "m", language: "en" },
      { field: "file", name: 'a"b.wav', type: "audio/wav", bytes },
      "XX",
    );
    const s = text(body);
    expect(s).toContain('--XX\r\nContent-Disposition: form-data; name="model"\r\n\r\nm\r\n');
    expect(s).toContain('name="language"\r\n\r\nen\r\n');
    expect(s).toContain('name="file"; filename="a_b.wav"\r\nContent-Type: audio/wav\r\n\r\n');
    expect(s.endsWith("\r\n--XX--\r\n")).toBe(true);
    const at = s.indexOf("Content-Type: audio/wav\r\n\r\n") + "Content-Type: audio/wav\r\n\r\n".length;
    expect([...body.slice(at, at + bytes.length)]).toEqual([...bytes]);
  });
});

describe("transcribe", () => {
  const wav = new Uint8Array([82, 73, 70, 70]);

  it("posts the recording as multipart and returns the text", async () => {
    const { fetch, calls } = fakeFetch(() => response('{"text":" hello there "}'));
    const out = await transcribe(new ApiClient({ url: URL, key: "k" }, fetch), {
      model: "nvidia/nemotron",
      wav,
      language: "en",
    });
    expect(out).toBe("hello there");
    expect(calls[0]!.url).toBe(`${URL}/v1/audio/transcriptions`);
    expect(calls[0]!.init.method).toBe("POST");
    expect(calls[0]!.init.headers!["content-type"]).toMatch(/^multipart\/form-data; boundary=----llmman/);
    expect(calls[0]!.init.headers!.authorization).toBe("Bearer k");
    const body = text((calls[0]!.init as unknown as { body: Uint8Array }).body);
    expect(body).toContain('name="model"\r\n\r\nnvidia/nemotron');
    expect(body).toContain('name="response_format"\r\n\r\njson');
    expect(body).toContain('name="language"\r\n\r\nen');
  });

  it("leaves the language out when blank", async () => {
    const { fetch, calls } = fakeFetch(() => response('{"text":"x"}'));
    await transcribe(new ApiClient({ url: URL }, fetch), { model: "m", wav, language: " " });
    expect(text((calls[0]!.init as unknown as { body: Uint8Array }).body)).not.toContain('name="language"');
  });

  it("reads a plain-text answer", async () => {
    const { fetch } = fakeFetch(() => response("just words", { contentType: "text/plain" }));
    expect(await transcribe(new ApiClient({ url: URL }, fetch), { model: "m", wav })).toBe("just words");
  });

  it("explains a server error", async () => {
    const { fetch } = fakeFetch(() =>
      response('{"error":{"message":"the model takes no audio"}}', { status: 400 }),
    );
    await expect(transcribe(new ApiClient({ url: URL }, fetch), { model: "m", wav })).rejects.toMatchObject({
      name: "ApiError",
      status: 400,
      message: "the model takes no audio",
    });
  });

  it("rejects an answer with no text", async () => {
    const { fetch } = fakeFetch(() => response('{"nope":1}'));
    await expect(transcribe(new ApiClient({ url: URL }, fetch), { model: "m", wav })).rejects.toBeInstanceOf(
      ApiError,
    );
  });
});

describe("synthesizeSpeech", () => {
  it("asks for a wav and returns its bytes", async () => {
    const { fetch, calls } = fakeFetch(() => response("RIFFxxxx", { contentType: "audio/wav" }));
    const out = await synthesizeSpeech(new ApiClient({ url: URL }, fetch), {
      model: "tts",
      input: "Hello",
      voice: "alloy",
    });
    expect(out.mime).toBe("audio/wav");
    expect(text(out.bytes)).toBe("RIFFxxxx");
    expect(JSON.parse(calls[0]!.init.body as string)).toEqual({
      model: "tts",
      input: "Hello",
      response_format: "wav",
      voice: "alloy",
    });
  });
});
