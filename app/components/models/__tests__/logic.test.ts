import type { PullProgress } from "@/api/client";
import type { ModelCard, SearchHit, Variant } from "@/api/search";
import { fixture } from "@/test/fakeFetch";

import {
  applyPullEvent,
  cardTags,
  chosenVariant,
  counted,
  filterVariants,
  fitOf,
  fitSentence,
  formatContext,
  loadedSummary,
  formatBytes,
  formatCount,
  heldModel,
  holds,
  holdsRef,
  infoHashOf,
  initialVariant,
  isPulled,
  isReference,
  localOf,
  localRepos,
  localStorageSummary,
  ownerOf,
  formatTimeLeft,
  pullPercent,
  pullSpeed,
  readmeMarkdown,
  referenceOpensCard,
  registryOf,
  relativeTime,
  repoOf,
  shortName,
  sizeGroups,
  sizePrefix,
  sortBySize,
  startPull,
  storedTorrent,
  tagOf,
  variantLabel,
  type LocalModel,
} from "../logic";

const json = <T>(name: string): T => JSON.parse(fixture(name)) as T;
const ndjson = (name: string) =>
  fixture(name)
    .split("\n")
    .filter(Boolean)
    .flatMap((line) => {
      try {
        return [JSON.parse(line) as PullProgress];
      } catch {
        return []; // a truncated last line
      }
    });

const docker = json<ModelCard>("model-docker-qwen3.5.json");
const gguf = json<ModelCard>("model-hf-qwen3-coder-30b.json");
const memory = json<{ memory: number }>("node.json").memory;
const local: LocalModel[] = json<{ data: { id: string; status: { value: string } }[] }>(
  "v1-models.json",
).data.map((m) => ({ id: m.id, loaded: m.status.value === "loaded" }));

const variant = (tag: string, size: number, isDefault = false): Variant => ({
  name: `hf.co/o/r:${tag}`,
  tag,
  size,
  default: isDefault,
});

describe("names", () => {
  it("splits a ref into repo and tag", () => {
    expect(repoOf("docker.io/ai/qwen3.5:0.8b")).toBe("docker.io/ai/qwen3.5");
    expect(tagOf("docker.io/ai/qwen3.5:0.8b")).toBe("0.8b");
    // A port is not a tag.
    expect(repoOf("localhost:5000/team/model")).toBe("localhost:5000/team/model");
    expect(tagOf("localhost:5000/team/model")).toBe("localhost:5000/team/model");
  });

  it("knows the registries the daemon searches", () => {
    const names = json<{ models: SearchHit[] }>("search-popular.json").models.map((h) => h.name);
    expect(new Set(names.map(registryOf))).toEqual(new Set(["docker", "hf"]));
    expect(registryOf("ms://Qwen/Qwen3")).toBe("other");
    expect(ownerOf("hf.co/unsloth/Qwen3-GGUF")).toBe("unsloth");
    expect(shortName("hf.co/unsloth/Qwen3-GGUF")).toBe("Qwen3-GGUF");
  });

  it("names a magnet link by its display name, not by its trackers", () => {
    const link =
      "magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567&dn=Example+Model&tr=udp%3A%2F%2Ft.example%3A1%2Fannounce";
    expect(shortName(link)).toBe("Example Model");
    expect(tagOf(link)).toBe("Example Model");
    expect(shortName("magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567")).toBe("magnet link");
    expect(registryOf(link)).toBe("other");
    expect(shortName("torrent://0123456789abcdef0123456789abcdef01234567/Qwen3")).toBe("Qwen3");
  });

  it("keeps the drive of a Windows .torrent path out of its repo and tag", () => {
    for (const path of ["C:\\models\\qwen3.torrent", "C:/models/qwen3.torrent", "/models/Qwen3.TORRENT"]) {
      expect(repoOf(path)).toBe(path);
      expect(tagOf(path)).toBe(path);
      expect(ownerOf(path)).toBe("");
      expect(registryOf(path)).toBe("other");
    }
    expect(shortName("C:\\models\\qwen3.torrent")).toBe("qwen3.torrent");
    expect(shortName("C:/models/qwen3.torrent")).toBe("qwen3.torrent");
    // Two torrents on one drive are two models, not versions of the model "C".
    const local = [{ id: "C:\\models\\a.torrent" }, { id: "C:\\models\\b.torrent" }];
    expect(localRepos(local).map((r) => r.name)).toEqual(local.map((m) => m.id));
    expect(localOf("C", local)).toEqual([]);
    // A port is still not a tag, and a tag after a path still is.
    expect(repoOf("C:5000/m:v1")).toBe("C:5000/m");
  });

  it("tells a full reference from a search", () => {
    for (const ref of [
      "hf.co/unsloth/Qwen3-GGUF",
      "docker.io/ai/qwen3",
      "ms://Qwen/Qwen3",
      "ngc://nim/meta/muse-glimmer:NVFP4-1.2",
      "registry.lan:5000/m",
      "torrent://0123456789abcdef0123456789abcdef01234567/Qwen3",
      "https://models.example/qwen3.torrent",
      "/models/Checkpoint.TORRENT",
      "C:\\models\\qwen3.torrent",
      "C:/models/qwen3.torrent",
      "magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567&dn=Qwen3&tr=udp%3A%2F%2Ft.example%3A1%2Fannounce",
    ]) {
      expect(isReference(ref)).toBe(true);
    }
    for (const query of [
      "qwen",
      "/models/qwen3",
      "qwen3.torrent",
      "qwen3.5",
      "unsloth/Qwen3-GGUF",
      "ai/gemma3",
      "localhost:5000/m",
    ]) {
      expect(isReference(query)).toBe(false);
    }
  });
});

describe("the local store", () => {
  it("finds what this computer holds of a repo", () => {
    expect(isPulled("docker.io/ai/qwen3.5", local)).toBe(true);
    expect(isPulled("DOCKER.IO/AI/QWEN3.5", local)).toBe(true);
    expect(isPulled("docker.io/ai/qwen3", local)).toBe(false);
    expect(localOf("docker.io/ai/qwen3.5", local).map((m) => m.id)).toEqual([
      "docker.io/ai/qwen3.5:0.8b-safetensors",
      "docker.io/ai/qwen3.5:0.8b",
    ]);
  });

  it("holds a variant exactly, or a default as :latest", () => {
    const tag = docker.variants.find((v) => v.tag === "0.8b")!;
    expect(holds(tag, local)).toBe(true);
    expect(heldModel(tag, local)?.id).toBe("docker.io/ai/qwen3.5:0.8b");
    const latest = docker.variants.find((v) => v.default)!;
    expect(holds(latest, local)).toBe(false);
    expect(heldModel(latest, local)).toBeUndefined();
    expect(holds({ ...variant("Q4_K_M", 1, true) }, [{ id: "hf.co/o/r:latest" }])).toBe(true);
    expect(heldModel({ ...variant("Q4_K_M", 1, true) }, [{ id: "hf.co/o/r:latest" }])?.id).toBe(
      "hf.co/o/r:latest",
    );
    expect(
      heldModel(variant("Q4_K_M", 1, true), [{ id: "hf.co/o/r:latest" }, { id: "hf.co/o/r:Q4_K_M" }])?.id,
    ).toBe("hf.co/o/r:Q4_K_M");
    expect(holds({ ...variant("Q4_K_M", 1, false) }, [{ id: "hf.co/o/r:latest" }])).toBe(false);
    expect(heldModel({ ...variant("Q4_K_M", 1, false) }, [{ id: "hf.co/o/r:latest" }])).toBeUndefined();
  });

  it("summarises local model storage from the daemon's stored map", () => {
    const stored = {
      "docker.io/ai/qwen3.5:0.8b": 737_504_352,
      "docker.io/ai/qwen3.5:0.8b-safetensors": 0,
      "hf.co/bartowski/SmolLM2-135M-Instruct-GGUF:Q4_K_M": 105_454_432,
      "hf.co/unsloth/SmolLM2-135M-Instruct-GGUF:Q4_K_M": 88_000_000,
    };
    expect(localStorageSummary(stored)).toEqual({
      models: 4,
      repos: 3,
      bytes: 737_504_352 + 105_454_432 + 88_000_000,
      sized: 3,
    });
    expect(stored).not.toHaveProperty("hf.co/peer/OnlyThere:latest");
  });

  it("summarises loaded local models and dashes unreported values", () => {
    const GiB = 1024 ** 3;
    expect(
      loadedSummary([
        {
          name: "one",
          size: 8 * GiB,
          size_vram: 6 * GiB,
          context_length: 16384,
          processor: "llama-server (local), 75% GPU",
        },
        {
          name: "two",
          size: GiB,
          size_vram: GiB,
          context_length: 32768,
          processor: "llama-server (local), 100% GPU",
        },
      ]),
    ).toEqual({
      models: 2,
      memory: 9 * GiB,
      vram: 7 * GiB,
      contexts: [16384, 32768],
    });
    // Without the engine's `, N% GPU` suffix, size is only the stored size.
    expect(
      loadedSummary([{ name: "silent", size: 2 * GiB, size_vram: 0, processor: "vllm (local)" }]),
    ).toEqual({ models: 1, memory: null, vram: null, contexts: [] });
    // CPU only: the engine reported memory, and zero VRAM is a real value.
    expect(
      loadedSummary([
        {
          name: "cpu",
          size: 3 * GiB,
          size_vram: 0,
          context_length: 8192,
          processor: "llama-server (local), 0% GPU",
        },
      ]),
    ).toEqual({ models: 1, memory: 3 * GiB, vram: 0, contexts: [8192] });
    // A CPU-only row and a GPU row still sum both totals.
    expect(
      loadedSummary([
        { name: "cpu", size: 3 * GiB, size_vram: 0, processor: "llama-server (local), 0% GPU" },
        { name: "gpu", size: 6 * GiB, size_vram: 5 * GiB, processor: "llama-server (local), 83% GPU" },
      ]),
    ).toEqual({ models: 2, memory: 9 * GiB, vram: 5 * GiB, contexts: [] });
    // One silent engine makes the totals incomplete.
    expect(
      loadedSummary([
        { name: "known", size: 3 * GiB, size_vram: 2 * GiB, processor: "llama-server (local), 67% GPU" },
        { name: "silent", size: 2 * GiB, size_vram: 0, processor: "vllm (local)" },
      ]),
    ).toEqual({ models: 2, memory: null, vram: null, contexts: [] });
    expect(loadedSummary([])).toEqual({ models: 0, memory: null, vram: null, contexts: [] });
    expect(formatContext(16384)).toBe("16K");
    expect(formatContext(0)).toBe("—");
  });

  it("groups local models by repo", () => {
    const repos = localRepos(local);
    expect(repos.map((r) => [r.name, r.local.length])).toEqual([
      ["docker.io/ai/qwen3.5", 2],
      ["hf.co/bartowski/SmolLM2-135M-Instruct-GGUF", 1],
      ["hf.co/unsloth/SmolLM2-135M-Instruct-GGUF", 1],
    ]);
  });
});

describe("fit", () => {
  it("uses the web UI's thresholds", () => {
    expect(fitOf(60, 100)).toBe("ok");
    expect(fitOf(61, 100)).toBe("warn");
    expect(fitOf(90, 100)).toBe("warn");
    expect(fitOf(91, 100)).toBe("bad");
    expect(fitOf(0, 100)).toBeNull();
    expect(fitOf(50, 0)).toBeNull();
  });

  it("says it against this computer's memory", () => {
    const latest = docker.variants.find((v) => v.default)!;
    expect(fitSentence(latest, memory)).toBe(
      "Fits this computer (weights only): 21 GB, 64 GB of model memory (context and runtime need more).",
    );
    expect(fitSentence(variant("x", 0), memory)).toBe("Size unknown until pulled.");
    expect(fitSentence(variant("x", 5), 0)).toBe("");
  });
});

describe("variants", () => {
  it("sorts by size with unknown sizes last", () => {
    const sorted = sortBySize([variant("b", 0), variant("c", 30), variant("a", 10)]);
    expect(sorted.map((v) => v.tag)).toEqual(["a", "c", "b"]);
    const all = sortBySize(docker.variants);
    expect(all).toHaveLength(128);
    expect(all.every((v, i) => i === 0 || all[i - 1]!.size <= v.size)).toBe(true);
  });

  it("reads a tag's size prefix", () => {
    expect(sizePrefix("35b-a3b-int4")).toBe("35b");
    expect(sizePrefix("0.8b")).toBe("0.8b");
    expect(sizePrefix("135M-q4")).toBe("135m");
    expect(sizePrefix("Q4_K_M")).toBeNull();
    expect(sizePrefix("latest")).toBeNull();
    expect(sizePrefix("bf16")).toBeNull();
  });

  it("offers size chips only when there are two sizes", () => {
    expect(sizeGroups(docker.variants)).toEqual(["0.8b", "2b", "4b", "9b", "27b", "35b", "122b", "397b"]);
    expect(sizeGroups(gguf.variants)).toEqual([]);
    expect(sizeGroups([variant("135m-a", 1), variant("1b-a", 1)])).toEqual(["135m", "1b"]);
  });

  it("filters by chip and text", () => {
    const tags = (g: string | null, t: string) => filterVariants(docker.variants, g, t).map((v) => v.tag);
    expect(tags("27b", "q4").sort()).toEqual(["27b-iq4_XS", "27b-mtp-q4_K_M", "27b-q4_K_M", "27b-q4_K_XL"]);
    expect(tags(null, "  Q8_0 ")).toContain("27b-q8_0");
    expect(tags(null, "")).toHaveLength(128);
  });

  describe("the variant a card opens on", () => {
    // No default, sizes out of order: 20 and 50 fit 100 comfortably, 70 is tight, 80 too.
    const undecided = [variant("big", 80), variant("small", 20), variant("mid", 50), variant("tight", 70)];

    it("is the one picked earlier", () => {
      expect(initialVariant(gguf.variants, memory, gguf.variants[0]!.name)?.tag).toBe(gguf.variants[0]!.tag);
      expect(initialVariant(undecided, 100, "hf.co/o/r:big")?.tag).toBe("big");
    });

    it("else the registry's default", () => {
      expect(initialVariant(gguf.variants, memory)?.tag).toBe("Q4_K_M");
      expect(initialVariant(docker.variants, memory)?.tag).toBe("latest");
      expect(initialVariant(gguf.variants, memory, "a pick no longer listed")?.tag).toBe("Q4_K_M");
    });

    it("else the largest that fits comfortably", () => {
      expect(initialVariant(undecided, 100)?.tag).toBe("mid");
    });

    it("else the smallest", () => {
      expect(initialVariant(undecided, 10)?.tag).toBe("small"); // nothing fits
      expect(initialVariant(undecided, 0)?.tag).toBe("small"); // memory unknown
      expect(initialVariant([variant("unknown", 0), variant("small", 20)], 100)?.tag).toBe("small");
      expect(initialVariant([], 100)).toBeUndefined();
    });

    it("skips builds this computer cannot run", () => {
      const mlx = { ...variant("4b-mlx", 40, true), unsupported: true };
      expect(initialVariant([mlx, variant("4b", 30)], 100)?.tag).toBe("4b");
      expect(initialVariant([mlx], 100)?.tag).toBe("4b-mlx");
      // An explicit pick still wins.
      expect(initialVariant([mlx, variant("4b", 30)], 100, mlx.name)?.tag).toBe("4b-mlx");
    });
  });
});

describe("references typed in the search bar", () => {
  it("opens the card for registries the daemon searches, and asks for the rest", () => {
    expect(referenceOpensCard("hf.co/unsloth/Qwen3-GGUF:Q4_K_M")).toBe(true);
    expect(referenceOpensCard("docker.io/ai/qwen3:0.6b")).toBe(true);
    for (const ref of ["ms://Qwen/Qwen3", "s3://bucket/model", "ghcr.io/org/model:1", "ngc://nvidia/x"]) {
      expect(referenceOpensCard(ref)).toBe(false);
    }
  });

  it("knows a reference already pulled, by tag or by repo", () => {
    expect(holdsRef("hf.co/unsloth/SmolLM2-135M-Instruct-GGUF:Q4_K_M", local)).toBe(true);
    expect(holdsRef("HF.CO/UNSLOTH/SmolLM2-135M-Instruct-GGUF:q4_k_m", local)).toBe(true);
    expect(holdsRef("hf.co/unsloth/SmolLM2-135M-Instruct-GGUF:Q8_0", local)).toBe(false);
    expect(holdsRef("docker.io/ai/qwen3.5", local)).toBe(true); // tagless: any tag
    expect(holdsRef("docker.io/ai/qwen3", local)).toBe(false);
  });

  it("knows a magnet link or torrent reference already pulled, by its info hash", () => {
    const hash = "0123456789abcdef0123456789abcdef01234567";
    const base32 = "AERUKZ4JVPG66AJDIVTYTK6N54ASGRLH";
    const stored = [{ id: `torrent://${hash}/example-model` }, { id: "docker.io/ai/qwen3.5:0.8b" }];
    const magnet = (xt: string, rest = "") => `magnet:?xt=urn:btih:${xt}${rest}`;
    for (const typed of [
      magnet(hash),
      magnet(hash.toUpperCase(), "&dn=Another+Name"),
      magnet(base32, "&dn=example-model&tr=udp%3A%2F%2Ftracker.example%3A1%2Fannounce"),
      magnet(base32.toLowerCase()),
      `magnet:?dn=x&xt=urn%3Abtih%3A${hash}`,
      `MAGNET:?XT=URN:BTIH:${hash}`,
      `torrent://${hash}`,
      `torrent://${hash}/some-other-name`,
      `torrent://${base32}/x`,
    ]) {
      expect(infoHashOf(typed)).toBe(hash);
      expect(holdsRef(typed, stored)).toBe(true);
    }
    // another torrent, a hash in no form we know, a v2-only link, and no torrents stored
    for (const typed of [
      magnet("fedcba9876543210fedcba9876543210fedcba98"),
      magnet("0123456789abcdef"),
      `magnet:?xt=urn:btmh:1220${hash}${hash.slice(0, 24)}`,
      "magnet:?dn=example-model",
      "torrent://nothex/example-model",
    ]) {
      expect(holdsRef(typed, stored)).toBe(false);
    }
    expect(holdsRef(magnet(hash), [{ id: "docker.io/ai/qwen3.5:0.8b" }])).toBe(false);
    expect(storedTorrent(magnet(hash, "&dn=Another+Name"), stored)).toBe(stored[0]);
    expect(storedTorrent(magnet("fedcba9876543210fedcba9876543210fedcba98"), stored)).toBeNull();
    expect(storedTorrent("docker.io/ai/qwen3.5", stored)).toBeNull();
    expect(infoHashOf("docker.io/ai/qwen3.5")).toBeNull();
    // the same torrent stored under a bare hash
    expect(holdsRef(magnet(hash), [{ id: `torrent://${hash}` }])).toBe(true);
  });

  it("knows a .torrent URL already pulled under its credential-free name", () => {
    const stored = [{ id: "https://models.example/m/model.torrent" }];
    for (const typed of [
      "https://models.example/m/model.torrent",
      "https://models.example/m/model.torrent?token=secret",
      "https://user:pass@models.example/m/model.torrent#frag",
    ]) {
      expect(holdsRef(typed, stored)).toBe(true);
      expect(storedTorrent(typed, stored)).toBe(stored[0]);
    }
    expect(holdsRef("https://models.example/m/other.torrent?token=secret", stored)).toBe(false);
    expect(storedTorrent("https://models.example/m/model.gguf?x=1", stored)).toBeNull();
  });

  it("shows a typed tag on the card, listed or not", () => {
    const listed = chosenVariant(
      gguf.variants,
      memory,
      "HF.CO/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:q8_0",
    );
    expect(listed?.tag).toBe("Q8_0");
    expect(listed?.size).toBeGreaterThan(0);
    const unlisted = chosenVariant(
      gguf.variants,
      memory,
      "hf.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q9_X",
    );
    expect(unlisted).toEqual({
      name: "hf.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q9_X",
      tag: "Q9_X",
      size: 0,
      default: false,
    });
    expect(fitSentence(unlisted!, memory)).toBe("Size unknown until pulled.");
    // A tagless pick is the repo itself: the usual choice.
    expect(chosenVariant(gguf.variants, memory, "hf.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF")?.tag).toBe(
      "Q4_K_M",
    );
    expect(chosenVariant(gguf.variants, memory, null)?.tag).toBe("Q4_K_M");
  });
});

describe("screen reader labels", () => {
  it("counts with the right noun", () => {
    expect(counted(1, "pull")).toBe("1 pull");
    expect(counted(0, "like")).toBe("0 likes");
    expect(counted(1415492, "pull")).toBe("1.4M pulls");
  });

  it("says a version's size and fit in words", () => {
    const latest = docker.variants.find((v) => v.default)!;
    expect(variantLabel(latest, local, memory)).toBe(
      "latest, default, 21 GB, Fits this computer (weights only)",
    );
    const held = docker.variants.find((v) => v.tag === "0.8b")!;
    expect(variantLabel(held, local, memory)).toBe(
      "0.8b, 703 MB, Fits this computer (weights only), on this computer",
    );
    expect(variantLabel(variant("x", 0), [], memory)).toBe("x, size unknown");
    expect(variantLabel(variant("big", 95), [], 100)).toBe(
      "big, 95 B, Too big for this computer (weights only)",
    );
  });
});

describe("card text", () => {
  it("drops the long registry tags and keeps 14", () => {
    expect(cardTags(["gguf", "base_model:x", "dataset:y", "license:mit"])).toEqual(["gguf", "license:mit"]);
    expect(cardTags(Array.from({ length: 20 }, (_, i) => `t${i}`))).toHaveLength(14);
    expect(cardTags(null)).toEqual([]);
  });

  it("reduces a README's HTML to Markdown", () => {
    const readme = [
      "---",
      "license: mit",
      "---",
      "<!-- hidden -->",
      '<div align="center"><img src="https://x/badge.svg"></div>',
      '<h2 class="t">Hello <b>there</b></h2>',
      'See <a href="docs/USAGE.md">the <i>usage</i></a> and [abs](https://e.com) and [rel](./a.md).',
      'Line<br/>break &amp; &lt;tag&gt; <a href="x"><img src="y"></a>',
      "```html",
      "<b>kept</b> &amp;",
      "```",
    ].join("\n");
    expect(readmeMarkdown(readme, "https://huggingface.co/o/r")).toBe(
      [
        "## Hello there",
        "",
        "See [the usage](https://huggingface.co/o/r/blob/main/docs/USAGE.md) and [abs](https://e.com) and [rel](https://huggingface.co/o/r/blob/main/a.md).",
        "Line",
        "break & <tag>",
        "```html",
        "<b>kept</b> &amp;",
        "```",
      ].join("\n"),
    );
    expect(readmeMarkdown("[rel](a.md)", "")).toBe("[rel](a.md)");
  });

  it("handles the fixtures' READMEs", () => {
    const md = readmeMarkdown(docker.readme ?? "", "");
    expect(md.length).toBeGreaterThan(1000);
    expect(md).not.toMatch(/<img/i);
  });

  it("drops front matter that follows blank lines", () => {
    const card = json<ModelCard>("model-hf-quantfactory-smollm2.json");
    expect(card.readme?.startsWith("\n---\n")).toBe(true);
    const md = readmeMarkdown(card.readme ?? "", card.page);
    expect(md).not.toMatch(/library_name:|license: apache/);
    expect(md.startsWith("[![QuantFactory Banner](")).toBe(true);
    // A rule later in a README is not front matter.
    expect(readmeMarkdown("Intro\n\n---\n\nmore\n\n---\n", "")).toBe("Intro\n\n---\n\nmore\n\n---");
  });

  describe("indentation left from HTML", () => {
    const qwen3 = json<ModelCard>("model-docker-qwen3.json");
    /** Lines outside fenced code. */
    const prose = (md: string) =>
      md.split(/^```[\s\S]*?^```.*$/m).flatMap((p, i) => (i % 2 ? [] : p.split("\n")));

    it("starts the qwen3 and qwen3.5 cards' paragraphs at the margin", () => {
      const md3 = readmeMarkdown(qwen3.readme ?? "", "");
      expect(md3).toMatch(/^See \[our collection\]\(https:\/\/huggingface\.co\/collections\/unsloth\//m);
      expect(md3).toMatch(/^Learn to run Qwen3 correctly - \[Read our Guide\]\(/m);
      expect(md3).toMatch(
        /^\[Unsloth Dynamic 2\.0\]\(https:\/\/docs\.unsloth\.ai\/basics\/unsloth-dynamic-v2\.0-gguf\) achieves/m,
      );
      const md35 = readmeMarkdown(docker.readme ?? "", "");
      expect(md35.startsWith("# To run Qwen3.5 locally - Read our Guide!\n\n[Unsloth Dynamic 2.0](")).toBe(
        true,
      );
      for (const md of [md3, md35]) {
        const lines = prose(md);
        // No blank-looking lines made of spaces, and only list items indented.
        expect(lines.filter((l) => /^[ \t]+$/.test(l))).toEqual([]);
        expect(lines.filter((l) => /^\s/.test(l) && !/^\s+([-*+]|\d+[.)])\s/.test(l))).toEqual([]);
      }
    });

    it("keeps Markdown's own indentation and fenced code as written", () => {
      const readme = [
        "- a list",
        "  - nested under it",
        "",
        "```html",
        "    <div>indented &amp; kept</div>",
        "```",
        "",
        "<div>",
        "    <p>",
        "      text in HTML",
        "    </p>",
        "</div>",
      ].join("\n");
      expect(readmeMarkdown(readme, "")).toBe(
        [
          "- a list",
          "  - nested under it",
          "",
          "```html",
          "    <div>indented &amp; kept</div>",
          "```",
          "",
          "text in HTML",
        ].join("\n"),
      );
    });
  });
});

describe("pull progress", () => {
  it("follows a recorded pull to success", () => {
    let state = startPull("hf.co/QuantFactory/SmolLM2-135M-Instruct-GGUF:Q2_K");
    const seen: (number | null)[] = [];
    for (const ev of ndjson("pull-hf-q2k.ndjson")) {
      state = applyPullEvent(state, ev);
      seen.push(pullPercent(state));
    }
    // "pulling manifest" and "pulling" carry no counts; then one total for the whole model.
    expect(seen.slice(0, 4)).toEqual([null, null, null, null]);
    const known = seen.filter((p): p is number => p !== null);
    expect(known.every((p, i) => i === 0 || known[i - 1]! <= p)).toBe(true);
    expect(known.at(-1)).toBe(100);
    expect([state.status, state.total, state.completed]).toEqual(["success", 88201792, 88201792]);
    expect(state.notices).toEqual([]);
  });

  it("keeps the daemon's notices", () => {
    const notice = "warning: cannot verify hf.co/o/r:Q2_K: no signature found";
    let state = applyPullEvent(startPull("r"), { status: "pulling", total: 10, completed: 10 });
    state = applyPullEvent(state, { notice });
    state = applyPullEvent(state, { status: "success" });
    expect(state.notices).toEqual([notice]);
    expect(state.status).toBe("success");
  });

  it("clamps completed to total and keeps counts across status-only lines", () => {
    let state = applyPullEvent(startPull("r"), { status: "pulling", total: 100, completed: 150 });
    expect(state.completed).toBe(100);
    state = applyPullEvent(state, { status: "verifying" });
    expect([state.status, state.total, state.completed]).toEqual(["verifying", 100, 100]);
  });

  it("leaves a stream cut mid-line unfinished", () => {
    const text = fixture("pull-hf-q2k.ndjson");
    const cut = text.slice(0, text.indexOf('"status":"success"') - 10);
    const state = cut
      .split("\n")
      .flatMap((line) => {
        try {
          return [JSON.parse(line) as PullProgress];
        } catch {
          return [];
        }
      })
      .reduce((state, ev) => applyPullEvent(state, ev), startPull("r"));
    expect(pullPercent(state)).toBe(100);
    expect(state.status).not.toBe("success");
  });

  it("measures steady progress over the recent 10-second window", () => {
    const MB = 1024 * 1024;
    const total = 1000 * MB;
    let state = applyPullEvent(startPull("r"), { status: "pulling", total, completed: 0 }, 0);
    // First 2 seconds are fast (100 MB/s); later progress settles at 40 MB/s.
    state = applyPullEvent(state, { status: "pulling", total, completed: 200 * MB }, 2000);
    for (let t = 4000; t <= 14000; t += 2000) {
      const completed = 200 * MB + ((t - 2000) / 1000) * 40 * MB;
      state = applyPullEvent(state, { status: "pulling", total, completed }, t);
    }
    expect(pullSpeed(state, 14000)).toBeCloseTo(40 * MB, 0);
    expect(state.samples[0]?.at).toBe(4000);
  });

  it("counts only bytes seen while watching on a resumed download", () => {
    const MB = 1024 * 1024;
    const total = 4700 * MB;
    let state = applyPullEvent(startPull("r"), { status: "pulling", total, completed: 2000 * MB }, 0);
    expect(pullSpeed(state, 0)).toBeNull();
    state = applyPullEvent(state, { status: "pulling", total, completed: 2038 * MB }, 1000);
    expect(pullSpeed(state, 1000)).toBeNull();
    state = applyPullEvent(state, { status: "pulling", total, completed: 2076 * MB }, 2000);
    expect(pullSpeed(state, 2000)).toBeCloseTo(38 * MB, 0);
  });

  it("does not count the jump from 0 to the bytes already on disk", () => {
    const MB = 1024 * 1024;
    const total = 4700 * MB;
    let state = startPull("r");
    for (const [at, mb] of [
      [0, 0],
      [500, 2000],
      [1500, 2010],
      [2500, 2020],
    ] as const) {
      state = applyPullEvent(state, { status: "pulling", total, completed: mb * MB }, at);
    }
    expect(pullSpeed(state, 2500)).toBeCloseTo(10 * MB, 0);
  });

  it("returns null with too few samples, on a stall, or when complete", () => {
    const MB = 1024 * 1024;
    const total = 500 * MB;
    let state = applyPullEvent(startPull("r"), { status: "pulling", total, completed: 10 * MB }, 0);
    expect(pullSpeed(state, 0)).toBeNull();
    state = applyPullEvent(state, { status: "pulling", total, completed: 50 * MB }, 1999);
    expect(pullSpeed(state, 1999)).toBeNull();
    state = applyPullEvent(state, { status: "pulling", total, completed: 90 * MB }, 2000);
    expect(pullSpeed(state, 2000)).toBeCloseTo(40 * MB, 0);
    // Stall with no new events.
    expect(pullSpeed(state, 7001)).toBeNull();
    // Stall with repeated unchanged byte counts.
    state = applyPullEvent(state, { status: "pulling", total, completed: 90 * MB }, 8000);
    expect(pullSpeed(state, 8000)).toBeNull();
    // Resuming after a stall waits for two seconds of fresh progress.
    state = applyPullEvent(state, { status: "pulling", total, completed: 110 * MB }, 9000);
    expect(pullSpeed(state, 9000)).toBeNull();
    state = applyPullEvent(state, { status: "pulling", total, completed: 130 * MB }, 10000);
    expect(pullSpeed(state, 10000)).toBeCloseTo(20 * MB, 0);
    // Complete download shows no speed.
    state = applyPullEvent(state, { status: "pulling", total, completed: total }, 11000);
    expect(pullSpeed(state, 11000)).toBeNull();
  });

  it("rounds remaining time", () => {
    expect(formatTimeLeft(45, 1)).toBe("less than a minute left");
    expect(formatTimeLeft(60, 1)).toBe("about 1 min left");
    expect(formatTimeLeft(5 * 60, 1)).toBe("about 5 min left");
    expect(formatTimeLeft(59 * 60 + 40, 1)).toBe("about 1 h left");
    expect(formatTimeLeft(80 * 60, 1)).toBe("about 1 h 20 min left");
    expect(formatTimeLeft(0, 100)).toBe("");
    expect(formatTimeLeft(100, 0)).toBe("");
  });
});

describe("formatting", () => {
  it("formats bytes like the web UI", () => {
    expect(formatBytes(0)).toBe("0 B");
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(88202080)).toBe("84 MB");
    expect(formatBytes(1769978895)).toBe("1.6 GB");
    expect(formatBytes(memory)).toBe("64 GB");
  });

  // Expected strings are what the web UI's Intl formatters print for the same values.
  const now = Date.parse("2026-10-07T12:00:00Z");
  const popular = json<{ models: SearchHit[] }>("search-popular.json").models;
  const row = (name: string) => popular.find((h) => h.name === name)!;

  it("formats the fixtures' counts as the web UI does", () => {
    expect([docker.pulls, docker.likes].map((n) => formatCount(n!))).toEqual(["639.5K", "10"]);
    expect([gguf.pulls, gguf.likes].map((n) => formatCount(n!))).toEqual(["6.9M", "1.1K"]);
    expect(formatCount(row("docker.io/ai/gemma4").pulls!)).toBe("1.4M");
    expect(formatCount(row("docker.io/ai/gemma3").pulls!)).toBe("1M");
    expect(formatCount(row("docker.io/ai/qwen3").pulls!)).toBe("842.1K");
    expect(formatCount(row("hf.co/prism-ml/Ternary-Bonsai-2-27B-gguf").likes!)).toBe("2.5K");
  });

  it("formats counts at the unit edges as the web UI does", () => {
    expect(formatCount(0)).toBe("0");
    expect(formatCount(999)).toBe("999");
    expect(formatCount(1000)).toBe("1K");
    expect(formatCount(1049)).toBe("1K");
    expect(formatCount(1050)).toBe("1.1K");
    expect(formatCount(999400)).toBe("999.4K");
    expect(formatCount(999960)).toBe("1M");
    expect(formatCount(2.5e12)).toBe("2.5T");
  });

  it("dates the fixtures as the web UI does", () => {
    expect(relativeTime(docker.updated!, now)).toBe("last month");
    expect(relativeTime(gguf.updated!, now)).toBe("8 months ago");
    expect(relativeTime(row("docker.io/ai/gemma3").updated!, now)).toBe("2 months ago");
    expect(relativeTime(row("hf.co/prism-ml/Ternary-Bonsai-2-27B-gguf").updated!, now)).toBe("12 days ago");
  });

  it("says how long ago at the unit edges", () => {
    const ago = (days: number) => relativeTime(new Date(now - days * 86_400_000).toISOString(), now);
    expect(ago(0)).toBe("today");
    expect(ago(1)).toBe("yesterday");
    expect(ago(4)).toBe("4 days ago");
    expect(ago(-1)).toBe("tomorrow");
    expect(ago(35)).toBe("last month");
    expect(ago(100)).toBe("3 months ago");
    expect(ago(400)).toBe("last year");
    expect(ago(1000)).toBe("3 years ago");
    expect(relativeTime("not a date", now)).toBe("");
  });
});
