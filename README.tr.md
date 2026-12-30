<p align="center">
  <img src="https://avatars.githubusercontent.com/u/316802122?s=400&v=4" alt="llmman" width="180">
</p>

<h1 align="center">llmman</h1>

<p align="center"><a href="README.md">English</a> · <b>Türkçe</b></p>

> Bu sayfa, İngilizce [README](README.md)'nin baş kısmının çevirisidir. İkisi arasında fark varsa İngilizce sayfa geçerlidir. Bağlantı verilen sayfalar İngilizcedir.

<p align="center"><b>Her ajanı her modelle çalıştır.</b></p>

<p align="center">
Claude Code, Codex, OpenCode ve benzerleri; ister kendi bilgisayarında
çalışan bir modele, ister uzaktaki herhangi bir sağlayıcıya, tek komutla bağlanır.
</p>

```
llmman launch opencode --model muse-glimmer-1.5
```

Bu komut yerel bir çıkarım sunucusu başlatır, ekran kartın için test edilmiş `llama.cpp` sürümünü getirir (Linux'ta container olarak, diğer sistemlerde hazır derlenmiş program olarak), modeli yükler ve ona bağlı bir ajan çalıştırır.

<p align="center">
  <img src="https://github.com/llmmanorg/llmman/releases/download/docs-assets/launch-opencode-muse-glimmer-1.5-3302c994.gif" alt="llmman launch opencode --model muse-glimmer-1.5, yerel bir modelle küçük bir atari oyunu yapıyor" width="900">
</p>

Modeller OCI imajlarıdır; yani bir modeli taşımak için elinde zaten olanlardan başka bir araç gerekmez:

```
llmman transfer hf.co/unsloth/Qwen3.5-0.8B-GGUF docker.io/owner/model:latest
```

Bu komut modeli Hugging Face'ten doğrudan kendi registry'ne kopyalar; yerel deponda bir kopya kalmaz.

## Neden llmman?

- **Sağlayıcıdan bağımsız.** Aynı `launch`, `run` ve `list` komutları hem yerel bir modelle hem de uzaktaki herhangi bir sağlayıcıyla çalışır (`--provider baseten`, `--provider groq`, ...). Yerel de olsa uzakta da olsa tek uç nokta, tek ajan ayarı.
- **Registry'den bağımsız.** `llmman run qwen3.8` doğrudan Docker Hub'dan, `llmman run org/model` doğrudan Hugging Face'ten çeker ([kurallar](docs/commands.md#model-references)). Ya da bir modeli düz bir OCI artifact'i olarak paketleyip GHCR'a, quay'e, Harbor'a veya kendi barındırdığın bir aynaya gönderir, sonra oradan `llmman run` ile çalıştırırsın. Seçilmiş bir kitaplık yok, llmman hesabı yok, kapıda bekçi yok.
- **Her şey olduğu gibi.** Resmî `llama.cpp` sürümleri (ya da `PATH`'inde zaten bulunan `llama-server`), `vllm`, `sglang` ve `mlx-lm` olduğu gibi kullanılır ve değiştirilmemiş GGUF ve safetensors dosyalarını sunar. Beklenecek bir fork yok, içe aktarma adımı yok, özel bir dosya biçimi yok: depo, hepsinin okuyabildiği standart bir OCI Image Layout'tur.
- **Tek adımda aktarım.** `pull` komutunun anladığı herhangi bir kaynaktan herhangi bir OCI registry'sine, istersen imzalı olarak, yerel deponda kopya bırakmadan. İnternete kapalı ve uyum kurallarına bağlı ortamların ihtiyaç duyduğu yöntem budur.
- **Makinelerini birleştir.** Birkaç `llmman serve` servisi bir araya gelip bir [küme](README.md#aggregation) oluşturur: ötekilerin adını ver; herhangi birine gelen istek, modelin yüklü olduğu ya da ona en çok yer bulunan makinede çalışır. Bir dizüstü bilgisayar, bir iş istasyonu ve bir Spark tek bir uç nokta gibi görünür.

## Kurulum

**Linux, macOS:**

```
curl -fsSL https://llmmanorg.github.io/install.sh | sh
```

**Linux:** glibc 2.28 veya daha yenisi. `--runtime bin` daha yeni bir glibc ister ([docs/backends.md](docs/backends.md#llamacpp)); daha eski bir sistemde `--runtime docker` kullan. riscv64 programı (garantisiz, elden geldiğince desteklenir) glibc 2.35 ister.

**Windows (PowerShell):**

```
irm https://llmmanorg.github.io/install.ps1 | iex
```

**Homebrew:**

```sh
brew install llmmanorg/tap/llmman
```

**Scoop:**

```powershell
scoop bucket add llmman https://github.com/llmmanorg/scoop-bucket
scoop install llmman
```

`llmman serve` her oturum açılışında başlasın istiyorsan [Run in the background](packaging/scoop/README.md#run-in-the-background) bölümüne bak.

**Fedora / RPM:** `packaging/rpm/llmman.spec.in` (her sürümde işlenmiş hâli bulunur), llmman'i bir sürüm etiketinden ağ erişimi olmadan derler; [packaging/rpm/README.md](packaging/rpm/README.md) dosyasına bak.

**Masaüstü uygulaması** (web arayüzünü açan ve `llmman serve`'i çalışır tutan bir sistem tepsisi simgesi; [desktop/README.md](desktop/README.md) dosyasına bak):

- Linux: `brew install llmmanorg/tap/llmman-desktop`, sonra llmman'i uygulama menüsünden başlat.
- macOS (Apple Silicon): `brew install --cask llmmanorg/tap/llmman-desktop` ya da [llmman-desktop-aarch64-apple-darwin.dmg](https://github.com/llmmanorg/llmman/releases/latest/download/llmman-desktop-aarch64-apple-darwin.dmg) dosyasını aç (ilk seferinde sağ tıkla, Aç); llmman'i Launchpad'den başlat.
- Windows: [llmman-desktop.msixbundle](https://github.com/llmmanorg/llmman/releases/latest/download/llmman-desktop.msixbundle) dosyasını kur; llmman'i Başlat menüsünden başlat.

Hepsinin içinde `llmman` de gelir.

**Cargo:**

```sh
cargo binstall llmman   # prebuilt binary
cargo install llmman    # build from source; needs Go 1.27.3+ (and LLVM on Windows) as well as Rust
```

**Yükseltme:** yükseltme, çalışmakta olan servise dokunmaz. Servis, sen ya da bilgisayarın açılışı onu yeniden başlatana kadar eski sürümünde kalır; CLI her sürümle çalışır.

**Android** (telefondaki servis üzerinde çalışan web arayüzü, [docs/android.md](docs/android.md) dosyasına bak): [son sürümdeki](https://github.com/llmmanorg/llmman/releases/latest) `llmman-aarch64-linux-android.apk`.

**Container** (llama.cpp sunucu imajının içinde llmman, [docs/backends.md](docs/backends.md#in-a-container) dosyasına bak):

```sh
docker run -p 127.0.0.1:17434:17434 -e LLMMAN_API_KEYS=<key> -v llmman:/root/.local/share/llmman --entrypoint llmman ai/llmman serve
```

## Hızlı başlangıç

İşlerin çoğuna üç komut yeter:

```sh
llmman launch claude --model qwen3.8  # an agent on a local model
llmman run qwen3.8                    # just chat with a model
llmman serve                          # an Ollama/OpenAI/Anthropic-compatible endpoint
```

Desteklenen ajanları ve hangilerinin kurulu olduğunu görmek için `llmman launch` komutunu başka bir şey yazmadan çalıştır. Yerel bir model yerine bir sağlayıcıda çalışan model mi istiyorsun? Yukarıdaki her komut `--provider` alır; [Hosted providers](README.md#hosted-providers) bölümüne bak. İkisini birden, her istekte ayrı ayrı seçilecek şekilde mi istiyorsun? [Hybrid model pairs](README.md#hybrid-model-pairs) bölümüne bak.

### Görsel, video ve ses üret

Bir difüzyon modeli deposu da diğerleri gibi çalışır: `run`; transformer'ı, VAE'lerini, metin projeksiyonunu ve birlikte eğitildiği metin kodlayıcıyı çeker.

```sh
llmman run unsloth/LTX-2.3-GGUF "Draw a cat"                              # Image saved to: draw-a-cat-<timestamp>.png
llmman run unsloth/LTX-2.3-GGUF --video --seconds 2 "waves on a beach"   # an mp4 with an audio track (needs ffmpeg)
llmman run unsloth/LTX-2.3-GGUF --audio --seconds 3 "a cat purring"      # a 48 kHz stereo wav
```

İstem yazmazsan bir `>>> ` döngüsü açılır; burada ayarları `/set width|height|steps|seed|cfg|negative|seconds|media` ile değiştirirsin. Aynı model, `llmman serve` üzerinde `/v1/images/generations`, `/v1/videos` ve `/v1/audio/speech` isteklerine de yanıt verir.

Qwen-Image 2.1, Diffusers düzenindeki safetensors dosyalarından aynı şekilde çalışır. Onun GGUF'ları ve FLUX.2 [klein] görsel de düzenler: başvuru görsellerini `--image` ile verirsin (birkaç görsel için yinele).

```sh
llmman run qwen-image-2.1 "A manatee in a sunlit lagoon"               # an RGBA png
llmman run qwen-image-2.1-turbo:q8_0 --image manatee.png "Give the manatee a straw hat"
```

Diffusers düzenindeki diğer depoları (kökünde bir `model_index.json` olanları) [vLLM-Omni](https://github.com/vllm-project/vllm-omni) sunar (`vllm serve --omni`; `vllm-omni` paketini `vllm`'in yanına kur ya da `vllm/vllm-omni` imajı için `--runtime docker` kullan). [docs/backends.md](docs/backends.md#vllm-omni-diffusers-pipelines) dosyasına bak.

### Metin ve görseller hakkındaki soruları yanıtla

Bir karar modeli (Clef, Clef Flash) sohbet etmez: bir metin ya da görsel hakkındaki belirli türde soruları, her yanıtın olasılığıyla birlikte yanıtlar. `--ask` bir sorudur; ardından `--choice` etiketleri ya da bir `--level` ölçeği gelmezse evet/hayır sorusu sayılır. Metin, modelden sonra yazdıkların ya da stdin'dir:

```sh
llmman run clef-flash --ask "Is a refund being requested?" < ticket.txt
llmman run clef-flash --ask "Which team?" --choice billing="Payments" --choice technical < ticket.txt
llmman run clef-flash --ask "How urgent?" --level Routine --level Soon --level Immediate < ticket.txt
llmman run clef-flash --ask "Is this a receipt?" ./receipt.png
```

`--format json` yanıtın tamamını, `--verbose` ise maliyetini yazdırır. `--ask` olmadan bir `> ` döngüsü açılır: ilk mesajın metindir, ondan sonraki her satır da bir evet/hayır sorusudur. `/v1/systemone` üzerinden sunulur; [docs/api.md](docs/api.md) dosyasına bak.

---

Geri kalan her şey için [İngilizce README](README.md)'ye ve [`docs/`](docs/) klasörüne bak.
