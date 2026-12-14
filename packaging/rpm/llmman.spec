# Builds llmman from the release tag, offline: Source1 holds every crate
# (vendor/) and Go module (go-shim/vendor/) the build needs. It and the
# bundled() Provides below both come from packaging/rpm/vendor.sh; redo both
# on every version bump (packaging/rpm/README.md).

Name:           llmman
Version:        0.1.809
Release:        %autorelease
Summary:        Run any agent on any model, models stored as OCI images

# llmman itself: Apache-2.0. The rest are the licenses of the bundled
# crates and Go modules (a dual-licensed crate counts under the license the
# build elects) and of the web UI's JavaScript (MIT, BSD-3-Clause; see
# webui/THIRD-PARTY-NOTICES.txt). Crates: keep in step with the output of
# %%{cargo_license_summary}, which %%build prints. Go modules: read from the
# LICENSE files in go-shim/vendor/, which %%build collects in LICENSE.golang.
License:        Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause AND CDLA-Permissive-2.0 AND ISC AND MIT AND MPL-2.0 AND Unicode-3.0 AND Unlicense AND Zlib
URL:            https://github.com/llmmanorg/llmman
Source0:        %{url}/archive/refs/tags/v%{version}.tar.gz#/%{name}-%{version}.tar.gz
# Made by packaging/rpm/vendor.sh from the tag; published as a release asset.
Source1:        %{url}/releases/download/v%{version}/%{name}-%{version}-vendor.tar.zst
# The web UI's mark. build.rs would download it (pinned by sha256) and
# refuses any other file; LLMMAN_WEBUI_MARK hands it this copy.
Source2:        %{url}/releases/download/docs-assets/llmman-mark.png

# The platforms llmman publishes Linux builds for. build.rs knows more, but
# upstream builds and tests no others.
ExclusiveArch:  x86_64 aarch64

BuildRequires:  cargo-rpm-macros >= 24
BuildRequires:  cargo
BuildRequires:  rust
# go-shim/go.mod requires Go 1.27.3 or newer.
BuildRequires:  golang >= 1.27.3
# cgo (the Go shim) and the crates with C sources (ring, aws-lc-sys, zstd-sys).
BuildRequires:  gcc
BuildRequires:  gcc-c++
BuildRequires:  make
BuildRequires:  cmake
# Source1 is a zstd-compressed tarball.
BuildRequires:  zstd
# %%check: some library tests run git (worktrees).
BuildRequires:  git-core

# Bundled Rust crates (Cargo.lock) and Go modules (go-shim/vendor/modules.txt).
Provides:       bundled(crate(adler2)) = 2.0.1
Provides:       bundled(crate(ahash)) = 0.8.12
Provides:       bundled(crate(aho-corasick)) = 1.1.5
Provides:       bundled(crate(allocator-api2)) = 0.2.21
Provides:       bundled(crate(android_system_properties)) = 0.1.5
Provides:       bundled(crate(anstream)) = 1.0.0
Provides:       bundled(crate(anstyle)) = 1.0.14
Provides:       bundled(crate(anstyle-parse)) = 1.0.0
Provides:       bundled(crate(anstyle-query)) = 1.1.5
Provides:       bundled(crate(anstyle-wincon)) = 3.0.11
Provides:       bundled(crate(anyhow)) = 1.0.105
Provides:       bundled(crate(approx)) = 0.5.1
Provides:       bundled(crate(arc-swap)) = 1.9.2
Provides:       bundled(crate(arrayvec)) = 0.7.8
Provides:       bundled(crate(asn1-rs)) = 0.7.2
Provides:       bundled(crate(asn1-rs-derive)) = 0.6.0
Provides:       bundled(crate(asn1-rs-impl)) = 0.2.0
Provides:       bundled(crate(async-trait)) = 0.1.89
Provides:       bundled(crate(atomic-waker)) = 1.1.2
Provides:       bundled(crate(autocfg)) = 1.5.0
Provides:       bundled(crate(aws-config)) = 1.11.0
Provides:       bundled(crate(aws-credential-types)) = 1.3.0
Provides:       bundled(crate(aws-lc-rs)) = 1.18.0
Provides:       bundled(crate(aws-lc-sys)) = 0.44.0
Provides:       bundled(crate(aws-runtime)) = 1.9.1
Provides:       bundled(crate(aws-sdk-s3)) = 1.144.0
Provides:       bundled(crate(aws-sdk-sso)) = 1.108.0
Provides:       bundled(crate(aws-sdk-ssooidc)) = 1.110.0
Provides:       bundled(crate(aws-sdk-sts)) = 1.113.0
Provides:       bundled(crate(aws-sigv4)) = 1.5.1
Provides:       bundled(crate(aws-smithy-async)) = 1.3.0
Provides:       bundled(crate(aws-smithy-checksums)) = 0.65.0
Provides:       bundled(crate(aws-smithy-eventstream)) = 0.61.2
Provides:       bundled(crate(aws-smithy-http)) = 0.64.0
Provides:       bundled(crate(aws-smithy-http-client)) = 1.4.0
Provides:       bundled(crate(aws-smithy-json)) = 0.63.0
Provides:       bundled(crate(aws-smithy-observability)) = 0.3.0
Provides:       bundled(crate(aws-smithy-query)) = 0.62.0
Provides:       bundled(crate(aws-smithy-runtime)) = 1.14.0
Provides:       bundled(crate(aws-smithy-runtime-api)) = 1.15.0
Provides:       bundled(crate(aws-smithy-runtime-api-macros)) = 1.1.0
Provides:       bundled(crate(aws-smithy-schema)) = 0.2.0
Provides:       bundled(crate(aws-smithy-types)) = 1.6.2
Provides:       bundled(crate(aws-smithy-xml)) = 0.62.0
Provides:       bundled(crate(aws-types)) = 1.5.0
Provides:       bundled(crate(axum)) = 0.7.9
Provides:       bundled(crate(axum)) = 0.8.9
Provides:       bundled(crate(axum-core)) = 0.4.5
Provides:       bundled(crate(axum-core)) = 0.5.6
Provides:       bundled(crate(axum-server)) = 0.7.3
Provides:       bundled(crate(bandwidth)) = 0.3.0
Provides:       bundled(crate(base64)) = 0.13.1
Provides:       bundled(crate(base64)) = 0.22.1
Provides:       bundled(crate(base64)) = 0.23.1
Provides:       bundled(crate(base64-simd)) = 0.8.0
Provides:       bundled(crate(bit-set)) = 0.8.0
Provides:       bundled(crate(bit-vec)) = 0.8.0
Provides:       bundled(crate(bit-vec)) = 0.9.1
Provides:       bundled(crate(bitflags)) = 1.3.2
Provides:       bundled(crate(bitflags)) = 2.11.1
Provides:       bundled(crate(blake3)) = 1.8.7
Provides:       bundled(crate(block-buffer)) = 0.10.4
Provides:       bundled(crate(block-buffer)) = 0.12.1
Provides:       bundled(crate(bstr)) = 1.13.1
Provides:       bundled(crate(bumpalo)) = 3.20.2
Provides:       bundled(crate(bytemuck)) = 1.25.2
Provides:       bundled(crate(byteorder)) = 1.5.0
Provides:       bundled(crate(byteorder-lite)) = 0.1.0
Provides:       bundled(crate(bytes)) = 1.11.1
Provides:       bundled(crate(bytes-utils)) = 0.1.4
Provides:       bundled(crate(castaway)) = 0.2.4
Provides:       bundled(crate(cc)) = 1.2.61
Provides:       bundled(crate(cfg-if)) = 0.1.10
Provides:       bundled(crate(cfg-if)) = 1.0.4
Provides:       bundled(crate(cfg_aliases)) = 0.1.1
Provides:       bundled(crate(cfg_aliases)) = 0.2.1
Provides:       bundled(crate(chacha20)) = 0.10.2
Provides:       bundled(crate(chrono)) = 0.4.44
Provides:       bundled(crate(clap)) = 4.6.1
Provides:       bundled(crate(clap_builder)) = 4.6.0
Provides:       bundled(crate(clap_derive)) = 4.6.1
Provides:       bundled(crate(clap_lex)) = 1.1.0
Provides:       bundled(crate(cmake)) = 0.1.58
Provides:       bundled(crate(cmov)) = 0.5.4
Provides:       bundled(crate(colorchoice)) = 1.0.5
Provides:       bundled(crate(colored)) = 3.1.1
Provides:       bundled(crate(combine)) = 4.6.8
Provides:       bundled(crate(compact_str)) = 0.9.1
Provides:       bundled(crate(console)) = 0.16.4
Provides:       bundled(crate(const-oid)) = 0.10.2
Provides:       bundled(crate(const-str)) = 1.1.0
Provides:       bundled(crate(const_panic)) = 0.2.17
Provides:       bundled(crate(constant_time_eq)) = 0.4.2
Provides:       bundled(crate(core-foundation)) = 0.10.1
Provides:       bundled(crate(core-foundation)) = 0.9.4
Provides:       bundled(crate(core-foundation-sys)) = 0.8.7
Provides:       bundled(crate(countio)) = 0.3.0
Provides:       bundled(crate(cpufeatures)) = 0.2.17
Provides:       bundled(crate(cpufeatures)) = 0.3.0
Provides:       bundled(crate(crc-fast)) = 1.10.0
Provides:       bundled(crate(crc32fast)) = 1.5.0
Provides:       bundled(crate(crossbeam-channel)) = 0.5.16
Provides:       bundled(crate(crossbeam-deque)) = 0.8.8
Provides:       bundled(crate(crossbeam-epoch)) = 0.9.21
Provides:       bundled(crate(crossbeam-utils)) = 0.8.22
Provides:       bundled(crate(crypto-common)) = 0.1.7
Provides:       bundled(crate(crypto-common)) = 0.2.2
Provides:       bundled(crate(ctutils)) = 0.4.9
Provides:       bundled(crate(daachorse)) = 3.0.3
Provides:       bundled(crate(darling)) = 0.20.11
Provides:       bundled(crate(darling_core)) = 0.20.11
Provides:       bundled(crate(darling_macro)) = 0.20.11
Provides:       bundled(crate(dary_heap)) = 0.3.9
Provides:       bundled(crate(data-encoding)) = 2.11.1
Provides:       bundled(crate(der-parser)) = 10.0.0
Provides:       bundled(crate(deranged)) = 0.5.8
Provides:       bundled(crate(derive_builder)) = 0.20.2
Provides:       bundled(crate(derive_builder_core)) = 0.20.2
Provides:       bundled(crate(derive_builder_macro)) = 0.20.2
Provides:       bundled(crate(digest)) = 0.10.7
Provides:       bundled(crate(digest)) = 0.11.3
Provides:       bundled(crate(dirs)) = 6.0.0
Provides:       bundled(crate(dirs)) = 7.0.0
Provides:       bundled(crate(dirs-sys)) = 0.5.0
Provides:       bundled(crate(dispatch2)) = 0.3.1
Provides:       bundled(crate(displaydoc)) = 0.2.5
Provides:       bundled(crate(downcast-rs)) = 1.2.1
Provides:       bundled(crate(dunce)) = 1.0.5
Provides:       bundled(crate(either)) = 1.18.0
Provides:       bundled(crate(encode_unicode)) = 1.0.0
Provides:       bundled(crate(encoding_rs)) = 0.8.35
Provides:       bundled(crate(equivalent)) = 1.0.2
Provides:       bundled(crate(errno)) = 0.3.14
Provides:       bundled(crate(esaxx-rs)) = 0.1.10
Provides:       bundled(crate(fancy-regex)) = 0.17.0
Provides:       bundled(crate(fastrand)) = 2.5.0
Provides:       bundled(crate(fdeflate)) = 0.3.7
Provides:       bundled(crate(filedescriptor)) = 0.8.3
Provides:       bundled(crate(filetime)) = 0.2.27
Provides:       bundled(crate(find-msvc-tools)) = 0.1.9
Provides:       bundled(crate(flate2)) = 1.1.9
Provides:       bundled(crate(fnv)) = 1.0.7
Provides:       bundled(crate(foldhash)) = 0.1.5
Provides:       bundled(crate(foldhash)) = 0.2.0
Provides:       bundled(crate(form_urlencoded)) = 1.2.3
Provides:       bundled(crate(fs-err)) = 3.3.1
Provides:       bundled(crate(fs_extra)) = 1.3.0
Provides:       bundled(crate(futures)) = 0.3.32
Provides:       bundled(crate(futures-channel)) = 0.3.32
Provides:       bundled(crate(futures-core)) = 0.3.32
Provides:       bundled(crate(futures-executor)) = 0.3.32
Provides:       bundled(crate(futures-io)) = 0.3.32
Provides:       bundled(crate(futures-macro)) = 0.3.32
Provides:       bundled(crate(futures-sink)) = 0.3.32
Provides:       bundled(crate(futures-task)) = 0.3.32
Provides:       bundled(crate(futures-util)) = 0.3.32
Provides:       bundled(crate(gearhash)) = 0.1.3
Provides:       bundled(crate(generic-array)) = 0.14.7
Provides:       bundled(crate(getrandom)) = 0.2.17
Provides:       bundled(crate(getrandom)) = 0.3.4
Provides:       bundled(crate(getrandom)) = 0.4.2
Provides:       bundled(crate(git-version)) = 0.3.9
Provides:       bundled(crate(git-version-macro)) = 0.3.9
Provides:       bundled(crate(h2)) = 0.4.21
Provides:       bundled(crate(hashbrown)) = 0.15.5
Provides:       bundled(crate(hashbrown)) = 0.17.0
Provides:       bundled(crate(heapify)) = 0.2.0
Provides:       bundled(crate(heck)) = 0.5.0
Provides:       bundled(crate(hex)) = 0.4.3
Provides:       bundled(crate(hf-xet)) = 1.8.1
Provides:       bundled(crate(hmac)) = 0.13.0
Provides:       bundled(crate(http)) = 0.2.12
Provides:       bundled(crate(http)) = 1.4.0
Provides:       bundled(crate(http-body)) = 0.4.6
Provides:       bundled(crate(http-body)) = 1.0.1
Provides:       bundled(crate(http-body-util)) = 0.1.3
Provides:       bundled(crate(httparse)) = 1.10.1
Provides:       bundled(crate(httpdate)) = 1.0.3
Provides:       bundled(crate(human-bandwidth)) = 0.1.4
Provides:       bundled(crate(humantime)) = 2.4.0
Provides:       bundled(crate(hybrid-array)) = 0.4.14
Provides:       bundled(crate(hyper)) = 1.13.0
Provides:       bundled(crate(hyper-rustls)) = 0.27.9
Provides:       bundled(crate(hyper-util)) = 0.1.20
Provides:       bundled(crate(iana-time-zone)) = 0.1.65
Provides:       bundled(crate(iana-time-zone-haiku)) = 0.1.2
Provides:       bundled(crate(icu_collections)) = 2.2.0
Provides:       bundled(crate(icu_locale_core)) = 2.2.0
Provides:       bundled(crate(icu_normalizer)) = 2.2.0
Provides:       bundled(crate(icu_normalizer_data)) = 2.2.0
Provides:       bundled(crate(icu_properties)) = 2.2.0
Provides:       bundled(crate(icu_properties_data)) = 2.2.0
Provides:       bundled(crate(icu_provider)) = 2.2.0
Provides:       bundled(crate(id-arena)) = 2.3.0
Provides:       bundled(crate(ident_case)) = 1.0.1
Provides:       bundled(crate(idna)) = 1.1.0
Provides:       bundled(crate(idna_adapter)) = 1.2.2
Provides:       bundled(crate(image)) = 0.25.10
Provides:       bundled(crate(indexmap)) = 2.14.0
Provides:       bundled(crate(indicatif)) = 0.18.6
Provides:       bundled(crate(ipnet)) = 2.12.0
Provides:       bundled(crate(iri-string)) = 0.7.12
Provides:       bundled(crate(is_terminal_polyfill)) = 1.70.2
Provides:       bundled(crate(itertools)) = 0.14.0
Provides:       bundled(crate(itoa)) = 1.0.18
Provides:       bundled(crate(jni)) = 0.22.4
Provides:       bundled(crate(jni-macros)) = 0.22.4
Provides:       bundled(crate(jni-sys)) = 0.4.1
Provides:       bundled(crate(jni-sys-macros)) = 0.4.1
Provides:       bundled(crate(jobserver)) = 0.1.35
Provides:       bundled(crate(js-sys)) = 0.3.97
Provides:       bundled(crate(konst)) = 0.4.3
Provides:       bundled(crate(konst_proc_macros)) = 0.4.1
Provides:       bundled(crate(lazy_static)) = 1.5.0
Provides:       bundled(crate(leb128fmt)) = 0.1.0
Provides:       bundled(crate(libc)) = 0.2.186
Provides:       bundled(crate(libloading)) = 0.9.1
Provides:       bundled(crate(libredox)) = 0.1.20
Provides:       bundled(crate(libyaml-rs)) = 0.3.0
Provides:       bundled(crate(linux-raw-sys)) = 0.12.1
Provides:       bundled(crate(litemap)) = 0.8.2
Provides:       bundled(crate(lock_api)) = 0.4.14
Provides:       bundled(crate(log)) = 0.4.29
Provides:       bundled(crate(lru)) = 0.18.3
Provides:       bundled(crate(lru-slab)) = 0.1.2
Provides:       bundled(crate(lz4_flex)) = 0.13.1
Provides:       bundled(crate(macro_rules_attribute)) = 0.2.3
Provides:       bundled(crate(macro_rules_attribute-proc_macro)) = 0.2.3
Provides:       bundled(crate(matchers)) = 0.2.0
Provides:       bundled(crate(matchit)) = 0.7.3
Provides:       bundled(crate(matchit)) = 0.8.4
Provides:       bundled(crate(md-5)) = 0.11.0
Provides:       bundled(crate(memchr)) = 2.8.0
Provides:       bundled(crate(mime)) = 0.3.17
Provides:       bundled(crate(minimal-lexical)) = 0.2.1
Provides:       bundled(crate(miniz_oxide)) = 0.8.9
Provides:       bundled(crate(mio)) = 1.2.0
Provides:       bundled(crate(monostate)) = 0.1.18
Provides:       bundled(crate(monostate-impl)) = 0.1.18
Provides:       bundled(crate(more-asserts)) = 0.3.1
Provides:       bundled(crate(moxcms)) = 0.8.1
Provides:       bundled(crate(multer)) = 3.1.0
Provides:       bundled(crate(nix)) = 0.28.0
Provides:       bundled(crate(nix)) = 0.31.3
Provides:       bundled(crate(nom)) = 7.1.3
Provides:       bundled(crate(ntapi)) = 0.4.3
Provides:       bundled(crate(nu-ansi-term)) = 0.50.3
Provides:       bundled(crate(num-bigint)) = 0.4.8
Provides:       bundled(crate(num-conv)) = 0.2.2
Provides:       bundled(crate(num-integer)) = 0.1.47
Provides:       bundled(crate(num-traits)) = 0.2.19
Provides:       bundled(crate(objc2)) = 0.6.5
Provides:       bundled(crate(objc2-core-foundation)) = 0.3.2
Provides:       bundled(crate(objc2-encode)) = 4.1.0
Provides:       bundled(crate(objc2-foundation)) = 0.3.2
Provides:       bundled(crate(objc2-io-kit)) = 0.3.2
Provides:       bundled(crate(objc2-open-directory)) = 0.3.2
Provides:       bundled(crate(objc2-system-configuration)) = 0.3.2
Provides:       bundled(crate(oid-registry)) = 0.8.1
Provides:       bundled(crate(once_cell)) = 1.21.4
Provides:       bundled(crate(once_cell_polyfill)) = 1.70.2
Provides:       bundled(crate(oneshot)) = 0.1.13
Provides:       bundled(crate(openssl-probe)) = 0.2.1
Provides:       bundled(crate(option-ext)) = 0.2.0
Provides:       bundled(crate(os_str_bytes)) = 6.6.1
Provides:       bundled(crate(outref)) = 0.5.2
Provides:       bundled(crate(parking_lot)) = 0.12.5
Provides:       bundled(crate(parking_lot_core)) = 0.9.12
Provides:       bundled(crate(paste)) = 1.0.15
Provides:       bundled(crate(pastey)) = 0.2.3
Provides:       bundled(crate(pem)) = 4.0.0
Provides:       bundled(crate(percent-encoding)) = 2.3.2
Provides:       bundled(crate(pin-project)) = 1.1.13
Provides:       bundled(crate(pin-project-internal)) = 1.1.13
Provides:       bundled(crate(pin-project-lite)) = 0.2.19
Provides:       bundled(crate(pin-utils)) = 0.1.0
Provides:       bundled(crate(pkg-config)) = 0.3.34
Provides:       bundled(crate(plain)) = 0.2.3
Provides:       bundled(crate(png)) = 0.18.1
Provides:       bundled(crate(portable-atomic)) = 1.14.0
Provides:       bundled(crate(portable-pty)) = 0.9.0
Provides:       bundled(crate(potential_utf)) = 0.1.5
Provides:       bundled(crate(powerfmt)) = 0.2.0
Provides:       bundled(crate(ppv-lite86)) = 0.2.21
Provides:       bundled(crate(prettyplease)) = 0.2.37
Provides:       bundled(crate(proc-macro2)) = 1.0.106
Provides:       bundled(crate(pxfm)) = 0.1.30
Provides:       bundled(crate(qrcode)) = 0.14.1
Provides:       bundled(crate(quinn)) = 0.11.11
Provides:       bundled(crate(quinn-proto)) = 0.11.16
Provides:       bundled(crate(quinn-udp)) = 0.5.15
Provides:       bundled(crate(quote)) = 1.0.45
Provides:       bundled(crate(r-efi)) = 5.3.0
Provides:       bundled(crate(r-efi)) = 6.0.0
Provides:       bundled(crate(rand)) = 0.10.2
Provides:       bundled(crate(rand)) = 0.8.8
Provides:       bundled(crate(rand)) = 0.9.5
Provides:       bundled(crate(rand_chacha)) = 0.3.1
Provides:       bundled(crate(rand_chacha)) = 0.9.0
Provides:       bundled(crate(rand_core)) = 0.10.1
Provides:       bundled(crate(rand_core)) = 0.6.4
Provides:       bundled(crate(rand_core)) = 0.9.5
Provides:       bundled(crate(rand_pcg)) = 0.10.2
Provides:       bundled(crate(rayon)) = 1.12.0
Provides:       bundled(crate(rayon-cond)) = 0.4.0
Provides:       bundled(crate(rayon-core)) = 1.13.0
Provides:       bundled(crate(rcgen)) = 0.14.10
Provides:       bundled(crate(redb)) = 3.1.3
Provides:       bundled(crate(redox_syscall)) = 0.5.18
Provides:       bundled(crate(redox_syscall)) = 0.9.3
Provides:       bundled(crate(redox_users)) = 0.5.2
Provides:       bundled(crate(regex)) = 1.13.1
Provides:       bundled(crate(regex-automata)) = 0.4.18
Provides:       bundled(crate(regex-lite)) = 0.1.9
Provides:       bundled(crate(regex-syntax)) = 0.8.11
Provides:       bundled(crate(reqwest)) = 0.12.28
Provides:       bundled(crate(reqwest)) = 0.13.4
Provides:       bundled(crate(reqwest-middleware)) = 0.5.2
Provides:       bundled(crate(ring)) = 0.17.14
Provides:       bundled(crate(rustc-hash)) = 2.1.3
Provides:       bundled(crate(rustc_version)) = 0.4.1
Provides:       bundled(crate(rusticata-macros)) = 4.1.0
Provides:       bundled(crate(rustix)) = 1.1.4
Provides:       bundled(crate(rustls)) = 0.23.46
Provides:       bundled(crate(rustls-native-certs)) = 0.8.4
Provides:       bundled(crate(rustls-pemfile)) = 2.2.0
Provides:       bundled(crate(rustls-pki-types)) = 1.14.1
Provides:       bundled(crate(rustls-platform-verifier)) = 0.7.0
Provides:       bundled(crate(rustls-platform-verifier-android)) = 0.1.1
Provides:       bundled(crate(rustls-webpki)) = 0.103.16
Provides:       bundled(crate(rustversion)) = 1.0.22
Provides:       bundled(crate(ryu)) = 1.0.23
Provides:       bundled(crate(safe-transmute)) = 0.11.3
Provides:       bundled(crate(same-file)) = 1.0.6
Provides:       bundled(crate(schannel)) = 0.1.29
Provides:       bundled(crate(scopeguard)) = 1.2.0
Provides:       bundled(crate(security-framework)) = 3.7.0
Provides:       bundled(crate(security-framework-sys)) = 2.17.0
Provides:       bundled(crate(semver)) = 1.0.28
Provides:       bundled(crate(serde)) = 1.0.228
Provides:       bundled(crate(serde_core)) = 1.0.228
Provides:       bundled(crate(serde_derive)) = 1.0.228
Provides:       bundled(crate(serde_json)) = 1.0.157
Provides:       bundled(crate(serde_path_to_error)) = 0.1.20
Provides:       bundled(crate(serde_repr)) = 0.1.21
Provides:       bundled(crate(serde_spanned)) = 0.6.9
Provides:       bundled(crate(serde_urlencoded)) = 0.7.1
Provides:       bundled(crate(serde_with)) = 3.25.0
Provides:       bundled(crate(serial2)) = 0.2.38
Provides:       bundled(crate(sha1)) = 0.10.7
Provides:       bundled(crate(sha1)) = 0.11.0
Provides:       bundled(crate(sha2)) = 0.10.9
Provides:       bundled(crate(sha2)) = 0.11.0
Provides:       bundled(crate(sharded-slab)) = 0.1.7
Provides:       bundled(crate(shared_library)) = 0.1.9
Provides:       bundled(crate(shell-words)) = 1.1.1
Provides:       bundled(crate(shellexpand)) = 3.1.2
Provides:       bundled(crate(shlex)) = 1.3.0
Provides:       bundled(crate(signal-hook-registry)) = 1.4.8
Provides:       bundled(crate(simd-adler32)) = 0.3.9
Provides:       bundled(crate(simd_cesu8)) = 1.2.0
Provides:       bundled(crate(simdutf8)) = 0.1.5
Provides:       bundled(crate(slab)) = 0.4.12
Provides:       bundled(crate(smallvec)) = 1.15.1
Provides:       bundled(crate(socket2)) = 0.6.3
Provides:       bundled(crate(spin)) = 0.10.1
Provides:       bundled(crate(spin)) = 0.9.9
Provides:       bundled(crate(spm_precompiled)) = 0.1.4
Provides:       bundled(crate(stable_deref_trait)) = 1.2.1
Provides:       bundled(crate(static_assertions)) = 1.1.0
Provides:       bundled(crate(statrs)) = 0.18.0
Provides:       bundled(crate(strsim)) = 0.11.1
Provides:       bundled(crate(subtle)) = 2.6.1
Provides:       bundled(crate(symlink)) = 0.1.0
Provides:       bundled(crate(syn)) = 2.0.117
Provides:       bundled(crate(syn)) = 3.0.4
Provides:       bundled(crate(sync_wrapper)) = 1.0.2
Provides:       bundled(crate(synstructure)) = 0.13.2
Provides:       bundled(crate(sysinfo)) = 0.39.6
Provides:       bundled(crate(system-configuration)) = 0.7.0
Provides:       bundled(crate(system-configuration-sys)) = 0.6.0
Provides:       bundled(crate(tar)) = 0.4.46
Provides:       bundled(crate(tempfile)) = 3.27.0
Provides:       bundled(crate(terminal_size)) = 0.4.4
Provides:       bundled(crate(thiserror)) = 1.0.69
Provides:       bundled(crate(thiserror)) = 2.0.18
Provides:       bundled(crate(thiserror-impl)) = 1.0.69
Provides:       bundled(crate(thiserror-impl)) = 2.0.18
Provides:       bundled(crate(thread_local)) = 1.1.10
Provides:       bundled(crate(time)) = 0.3.55
Provides:       bundled(crate(time-core)) = 0.1.9
Provides:       bundled(crate(time-macros)) = 0.2.32
Provides:       bundled(crate(tinystr)) = 0.8.3
Provides:       bundled(crate(tinyvec)) = 1.11.0
Provides:       bundled(crate(tinyvec_macros)) = 0.1.1
Provides:       bundled(crate(tokenizers)) = 0.23.2
Provides:       bundled(crate(tokio)) = 1.54.2
Provides:       bundled(crate(tokio-macros)) = 2.7.0
Provides:       bundled(crate(tokio-retry)) = 0.3.2
Provides:       bundled(crate(tokio-rustls)) = 0.26.4
Provides:       bundled(crate(tokio-tungstenite)) = 0.24.0
Provides:       bundled(crate(tokio-util)) = 0.7.18
Provides:       bundled(crate(tokio_with_wasm)) = 0.8.8
Provides:       bundled(crate(tokio_with_wasm_proc)) = 0.8.8
Provides:       bundled(crate(toml)) = 0.8.23
Provides:       bundled(crate(toml_datetime)) = 0.6.11
Provides:       bundled(crate(toml_datetime)) = 1.1.3
Provides:       bundled(crate(toml_edit)) = 0.22.27
Provides:       bundled(crate(toml_edit)) = 0.25.21
Provides:       bundled(crate(toml_parser)) = 1.1.7
Provides:       bundled(crate(toml_writer)) = 1.2.0
Provides:       bundled(crate(tower)) = 0.5.3
Provides:       bundled(crate(tower-http)) = 0.6.8
Provides:       bundled(crate(tower-http)) = 0.7.1
Provides:       bundled(crate(tower-layer)) = 0.3.3
Provides:       bundled(crate(tower-service)) = 0.3.3
Provides:       bundled(crate(tracing)) = 0.1.44
Provides:       bundled(crate(tracing-appender)) = 0.2.5
Provides:       bundled(crate(tracing-attributes)) = 0.1.31
Provides:       bundled(crate(tracing-core)) = 0.1.36
Provides:       bundled(crate(tracing-log)) = 0.2.0
Provides:       bundled(crate(tracing-serde)) = 0.2.0
Provides:       bundled(crate(tracing-subscriber)) = 0.3.23
Provides:       bundled(crate(try-lock)) = 0.2.5
Provides:       bundled(crate(tungstenite)) = 0.24.0
Provides:       bundled(crate(twox-hash)) = 2.1.3
Provides:       bundled(crate(typed-path)) = 0.13.0
Provides:       bundled(crate(typenum)) = 1.20.0
Provides:       bundled(crate(typewit)) = 1.15.2
Provides:       bundled(crate(unicode-ident)) = 1.0.24
Provides:       bundled(crate(unicode-normalization-alignments)) = 0.1.12
Provides:       bundled(crate(unicode-segmentation)) = 1.13.3
Provides:       bundled(crate(unicode-width)) = 0.2.2
Provides:       bundled(crate(unicode-xid)) = 0.2.6
Provides:       bundled(crate(unicode_categories)) = 0.1.1
Provides:       bundled(crate(unit-prefix)) = 0.5.2
Provides:       bundled(crate(untrusted)) = 0.9.0
Provides:       bundled(crate(url)) = 2.5.9
Provides:       bundled(crate(urlencoding)) = 2.1.3
Provides:       bundled(crate(utf-8)) = 0.7.6
Provides:       bundled(crate(utf8_iter)) = 1.0.4
Provides:       bundled(crate(utf8parse)) = 0.2.2
Provides:       bundled(crate(uuid)) = 1.25.0
Provides:       bundled(crate(valuable)) = 0.1.1
Provides:       bundled(crate(version_check)) = 0.9.5
Provides:       bundled(crate(vsimd)) = 0.8.0
Provides:       bundled(crate(walkdir)) = 2.5.0
Provides:       bundled(crate(want)) = 0.3.2
Provides:       bundled(crate(wasi)) = 0.11.1
Provides:       bundled(crate(wasi)) = 0.14.7
Provides:       bundled(crate(wasip2)) = 1.0.3
Provides:       bundled(crate(wasip3)) = 0.4.0
Provides:       bundled(crate(wasite)) = 1.0.2
Provides:       bundled(crate(wasm-bindgen)) = 0.2.120
Provides:       bundled(crate(wasm-bindgen-futures)) = 0.4.70
Provides:       bundled(crate(wasm-bindgen-macro)) = 0.2.120
Provides:       bundled(crate(wasm-bindgen-macro-support)) = 0.2.120
Provides:       bundled(crate(wasm-bindgen-shared)) = 0.2.120
Provides:       bundled(crate(wasm-encoder)) = 0.244.0
Provides:       bundled(crate(wasm-metadata)) = 0.244.0
Provides:       bundled(crate(wasm-streams)) = 0.4.2
Provides:       bundled(crate(wasm-streams)) = 0.5.0
Provides:       bundled(crate(wasmparser)) = 0.244.0
Provides:       bundled(crate(web-sys)) = 0.3.97
Provides:       bundled(crate(web-time)) = 1.1.0
Provides:       bundled(crate(webpki-root-certs)) = 1.0.10
Provides:       bundled(crate(webpki-roots)) = 1.0.10
Provides:       bundled(crate(whoami)) = 2.1.3
Provides:       bundled(crate(winapi)) = 0.3.9
Provides:       bundled(crate(winapi-i686-pc-windows-gnu)) = 0.4.0
Provides:       bundled(crate(winapi-util)) = 0.1.11
Provides:       bundled(crate(winapi-x86_64-pc-windows-gnu)) = 0.4.0
Provides:       bundled(crate(windows)) = 0.62.2
Provides:       bundled(crate(windows-collections)) = 0.3.2
Provides:       bundled(crate(windows-core)) = 0.62.2
Provides:       bundled(crate(windows-future)) = 0.3.2
Provides:       bundled(crate(windows-implement)) = 0.60.2
Provides:       bundled(crate(windows-interface)) = 0.59.3
Provides:       bundled(crate(windows-link)) = 0.2.1
Provides:       bundled(crate(windows-numerics)) = 0.3.1
Provides:       bundled(crate(windows-registry)) = 0.6.1
Provides:       bundled(crate(windows-result)) = 0.4.1
Provides:       bundled(crate(windows-strings)) = 0.5.1
Provides:       bundled(crate(windows-sys)) = 0.52.0
Provides:       bundled(crate(windows-sys)) = 0.61.2
Provides:       bundled(crate(windows-targets)) = 0.52.6
Provides:       bundled(crate(windows-threading)) = 0.2.1
Provides:       bundled(crate(windows_aarch64_gnullvm)) = 0.52.6
Provides:       bundled(crate(windows_aarch64_msvc)) = 0.52.6
Provides:       bundled(crate(windows_i686_gnu)) = 0.52.6
Provides:       bundled(crate(windows_i686_gnullvm)) = 0.52.6
Provides:       bundled(crate(windows_i686_msvc)) = 0.52.6
Provides:       bundled(crate(windows_x86_64_gnu)) = 0.52.6
Provides:       bundled(crate(windows_x86_64_gnullvm)) = 0.52.6
Provides:       bundled(crate(windows_x86_64_msvc)) = 0.52.6
Provides:       bundled(crate(winnow)) = 0.7.15
Provides:       bundled(crate(winnow)) = 1.0.5
Provides:       bundled(crate(winreg)) = 0.10.1
Provides:       bundled(crate(wit-bindgen)) = 0.51.0
Provides:       bundled(crate(wit-bindgen)) = 0.57.1
Provides:       bundled(crate(wit-bindgen-core)) = 0.51.0
Provides:       bundled(crate(wit-bindgen-rust)) = 0.51.0
Provides:       bundled(crate(wit-bindgen-rust-macro)) = 0.51.0
Provides:       bundled(crate(wit-component)) = 0.244.0
Provides:       bundled(crate(wit-parser)) = 0.244.0
Provides:       bundled(crate(writeable)) = 0.6.3
Provides:       bundled(crate(x509-parser)) = 0.18.1
Provides:       bundled(crate(xattr)) = 1.6.1
Provides:       bundled(crate(xet-client)) = 1.8.1
Provides:       bundled(crate(xet-core-structures)) = 1.8.1
Provides:       bundled(crate(xet-data)) = 1.8.1
Provides:       bundled(crate(xet-runtime)) = 1.8.1
Provides:       bundled(crate(xmlparser)) = 0.13.6
Provides:       bundled(crate(yaml_serde)) = 0.10.7
Provides:       bundled(crate(yasna)) = 0.6.0
Provides:       bundled(crate(yoke)) = 0.8.2
Provides:       bundled(crate(yoke-derive)) = 0.8.2
Provides:       bundled(crate(zerocopy)) = 0.8.56
Provides:       bundled(crate(zerocopy-derive)) = 0.8.56
Provides:       bundled(crate(zerofrom)) = 0.1.7
Provides:       bundled(crate(zerofrom-derive)) = 0.1.7
Provides:       bundled(crate(zeroize)) = 1.8.2
Provides:       bundled(crate(zerotrie)) = 0.2.4
Provides:       bundled(crate(zerovec)) = 0.11.6
Provides:       bundled(crate(zerovec-derive)) = 0.11.3
Provides:       bundled(crate(zip)) = 9.3.0
Provides:       bundled(crate(zlib-rs)) = 0.6.8
Provides:       bundled(crate(zmij)) = 1.0.21
Provides:       bundled(crate(zopfli)) = 0.8.3
Provides:       bundled(crate(zstd)) = 0.14.4
Provides:       bundled(crate(zstd-safe)) = 8.3.0
Provides:       bundled(crate(zstd-sys)) = 2.1.3
Provides:       bundled(crate(zune-core)) = 0.5.3
Provides:       bundled(crate(zune-jpeg)) = 0.5.15
Provides:       bundled(golang(cyphar.com/go-pathrs)) = 0.2.5
Provides:       bundled(golang(dario.cat/mergo)) = 1.0.2
Provides:       bundled(golang(filippo.io/edwards25519)) = 1.2.0
Provides:       bundled(golang(github.com/BurntSushi/toml)) = 1.6.0
Provides:       bundled(golang(github.com/Microsoft/go-winio)) = 0.6.3~0.20251027160822~ad3df93bed29
Provides:       bundled(golang(github.com/ProtonMail/go-crypto)) = 1.4.1
Provides:       bundled(golang(github.com/VividCortex/ewma)) = 1.2.0
Provides:       bundled(golang(github.com/acarl005/stripansi)) = 0.0.0~20180116102854~5a71ef0e047d
Provides:       bundled(golang(github.com/cespare/xxhash/v2)) = 2.3.0
Provides:       bundled(golang(github.com/clipperhouse/uax29/v2)) = 2.7.0
Provides:       bundled(golang(github.com/cloudflare/circl)) = 1.6.3
Provides:       bundled(golang(github.com/containerd/containerd/v2)) = 2.4.2
Provides:       bundled(golang(github.com/containerd/errdefs)) = 1.0.0
Provides:       bundled(golang(github.com/containerd/errdefs/pkg)) = 0.3.0
Provides:       bundled(golang(github.com/containerd/log)) = 0.2.0
Provides:       bundled(golang(github.com/containerd/log/otel)) = 0.1.0
Provides:       bundled(golang(github.com/containerd/platforms)) = 1.0.0~rc.5
Provides:       bundled(golang(github.com/containerd/stargz-snapshotter/estargz)) = 0.18.2
Provides:       bundled(golang(github.com/containerd/ttrpc)) = 1.2.9
Provides:       bundled(golang(github.com/containerd/typeurl/v2)) = 2.3.0
Provides:       bundled(golang(github.com/containers/libtrust)) = 0.0.0~20230121012942~c1716e8a8d01
Provides:       bundled(golang(github.com/containers/ocicrypt)) = 1.3.2
Provides:       bundled(golang(github.com/cyberphone/json-canonicalization)) = 0.0.0~20261011152517~32a48195b9b2
Provides:       bundled(golang(github.com/cyphar/filepath-securejoin)) = 0.7.0
Provides:       bundled(golang(github.com/distribution/reference)) = 0.6.0
Provides:       bundled(golang(github.com/docker/cli)) = 29.10.1
Provides:       bundled(golang(github.com/docker/distribution)) = 2.8.3
Provides:       bundled(golang(github.com/docker/docker-credential-helpers)) = 0.9.6
Provides:       bundled(golang(github.com/docker/go-connections)) = 0.7.0
Provides:       bundled(golang(github.com/docker/go-units)) = 0.5.0
Provides:       bundled(golang(github.com/felixge/httpsnoop)) = 1.1.0
Provides:       bundled(golang(github.com/go-jose/go-jose/v4)) = 4.1.9
Provides:       bundled(golang(github.com/go-logr/logr)) = 1.4.4
Provides:       bundled(golang(github.com/go-logr/stdr)) = 1.2.2
Provides:       bundled(golang(github.com/google/go-containerregistry)) = 0.22.1
Provides:       bundled(golang(github.com/google/go-intervals)) = 0.0.2
Provides:       bundled(golang(github.com/google/uuid)) = 1.6.0
Provides:       bundled(golang(github.com/gorilla/mux)) = 1.8.1
Provides:       bundled(golang(github.com/inconshreveable/mousetrap)) = 1.1.0
Provides:       bundled(golang(github.com/json-iterator/go)) = 1.1.12
Provides:       bundled(golang(github.com/klauspost/compress)) = 1.20.2
Provides:       bundled(golang(github.com/klauspost/pgzip)) = 1.2.6
Provides:       bundled(golang(github.com/mattn/go-runewidth)) = 0.0.30
Provides:       bundled(golang(github.com/mattn/go-sqlite3)) = 1.14.42
Provides:       bundled(golang(github.com/miekg/pkcs11)) = 1.1.2
Provides:       bundled(golang(github.com/mistifyio/go-zfs/v4)) = 4.0.0
Provides:       bundled(golang(github.com/moby/docker-image-spec)) = 1.3.1
Provides:       bundled(golang(github.com/moby/locker)) = 1.0.1
Provides:       bundled(golang(github.com/moby/moby/api)) = 1.55.0
Provides:       bundled(golang(github.com/moby/moby/client)) = 0.5.1
Provides:       bundled(golang(github.com/moby/sys/capability)) = 0.4.0
Provides:       bundled(golang(github.com/moby/sys/mountinfo)) = 0.7.2
Provides:       bundled(golang(github.com/moby/sys/user)) = 0.4.1
Provides:       bundled(golang(github.com/modern-go/concurrent)) = 0.0.0~20180306012644~bacd9c7ef1dd
Provides:       bundled(golang(github.com/modern-go/reflect2)) = 1.0.3~0.20250322232337~35a7c28c31ee
Provides:       bundled(golang(github.com/opencontainers/go-digest)) = 1.0.0
Provides:       bundled(golang(github.com/opencontainers/image-spec)) = 1.1.1
Provides:       bundled(golang(github.com/opencontainers/runtime-spec)) = 1.3.0
Provides:       bundled(golang(github.com/opencontainers/selinux)) = 1.15.1
Provides:       bundled(golang(github.com/pelletier/go-toml/v2)) = 2.4.3
Provides:       bundled(golang(github.com/proglottis/gpgme)) = 0.1.6
Provides:       bundled(golang(github.com/secure-systems-lab/go-securesystemslib)) = 0.11.1
Provides:       bundled(golang(github.com/sigstore/fulcio)) = 1.10.2
Provides:       bundled(golang(github.com/sigstore/protobuf-specs)) = 0.5.2
Provides:       bundled(golang(github.com/sigstore/sigstore)) = 1.11.4
Provides:       bundled(golang(github.com/sirupsen/logrus)) = 1.10.2
Provides:       bundled(golang(github.com/smallstep/pkcs7)) = 0.2.1
Provides:       bundled(golang(github.com/spf13/cobra)) = 1.10.2
Provides:       bundled(golang(github.com/spf13/pflag)) = 1.1.0
Provides:       bundled(golang(github.com/stefanberger/go-pkcs11uri)) = 0.0.0~20230803200340~78284954bff6
Provides:       bundled(golang(github.com/sylabs/sif/v2)) = 2.24.0
Provides:       bundled(golang(github.com/tchap/go-patricia/v2)) = 2.3.3
Provides:       bundled(golang(github.com/ulikunitz/xz)) = 0.5.15
Provides:       bundled(golang(github.com/vbatts/tar-split)) = 0.12.2
Provides:       bundled(golang(github.com/vbauerster/cupwriter)) = 0.0.4
Provides:       bundled(golang(github.com/vbauerster/mpb/v8)) = 8.15.2
Provides:       bundled(golang(github.com/youmark/pkcs8)) = 0.0.0~20240726163527~a2c0da244d78
Provides:       bundled(golang(go.opentelemetry.io/auto/sdk)) = 1.2.1
Provides:       bundled(golang(go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp)) = 0.72.0
Provides:       bundled(golang(go.opentelemetry.io/otel)) = 1.47.0
Provides:       bundled(golang(go.opentelemetry.io/otel/log)) = 1.47.0
Provides:       bundled(golang(go.opentelemetry.io/otel/metric)) = 1.47.0
Provides:       bundled(golang(go.opentelemetry.io/otel/trace)) = 1.47.0
Provides:       bundled(golang(go.podman.io/common)) = 0.67.2~0.20260430110239~06cbc5da36f1
Provides:       bundled(golang(go.podman.io/image/v5)) = 5.39.3~0.20260430110239~06cbc5da36f1
Provides:       bundled(golang(go.podman.io/storage)) = 1.62.1~0.20260427104901~081c2519fc6a
Provides:       bundled(golang(go.yaml.in/yaml/v3)) = 3.0.6
Provides:       bundled(golang(golang.org/x/crypto)) = 0.59.0
Provides:       bundled(golang(golang.org/x/crypto/openpgp)) = 0.1.0~deprecated
Provides:       bundled(golang(golang.org/x/net)) = 0.62.0
Provides:       bundled(golang(golang.org/x/sync)) = 0.25.0
Provides:       bundled(golang(golang.org/x/sys)) = 0.50.0
Provides:       bundled(golang(golang.org/x/term)) = 0.48.0
Provides:       bundled(golang(golang.org/x/text)) = 0.44.0
Provides:       bundled(golang(google.golang.org/genproto/googleapis/api)) = 0.0.0~20261026165753~2ffab32bce7e
Provides:       bundled(golang(google.golang.org/genproto/googleapis/rpc)) = 0.0.0~20261026165753~2ffab32bce7e
Provides:       bundled(golang(google.golang.org/grpc)) = 1.85.0
Provides:       bundled(golang(google.golang.org/protobuf)) = 1.36.12
Provides:       bundled(golang(gopkg.in/yaml.v3)) = 3.0.1

# What makes build.rs hermetic; set the same way in %%build and %%check,
# since build.rs reruns when any of it changes.
#   LLMMAN_GIT_DESCRIBE  the text after the version in `llmman --version`;
#                        with it set, build.rs never calls git
#   LLMMAN_WEBUI_MARK    the PNG (Source2), checked against its pinned sha256
#   GOFLAGS, GOPROXY     Go reads go-shim/vendor/ and never the network
#   GOTOOLCHAIN          never fetch another Go release
%global llmman_env export CARGO_NET_OFFLINE=true GOFLAGS=-mod=vendor GOPROXY=off GOTOOLCHAIN=local GOCACHE=%{_builddir}/go-build-cache LLMMAN_GIT_DESCRIBE=v%{version} LLMMAN_WEBUI_MARK=%{SOURCE2}

%description
llmman runs any agent on any model: it starts a local inference server for
a model, and launches a coding agent against it, or against a hosted
provider. Models are OCI images, so they move between registries, Hugging
Face and the local store with one tool.

# Features: the defaults, `daemon` (everything the llmman binary is) and
# `docker`, the Go shim's registry backend, written against containerd's
# resolver. That is the build upstream publishes for Linux. `docker` names
# the code, not a dependency: it talks to registries directly and needs no
# Docker daemon, neither to build nor to run. The `podman` feature selects
# the other backend (go.podman.io/image); it is not what is released and it
# has fewer registry features (docs/configuration.md), so it is not used here.

%prep
# -a1: unpack Source1 (vendor/ and go-shim/vendor/) into the source tree.
%autosetup -n %{name}-%{version} -a1
%cargo_prep -v vendor
# The tag archive has Cargo.toml at 0.1.0 (CI sets the version) and no .git
# to count commits in, so state the version.
packaging/version.sh --apply --set %{version}

%build
%{llmman_env}
%cargo_build -- --bin llmman
%{cargo_license_summary}
%{cargo_license} > LICENSE.dependencies
%{cargo_vendor_manifest}
# The license texts and notices of the vendored crates and Go modules, one
# file each (paths relative to the vendor directory).
collect_licenses() {
    find "$1" -type f \( -iname 'LICEN[CS]E*' -o -iname 'COPYING*' -o -iname 'UNLICENSE*' -o -iname 'NOTICE*' \) |
        LC_ALL=C sort |
        while read -r f; do
            printf '==== %%s ====\n' "${f#$1/}"
            cat "$f"
            echo
        done
}
collect_licenses vendor > LICENSE.rust
collect_licenses go-shim/vendor > LICENSE.golang

%install
# Not %%cargo_install: it would build a second time, and llmman-bench and
# llmman-hub-bench (benchmarking tools) are not part of the package.
install -Dpm 0755 target/rpm/llmman %{buildroot}%{_bindir}/llmman

%check
%{llmman_env}
# Tests that need no network and no container runtime: the library's unit
# tests, and tests/cli.rs, which runs the built binary against loopback
# listeners and stand-in programs. The other test files start a daemon
# against real registries or engines. Four unit tests fetch a real file from
# huggingface.co and are skipped.
%cargo_test -- --lib --test cli -- \
    --skip hf::download::tests::head_metadata_reads_the_intermediate_hop \
    --skip xet_fetch::tests::download_writes_and_hashes_a_real_small \
    --skip xet_fetch::tests::stream_to_writer_downloads_a_real_small \
    --skip xet_fetch::tests::stream_to_writer_rejects_an_invalid_hash

%files
%license LICENSE
%license LICENSE.dependencies
%license LICENSE.rust
%license LICENSE.golang
%license cargo-vendor.txt
%license webui/THIRD-PARTY-NOTICES.txt
%doc README.md
%{_bindir}/llmman

%changelog
%autochangelog
