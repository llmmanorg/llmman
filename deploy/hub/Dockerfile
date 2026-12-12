# llmman-hub (docs/hub.md): `llmman hub serve` in a container, published
# alongside the other llmman images. Build with this directory as the context;
# like csi/Dockerfile and packaging/Dockerfile it holds the executable
# llmman-amd64 and llmman-arm64 (TARGETARCH names) from the build job, and
# nothing compiles here. The binaries need glibc 2.28+.
#
#   cp ../../target/release/llmman llmman-amd64
#   docker build -t llmman-hub .
#   docker run -p 5000:5000 -v hub-data:/data llmman-hub
#
# The data directory is a plain llmman OCI store (plus a rebuildable `hub/`
# sidecar): mount the same volume into any llmman to list, show, scan and
# verify what the hub holds. Put the volume on a reflink filesystem (btrfs,
# XFS with reflink, bcachefs, ZFS with block cloning) for sub-file sharing.
ARG BASE=ubuntu:26.04
FROM ${BASE}
ARG TARGETARCH
ARG VERSION
ARG REVISION
LABEL org.opencontainers.image.title="llmman-hub" \
      org.opencontainers.image.description="Self-hosted model registry: OCI Distribution and Hugging Face Hub APIs over one deduplicating llmman store" \
      org.opencontainers.image.url="https://github.com/llmmanorg/llmman" \
      org.opencontainers.image.source="https://github.com/llmmanorg/llmman" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}"
COPY --link llmman-${TARGETARCH} /usr/local/bin/llmman
# Not root: the data volume is owned by this user (fsGroup in Kubernetes).
RUN useradd --system --uid 10001 --create-home --home-dir /home/hub hub \
 && mkdir -p /data && chown hub /data
USER hub
ENV HOME=/home/hub \
    LLMMAN_HUB_DATA=/data
VOLUME /data
EXPOSE 5000
ENTRYPOINT ["/usr/local/bin/llmman", "hub", "serve"]
# A loopback bind inside a container is unreachable even with -p, and a
# listen address that is not loopback needs --auth-file, --anonymous-pull
# (read-only for anyone) or --open. This default is read-only. To accept
# pushes, pass the whole argument list (arguments replace CMD): --listen
# 0.0.0.0:5000 --sign-auto --auth-file F (and --tls-cert/--tls-key).
CMD ["--listen", "0.0.0.0:5000", "--sign-auto", "--anonymous-pull"]
