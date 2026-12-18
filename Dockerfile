# syntax=docker/dockerfile:1.7
# Multi-stage build: compile the Rust data plane for the target architecture.
FROM rust:1-bookworm AS builder
WORKDIR /build/plumber-rust
COPY plumber-rust/Cargo.toml plumber-rust/Cargo.lock ./
COPY plumber-rust/src ./src
COPY plumber-rust/configs ./configs
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/build/plumber-rust/target \
    cargo build --locked --release && install -D target/release/plumber-core /out/plumber-core

FROM debian:bookworm-slim AS runtime
ENV RUST_LOG=info
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 plumber \
    && useradd --system --uid 10001 --gid plumber --home-dir /nonexistent --shell /usr/sbin/nologin plumber \
    && install -d -o 10001 -g 10001 /etc/plumber /var/lib/plumber
COPY --from=builder --chown=10001:10001 /out/plumber-core /usr/local/bin/plumber-core
COPY --chown=10001:10001 deploy/docker/plumber.yaml /etc/plumber/config.yaml
WORKDIR /var/lib/plumber
USER 10001:10001
EXPOSE 8080
STOPSIGNAL SIGTERM
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD curl --fail --silent http://127.0.0.1:8080/readyz >/dev/null || exit 1
ENTRYPOINT ["/usr/local/bin/plumber-core"]
CMD ["--config", "/etc/plumber/config.yaml"]
