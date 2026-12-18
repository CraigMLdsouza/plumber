# Security Policy

## Reporting a vulnerability

Please do not disclose exploitable vulnerabilities in public issues. Contact the maintainer privately through the GitHub profile associated with this repository and include reproduction steps, affected versions, impact, and any suggested mitigation.

## Deployment security boundaries

- Bind the proxy to a private interface unless an authenticated ingress is in front of it. The proxy does not authenticate arbitrary data-plane callers itself.
- The proxy uses the x-tenant-id header and a tenant query parameter as tenant context. These values are not proof of identity. A trusted ingress must remove caller-supplied values and set the tenant from authenticated identity context.
- Keep the admin API token enabled and store it in a secret manager or environment variable. Do not enable unauthenticated admin access in production.
- Use TLS at the ingress boundary when traffic crosses an untrusted network.
- Stateful/rate-limit counters are held in process memory. They reset when Core restarts and are not coordinated across replicas; do not use them as distributed quotas.
- Audit records are written to an append-oriented JSONL file. This implementation is not a hash-chained, cryptographically tamper-evident audit ledger. Restrict file access and export records to an independently protected store where stronger retention guarantees are required.
- Treat upstream and cloud control-plane credentials as secrets.
- Keep the Python SDK and Rust Core on the same version. Do not point the launcher at an untrusted binary.
- The SDK verifies release archive hashes against the release SHA256SUMS asset before extraction. Checksum files are integrity checks, not independent signatures; protect release-tag creation and GitHub Actions permissions.
- The current cloud policy bundle signature field is an unkeyed SHA-256 digest of bundle content, not a cryptographic signature from an authenticated publisher. Do not treat it as signer identity or strong provenance. Deploy control-plane sync only behind trusted transport and a trusted cloud endpoint until asymmetric signature verification is implemented.

## Release integrity

Release binaries and the Python package are published from matching version tags through .github/workflows/release.yml. Protect tag creation, review workflow changes, and configure PyPI Trusted Publishing rather than storing a long-lived PyPI token in repository secrets.
