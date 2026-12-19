# Plumber documentation

Plumber is a contract and policy enforcement layer for AI-powered systems. This index is the entry point for developers evaluating, integrating, operating, or extending the product.

## Choose your path

| You want to... | Start here |
|---|---|
| Install the Python SDK and run a behavior | [Python SDK and contracts](../README.md#python-sdk) |
| Design, lint, and validate reusable YAML contracts | [Contract authoring guide](CONTRACTS.md) |
| Configure a behavior, model provider, and output policies | [Behavior authoring guide](BEHAVIORS.md) |
| Put HTTP APIs and HTTP-based MCP traffic behind Core | [Integration guide](INTEGRATIONS.md) |
| Write Core rules for schemas, rate limits, and approvals | [Core policy guide](CORE_POLICY.md) |
| Understand endpoints, errors, approvals, and audit records | [Core API reference](CORE_API.md) |
| Configure Core and environment variables | [Configuration reference](CONFIGURATION.md) |
| Deploy Docker, Kubernetes, or a cloud container | [Production deployment](../deploy/README.md) |
| Sign policies and rotate trusted publisher keys | [Policy signing guide](../plumber-rust/POLICY_SIGNING.md) |
| Understand request flow, data boundaries, and failure behavior | [Architecture](ARCHITECTURE.md) |
| Diagnose installation, routing, policy, identity, and provider issues | [Troubleshooting](TROUBLESHOOTING.md) |
| Understand what is implemented and what still needs acceptance testing | [Production readiness](PRODUCTION_READINESS.md) |
| Run a full local claims example | [Health-insurance claims example](../examples/health_insurance_claims/README.md) |

## Product components

**Plumber Python SDK** provides reusable input contracts, behavior definitions, deterministic validation, optional model execution, and a managed launcher for Core.

**Plumber Core** is a standalone Rust HTTP proxy. It routes requests to fixed upstreams and applies operator-defined policies to JSON HTTP bodies and MCP JSON-RPC `tools/call` arguments. It provides rate limits, stateful caps, approval gates, tenant isolation hooks, health endpoints, Prometheus metrics, and metadata-only audit events.

**Plumber Cloud** is a separate control-plane direction. The current repository includes Core-side cloud synchronization and an offline policy-signing tool. Hosted Cloud policy publishing is not yet integrated with the Ed25519 signing workflow. See the [production readiness boundaries](PRODUCTION_READINESS.md).

## How documentation is maintained

The docs describe behavior implemented in this repository. Where a capability has a boundary, the relevant page calls it out rather than implying that a reference implementation is a complete managed service. The deployment templates and CI checks are useful starting points, but every production installation still needs environment-specific validation of ingress, identity, secrets, network policy, state storage, monitoring, and recovery.
