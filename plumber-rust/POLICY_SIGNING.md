# Plumber policy signing

The **plumber-policy** binary is the offline publisher-side tool. It is built from the same Rust package as Core but is a separate executable and should run in a trusted release environment, not in the Core data-plane container.

## Build

~~~bash
cargo build --manifest-path plumber-rust/Cargo.toml --release --bin plumber-policy
~~~

## Generate keys

~~~bash
./plumber-rust/target/release/plumber-policy keygen \
  --key-id publisher-2026-12 \
  --private-key /secure/plumber/policy-2026-12.pk8 \
  --public-keys ./policy-public-keys.json
~~~

The private file stores an Ed25519 PKCS#8 key. On Unix, it is created with 0600 permissions. The command refuses to overwrite either output path. Keep private material in an appropriate secret manager or HSM/KMS workflow; distribute only the public JSON map.

## Sign and verify

~~~bash
./plumber-rust/target/release/plumber-policy sign \
  --input policy.yaml \
  --output policy.signed.json \
  --key-id publisher-2026-12 \
  --private-key /secure/plumber/policy-2026-12.pk8

./plumber-rust/target/release/plumber-policy verify \
  --input policy.signed.json \
  --public-keys ./policy-public-keys.json
~~~

The input bundle has version and rules. The signer validates the rules and emits JSON with:

~~~json
{
  "version": "policy-v8",
  "rules": [],
  "key_id": "publisher-2026-12",
  "signature": "ed25519:<128 hex characters>"
}
~~~

V2 canonical message:

- Domain separator: UTF-8 plumber-policy-bundle:v2 plus NUL.
- Key ID byte length (unsigned 64-bit big-endian), followed by key ID UTF-8 bytes.
- Policy version byte length (unsigned 64-bit big-endian), followed by version UTF-8 bytes.
- Canonical rules JSON byte length (unsigned 64-bit big-endian), followed by compact UTF-8 JSON with object keys sorted by serde_json::Value.

The key ID is signed, so editing key_id without a matching signature fails verification.

## Core keyring

Use YAML:

~~~yaml
cloud_policy_public_keys:
  publisher-2026-12: "<64 hex characters>"
  publisher-2027-01: "<64 hex characters>"
require_signed_policies: true
~~~

Or inject the JSON object with PLUMBER_CLOUD_POLICY_PUBLIC_KEYS. A keyring makes signed V2 bundles mandatory even when require_signed_policies is false. Keep PLUMBER_CLOUD_POLICY_PUBLIC_KEY only for the older V1 single-key format and staged migration.

For rotation, deploy a keyring containing both keys before switching the signer. Publish new bundles using the new key ID, then remove the old key ID after the fleet has moved. Removing an ID revokes it for future bundle verification. The current mechanism is configuration-driven; it does not push keys to Core nodes itself.

## Hosted Cloud boundary

This package implements the signing primitive, offline CLI and Core-side keyring verification. It does not implement the hosted Plumber Cloud policy API or a KMS/HSM client. The Cloud publisher must use the same canonical V2 signing format before returning /api/v1/policy-bundle. Do not enable strict verification for a live hosted Cloud fleet until that integration has been deployed and tested.

Policy-version monotonicity/anti-rollback, managed key distribution and a transparency log remain separate roadmap items.
