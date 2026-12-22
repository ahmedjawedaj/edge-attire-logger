# Security policy

## Supported versions

Only the latest release and `main` receive fixes.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use GitHub private vulnerability reporting:
Security tab, then "Report a vulnerability". Include the version or commit, steps to reproduce and the impact.
You can expect an acknowledgement within 5 working days.

## Scope notes

- EdgeLog processes camera frames locally. It stores no faces and no identities.
- `dashboard/` is a local demo server. Do not expose it to the internet without authentication.
- Model weights are downloaded from third-party hosts and checked against pinned hashes in `manifests/`.
  A hash mismatch is a failed check and must not be bypassed.
