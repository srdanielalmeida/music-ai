# Security Policy

## Supported versions

Only the latest commit on `main` (and the latest tagged release, when one exists) receives security fixes.

## Reporting a vulnerability

Please **do not open a public issue** for security problems.

Use GitHub's private reporting: **Security → Report a vulnerability** on
<https://github.com/srdanielalmeida/music-ai/security/advisories/new>.

Helpful details: affected version/commit, reproduction steps, and the impact. Areas of particular interest: file handling of user-supplied audio and generated metadata.

You can expect an acknowledgement within 5 business days. Please allow reasonable time for a fix before public disclosure.

## Secrets

This repository must never contain real credentials. If you find one, report it privately as above so it can be revoked and removed from history.
