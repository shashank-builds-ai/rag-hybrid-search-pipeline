# Security and Access

## Authentication

All staff accounts require a hardware security key as the second factor. SMS codes are not accepted for any internal system. A lost security key is revoked the same day and a replacement is issued after an in-person or video identity check.

## Production access

Production access is granted just in time for a maximum of eight hours and then expires automatically. Standing production access is limited to the platform team and is reviewed every quarter. Every production session is recorded in the audit logs.

## Secrets

Secrets live in the company vault and are injected at deploy time. A secret that appears in a git commit, a chat message, or a ticket is treated as compromised and rotated immediately, even if the repository is private. Rotation is complete only when the old secret stops working.

## Reporting a suspected breach

Anyone who suspects a security breach contacts the security on-call directly rather than opening a normal ticket. The security team decides within twenty-four hours whether customer notification is required. Evidence is preserved before systems are cleaned up.
