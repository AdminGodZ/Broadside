# Security

Found a security problem in the engine, the website or a download? Please report it privately:
[open a report on GitHub](https://github.com/AdminGodZ/Broadside/security/advisories/new). Only the
maintainer sees it. Please don't open a public issue for it.

What helps: the version or address, what you did, and what happened.

Fixes go into the newest version. Older releases stay available for download but don't get updates.

## Checking a download

From version 0.4.1 on, every release file is signed with proof that GitHub built it from this
repository. Check one with the [GitHub CLI](https://cli.github.com):

```sh
gh attestation verify FILE --repo AdminGodZ/Broadside
```
