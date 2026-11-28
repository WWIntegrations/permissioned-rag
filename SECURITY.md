# Security policy

## Supported versions

Fixes go into `main`. There are no maintained release branches.

## Reporting a vulnerability

Report privately through GitHub: **Security > Report a vulnerability** on this repository.
Please do not open a public issue for a vulnerability. Include the principal, tenant and
question (or SQL) that shows the problem; a failing pytest case is the best report. A
confirmed issue gets a fix and a regression test.

## In scope

The point of the project is that a caller never sees documents they may not read, so these
count:

- a retrieval query, through the RLS-restricted role, returning or ranking a chunk the
  principal may not read;
- a revoked permission still returning results after the revocation commits;
- an answer citation accepted when its quote does not match a chunk the principal may read;
- the session setting that names the principal being changeable by query input;
- a migration that leaves a table without row-level security.

Out of scope: the local benchmark cluster uses trust authentication on 127.0.0.1 by design
(see "Limits"); do not expose it. Retrieval quality numbers are measurements, not security
properties.
