# Deployment

## Release train

Services deploy from the main branch whenever tests pass; there is no weekly release train. Deploys are blocked automatically while a severity one incident is open for that service. Friday afternoon deploys are allowed, but the author must stay available for one hour afterwards.

## Database migrations

Database migrations must be backward compatible with the previous release, so a rollback never needs a schema change. Adding a column is safe; renaming or dropping a column happens in two releases at least a week apart. Migrations that lock a large table run during the Sunday maintenance window.

## Feature flags

Risky behaviour ships behind a feature flag that defaults to off. Flags are rolled out to internal accounts first, then five percent of customers, then everyone. A flag older than ninety days must either be removed or justified in writing by its owner.

## Rollbacks

Any engineer may roll back a deploy without asking permission. The rollback command restores the previous container image and takes about four minutes. After a rollback, the author writes a short note in the deploy channel explaining what went wrong before attempting a fix.
