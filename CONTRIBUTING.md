# Contributing to GEODE-PoC

GEODE-PoC is publicly readable so researchers and other interested readers can inspect and reproduce the published proof of concept. Contributions to the maintained repository are accepted only from contributors approved in advance by the project maintainer.

## Contributor approval

Please obtain approval from the maintainer before undertaking or submitting a code or documentation contribution. A publicly accessible repository, a passing test suite, or a proposed pull request does not grant contributor status or merge authority. The maintainer retains responsibility for deciding which contributions are accepted.

The [shared Asthenosphere contribution standards](https://github.com/theasthenosphere/.github/blob/main/CONTRIBUTING.md) apply to approved contributions, together with the project-specific requirements below.

## Reproduction and verification

- Start with the public synthetic PoC in [README.md](README.md). The larger-model figures are bounded research measurements, not a claim that the public PoC reproduces every internal experiment.
- Preserve the distinction between parameter retention, behavior with added banks active, acquisition of new capabilities, unseen generalization, and exact rollback.
- For growth or training changes, document the model and data revisions, seed, optimizer, update/token budget, matched controls, evaluation partitions, and checkpoints needed to reproduce the results. Keep held-out evaluation separate from training and report regressions as well as improvements.
- Use the existing local tests and add relevant regression coverage. Run `python -m pytest -q` in the documented development environment, and state any tests that were skipped.
- Do not include private model weights or checkpoints, unreleased training code, nonpublic research records, credentials, or private datasets. Preserve the public release boundary and source provenance.

The existing [PolyForm Noncommercial 1.0.0 license](LICENSE) remains unchanged. Contributor approval does not alter the license or grant separate commercial rights.
