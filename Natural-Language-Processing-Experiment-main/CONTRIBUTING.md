# Contributing Guide

Thanks for taking the time to contribute.

This repository is organized as a collection of NLP experiments plus one mini project. Good contributions keep that structure consistent, make the output easy to reproduce, and improve clarity for future readers.

## Ways to contribute

- Fix notebook errors or broken imports
- Improve README files or experiment instructions
- Add cleaner output summaries or result artifacts
- Refactor repeated helper logic in the mini project
- Improve visuals, charts, or documentation
- Add new experiments that fit the repository theme

## Repository conventions

Each experiment folder should follow this structure:

```text
EXP-XX-Experiment-Name/
|-- code.ipynb
|-- output.txt
|-- results/
`-- README.md
```

For the mini project, keep application code modular and avoid mixing UI, retrieval, and processing logic in one file.

## Before you open a pull request

1. Make sure filenames stay descriptive and consistent.
2. Verify notebooks open correctly.
3. Run quick syntax checks for Python files when applicable.
4. Keep sample outputs and screenshots aligned with the current code.
5. Update documentation when behavior or structure changes.

## Style expectations

- Prefer readable notebook cells over compressed one-liners
- Keep Markdown sections simple and scannable
- Use clear experiment names and dataset references
- Do not commit local virtual environments, secrets, or private datasets

## Commit guidance

Use short, clear commit messages such as:

- `Add HMM tagging experiment notes`
- `Improve QA mini project README`
- `Fix preprocessing notebook import path`

## Pull request checklist

- [ ] The change fits the repository theme
- [ ] Documentation was updated where needed
- [ ] No local-only or sensitive files were added
- [ ] Output artifacts match the current implementation
- [ ] The change is scoped and easy to review
