# AGENTS.md

If an AGENTS.md or CLAUDE.md exists higher in the tree, follow it too; on conflict, ask the creator.

## What this repo is

zjit is a machine code generator for Zig 0.17 in the spirit of AsmJit: assemblers for x86-64,
AArch64, x86 (32-bit) and RISC-V, an IR compiler with register allocation, an IR optimizer with a
tiered engine, relocatable object files and a stable C ABI. The default build uses the Zig
standard library only. Pull request and formatting rules are in `CONTRIBUTING.md`; generated
tables and tests are changed through their generators, never by hand.

| Path | Role |
|---|---|
| `src/` | The `pyrlyn_jit` Zig module: `core/`, one directory per architecture, `c_api.zig`, tests |
| `bc2jit/` | KXBC bytecode compiler: CLI, Zig and C APIs |
| `include/` | C and C++ headers |
| `tools/`, `scripts/` | Table and test generators, benchmark scripts |
| `tests/`, `examples/`, `bench/` | C ABI and object-file tests, examples, benchmarks |
| `docs/` | Documentation vault |

## Documentation

Docs and specs are kept in Obsidian format. The repository root is the vault (`.obsidian/`);
notes live in `docs/` and start from `docs/Home.md`.

- Every note starts with YAML frontmatter: `title` and `tags` (the repository name plus the note
  type: `moc`, `overview`, `architecture`, `module`, `guide`, `reference`, `spec`, `research` or
  `adr`).
- Link notes with wiki-links (`[[Note]]`, `[[Note#Heading]]`, `[[Note|text]]`) and embed with
  `![[file]]`. Use Markdown links only for URLs and for source files and folders.
- Every new note is linked from `docs/Home.md` or from a note it links to. No orphan notes and no
  broken wiki-links.
- `README.md`, `AGENTS.md`, `CONTRIBUTING.md`, the changelog and the plan files stay plain GitHub
  Markdown.
- A change that alters behavior a note describes updates that note in the same pull request.

## CI workflows

`.github/workflows/*.yml` are generated from the CUE package in `ci/cue`, which takes the shared
rules from [pyrlyn/ci](https://github.com/pyrlyn/ci). Edit the CUE, never the YAML:

```bash
bash ci/cue/gen.sh         # write the workflows
bash ci/cue/gen.sh check   # fail when they differ
bash ci/cue/gen.sh update  # take the newest pyrlyn/ci, then write them
```
