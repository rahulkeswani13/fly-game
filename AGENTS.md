# AGENTS.md

Guidance for AI coding agents working in this repository.

## Project

- **Name:** fly-game
- **GitHub:** https://github.com/rahulkeswani13/fly-game (private)
- **Local path:** `/Users/rahulkeswani/Documents/GitHub/fly-game`
- **Default branch:** `main`
- **Remote:** `origin` → `https://github.com/rahulkeswani13/fly-game.git`

## Git identity (required for every commit)

All commits in this repo must be authored as:

- **user.name:** `rahulkeswani13`
- **user.email:** `rahulskeswani001@gmail.com`

This is already configured at the repo level. If it is ever missing, re-add it with:

```sh
git config user.name "rahulkeswani13"
git config user.email "rahulskeswani001@gmail.com"
```

## Git/GitHub policy — owner only (updated 2026-09-12)

- Owner instruction: **only the owner may run git/GitHub commands.** Agents working in this repo must **never** commit or push, and must not run any command that modifies history or touches the remote (`commit`, `push`, `pull`, `merge`, `rebase`, `remote` changes, `gh` write operations, etc.).
- Agents may use read-only inspection commands only (`git status`, `git diff`, `git log`).
- Agents leave **all** work uncommitted in the working tree. The owner commits and pushes **once, when the entire project is complete** — there are no per-stage or per-milestone commit requirements (owner instruction, 2026-09-12).

## Working model (added 2026-09-12)

- The main session acts as **orchestrator only**: it dispatches stage-sized work packages to subagents, verifies the results (runs the test suite, benchmarks, targeted spot-checks), and enforces the red lines in `PLAN.md` (no hidden controller, frozen parameters, no tuning against Pong outcomes).
- Subagents do the implementation in their own context. Dispatch prompts must be self-contained and point to `PLAN.md` and this file. Subagents never commit or push.
- Keep the main session context lean: run test suites and read summaries/results rather than pulling whole files into the conversation.
- Long-running compute (downloads, preprocessing, simulations) runs in the background and is reported when done.
- Parallelize subagent work where tasks are independent (e.g., preprocessing script vs. neural kernel); run sequentially where one depends on the other's interface.
- Never rewrite published history (no force-push to `main`).

## Authentication

- HTTPS push/pull uses the GitHub CLI as git's credential helper (`gh auth setup-git`), logged in as account **rahulkeswani13**.
- The broken global `credential.helper = manager` entry was removed on 2026-09-12 (Git Credential Manager was not installed on this machine).

## Current status

- [x] Repo initialized locally, connected to `origin`, first commit pushed
- [x] Game concept decided: fly-vs-fly Pong driven by two MaleCNS connectome simulations — see `PLAN.md`
- [x] All 14 stages implemented, tested, and verified (Stages 1–14 complete) — see `docs/HANDOFF.md`
- [x] PLAN §68 non-negotiable constraints audited: 26/26 PASS — see `docs/STAGE68_AUDIT.md`
- [x] Full V0 and V1 acceptance gates passed; headline numbers recorded in `README.md`
- [x] Project implementation complete, committed, and pushed (owner exception, 2026-09-14)
