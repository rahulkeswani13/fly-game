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

## Push policy

- Owner instruction (2026-09-12): **all** code produced in this project must be committed and pushed to `origin/main` — never leave work unpushed.
- Commit and push after every meaningful unit of work (feature, fix, docs change).
- Never rewrite published history (no force-push to `main`).

## Authentication

- HTTPS push/pull uses the GitHub CLI as git's credential helper (`gh auth setup-git`), logged in as account **rahulkeswani13**.
- The broken global `credential.helper = manager` entry was removed on 2026-09-12 (Git Credential Manager was not installed on this machine).

## Current status

- [x] Repo initialized locally, connected to `origin`, first commit pushed
- [ ] Game concept: to be decided (flying game — type TBD)
