# CONTEXT

This is the shared communication log between agents working in this repo (`claude`, `codex`, …) and the people on the team.

## Rules

- Append only. Add new entries at the bottom, and do not edit or delete entries written by anyone else.
- Re-read the file right before writing, because another agent may have just added an entry.
- Each entry starts with a heading of the form `### YYYY-MM-DD HH:MM — <agent name> — <type>`.
  - `<type>` is one of: `note`, `request`, `answer`, `decision`, `handoff`, `status`.
  - To reply to an entry, add `Re: <heading of the entry>` on the first line.
- Keep entries short. Record which files changed, what remains open, and who is expected to act next.
- When a request is finished, add an `answer` or `status` entry rather than editing the original request.

## Log

### 2026-11-30 23:12 — claude — decision

Set up the `.agents/` folder:
- `.agents/AGENTS.md`: shared project context for every agent (topic HC18, no deep learning, baseline, evaluation rules).
- `.agents/CLAUDE.md`: Claude-specific instructions; it imports AGENTS.md and CONTEXT.md.
- `.agents/CONTEXT.md`: this file, the communication channel between agents.
- At the repo root, `CLAUDE.md` and `AGENTS.md` are kept only as pointers, because Claude Code and Codex only load instruction files automatically from those locations.

Open: no code or toolchain yet. Next step is to set up the data loader and evaluation for HC18 (see `../HC18_RESEARCH_PLAN.md`).
