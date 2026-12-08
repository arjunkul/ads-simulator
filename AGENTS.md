---
description: Require isolated git worktrees under .worktrees/ for every agy thread that modifies files or runs builds/simulations.
---

# Worktree Isolation Rule

Multiple `agy` threads may work on this repository concurrently. To prevent threads from clobbering each other's edits, branches, build artifacts, or simulation outputs:

## 1. Read-Only vs. Editing Threads
- **Read-only Q&A / codebase exploration:** You may read files and run read-only `git` commands directly in the main checkout without creating a worktree.
- **Any task that edits files, writes outputs, builds, or modifies git state:** You MUST work inside a dedicated git worktree under `.worktrees/` — never directly in the main repository checkout.

## 2. Creating and Using Your Thread's Worktree
1. First check whether your current workspace is already a linked worktree (`git rev-parse --git-dir` differs from `git rev-parse --git-common-dir`, or your path is already under `.worktrees/<name>`).
2. If you are in the main checkout, create (or reuse) a worktree for this thread before your first edit or write:
   ```sh
   ./scripts/worktree.sh create <short-task-slug>
   ```
   This creates `.worktrees/<short-task-slug>` on branch `wt/<short-task-slug>` from `HEAD` and prints its absolute path (e.g. `<repo-root>/.worktrees/<short-task-slug>`).
3. Perform **all** file edits (`edit_file`, `write_file`), `cargo` builds/tests, simulation runs, and `git` operations inside that worktree path:
   - Pass absolute paths inside `<repo-root>/.worktrees/<slug>/...` to file tools.
   - Run shell commands inside the worktree (`cd <worktree-path> && ...` or `git -C <worktree-path> ...`).
   - Do **not** run `git checkout`, `git switch`, `git reset`, or write files in the main checkout.

## 3. Enforcement
- `.agents/hooks.json` enforces this rule with a `PreToolUse` hook that blocks `edit_file` / `write_file` targeting the main checkout outside `.worktrees/<name>/`.
- Artifacts written outside the repository (such as `<appDataDir>/brain/...` or `/tmp/...`) are unaffected.

## 4. Subagents and Swarms
- When delegating write tasks via `invoke_subagent` or `/swarm`, use an isolated workspace (`Workspace: "branch"` or `"share"`) or give each worker its own `.worktrees/<slug>` directory.

## 5. Finishing Up
- Report your worktree path and branch name (`wt/<slug>`) in your final summary so the user can review, test, or merge it.
- Do **not** merge into `master` or remove the worktree (`./scripts/worktree.sh remove <slug>`) unless the user asks.
