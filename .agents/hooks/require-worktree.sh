#!/usr/bin/env bash
set -euo pipefail

# PreToolUse hook: blocks edit/write tool calls targeting the main checkout
# outside <main-repo-root>/.worktrees/<name>/ so parallel agy threads never
# clobber each other.

if [[ "${AGY_ALLOW_MAIN_CHECKOUT:-0}" == "1" ]]; then
  printf '{"decision":"allow"}\n'
  exit 0
fi

payload="$(cat)"

if ! command -v jq >/dev/null 2>&1; then
  printf '{"decision":"allow"}\n'
  exit 0
fi

target_path="$(printf '%s' "$payload" | jq -r '.toolCall.args.Path // .toolCall.args.TargetFile // .toolCall.args.path // ""')"
cwd="$(printf '%s' "$payload" | jq -r '.cwd // ""')"
conv_id="$(printf '%s' "$payload" | jq -r '.conversationId // ""')"

if [[ -z "$target_path" ]]; then
  printf '{"decision":"allow"}\n'
  exit 0
fi

# Make relative paths absolute against the agent's cwd.
if [[ "$target_path" != /* ]]; then
  if [[ -n "$cwd" ]]; then
    target_path="${cwd}/${target_path}"
  else
    target_path="${PWD}/${target_path}"
  fi
fi

# Lexically resolve `.` and `..` segments, then resolve physical symlinks on the
# deepest existing ancestor so non-existent new files and `..` traversals are
# normalized reliably without Python or GNU realpath.
normalize_path() {
  local raw="$1"
  local -a parts=()
  local seg
  local IFS='/'
  for seg in $raw; do
    if [[ -z "$seg" || "$seg" == "." ]]; then
      continue
    elif [[ "$seg" == ".." ]]; then
      if (( ${#parts[@]} > 0 )); then
        unset 'parts[${#parts[@]}-1]'
      fi
    else
      parts+=("$seg")
    fi
  done

  local lexical=""
  if (( ${#parts[@]} == 0 )); then
    lexical="/"
  else
    for seg in "${parts[@]}"; do
      lexical="${lexical}/${seg}"
    done
  fi

  local probe="$lexical"
  local suffix=""
  while [[ "$probe" != "/" && ! -d "$probe" ]]; do
    local base="${probe##*/}"
    suffix="/${base}${suffix}"
    probe="${probe%/*}"
    [[ -z "$probe" ]] && probe="/"
  done

  local phys
  phys="$(cd "$probe" 2>/dev/null && pwd -P || printf '%s' "$probe")"
  if [[ "$phys" == "/" ]]; then
    printf '%s' "${suffix:-/}"
  else
    printf '%s%s' "$phys" "$suffix"
  fi
}

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
git_common_dir="$(git -C "$script_dir" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)"
if [[ -z "$git_common_dir" ]]; then
  printf '{"decision":"allow"}\n'
  exit 0
fi

main_root="$(dirname "$git_common_dir")"
main_root="$(cd "$main_root" && pwd -P)"
norm_target="$(normalize_path "$target_path")"

# Allow writes outside the main repository (e.g. brain artifacts, /tmp, sibling worktrees).
if [[ "$norm_target" != "$main_root" && "$norm_target" != "${main_root}/"* ]]; then
  printf '{"decision":"allow"}\n'
  exit 0
fi

rel="${norm_target#${main_root}/}"

# Allow writes inside a named worktree directory: .worktrees/<name>/<file...>
if [[ "$rel" =~ ^\.worktrees/[^/]+/.+ ]]; then
  printf '{"decision":"allow"}\n'
  exit 0
fi

short_id="my-task"
if [[ -n "$conv_id" ]]; then
  short_id="thread-$(printf '%s' "$conv_id" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]//g' | cut -c1-8)"
fi

reason="Direct edits to the main checkout (${main_root}) are blocked so concurrent agy threads do not clobber each other. Create or reuse a worktree first: ./scripts/worktree.sh create ${short_id} — then edit files and run commands inside ${main_root}/.worktrees/${short_id}/."
jq -cn --arg reason "$reason" '{"decision":"deny","reason":$reason}'
