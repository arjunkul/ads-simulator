#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/worktree.sh <command> [args...]

Manage per-thread git worktrees stored under <repo-root>/.worktrees/.

Commands:
  create [name] [base-ref]                 Create (or reuse) .worktrees/<slug> on branch wt/<slug>
                                           from <base-ref> (default: HEAD) and print its absolute path.
  launch [name] [base-ref] [-- agy-args..] Create (or reuse) worktree and launch `agy` inside it.
  list                                     List all git worktrees.
  remove <name> [--force] [--delete-branch]
                                           Remove .worktrees/<slug> (and optionally delete wt/<slug>).
  prune                                    Run `git worktree prune`.
EOF
}

sanitize_slug() {
  local raw="$1"
  local cleaned
  cleaned="$(printf '%s' "$raw" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9._-]+/-/g; s/^-+//; s/-+$//; s/-{2,}/-/g')"
  if [[ -z "$cleaned" || "$cleaned" == "." || "$cleaned" == ".." ]]; then
    echo "Error: invalid worktree name '$raw'" >&2
    exit 1
  fi
  printf '%s' "$cleaned"
}

main_repo_root() {
  local common_dir
  common_dir="$(git rev-parse --path-format=absolute --git-common-dir)"
  dirname "$common_dir"
}

generate_default_slug() {
  local ts rand
  ts="$(date +%Y%m%d-%H%M%S)"
  rand="$(LC_ALL=C tr -dc 'a-z0-9' </dev/urandom | head -c 4 || true)"
  printf 'thread-%s-%s' "$ts" "${rand:-0000}"
}

cmd_create() {
  local raw_name="${1:-}"
  local base_ref="${2:-HEAD}"
  local slug
  if [[ -n "$raw_name" ]]; then
    slug="$(sanitize_slug "$raw_name")"
  else
    slug="$(generate_default_slug)"
  fi

  local root wt_dir branch
  root="$(main_repo_root)"
  wt_dir="${root}/.worktrees/${slug}"
  branch="wt/${slug}"

  mkdir -p "${root}/.worktrees"

  if [[ -d "$wt_dir" ]]; then
    if git -C "$wt_dir" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
      printf '%s\n' "$wt_dir"
      return 0
    fi
    echo "Error: '$wt_dir' already exists and is not a git worktree" >&2
    exit 1
  fi

  if git -C "$root" show-ref --verify --quiet "refs/heads/${branch}"; then
    git -C "$root" worktree add "$wt_dir" "$branch" >&2
  else
    git -C "$root" worktree add -b "$branch" "$wt_dir" "$base_ref" >&2
  fi

  printf '%s\n' "$wt_dir"
}

cmd_launch() {
  local raw_name=""
  local base_ref="HEAD"
  local -a agy_args=()

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --)
        shift
        agy_args=("$@")
        break
        ;;
      *)
        if [[ -z "$raw_name" ]]; then
          raw_name="$1"
        elif [[ "$base_ref" == "HEAD" ]]; then
          base_ref="$1"
        else
          echo "Error: unexpected argument '$1' (pass agy flags after '--')" >&2
          exit 1
        fi
        shift
        ;;
    esac
  done

  local wt_dir
  wt_dir="$(cmd_create "$raw_name" "$base_ref")"
  cd "$wt_dir"
  exec agy "${agy_args[@]}"
}

cmd_list() {
  local root
  root="$(main_repo_root)"
  git -C "$root" worktree list
}

cmd_remove() {
  if [[ $# -lt 1 ]]; then
    echo "Error: remove requires <name>" >&2
    usage >&2
    exit 1
  fi

  local slug force=0 delete_branch=0
  slug="$(sanitize_slug "$1")"
  shift

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --force|-f) force=1 ;;
      --delete-branch|-d) delete_branch=1 ;;
      *)
        echo "Error: unknown option '$1'" >&2
        exit 1
        ;;
    esac
    shift
  done

  local root wt_dir branch
  root="$(main_repo_root)"
  wt_dir="${root}/.worktrees/${slug}"
  branch="wt/${slug}"

  if [[ "$force" -eq 1 ]]; then
    git -C "$root" worktree remove --force "$wt_dir"
  else
    git -C "$root" worktree remove "$wt_dir"
  fi

  if [[ "$delete_branch" -eq 1 ]]; then
    if [[ "$force" -eq 1 ]]; then
      git -C "$root" branch -D "$branch"
    else
      git -C "$root" branch -d "$branch"
    fi
  fi
}

cmd_prune() {
  local root
  root="$(main_repo_root)"
  git -C "$root" worktree prune
}

main() {
  local cmd="${1:-}"
  case "$cmd" in
    create) shift; cmd_create "$@" ;;
    launch) shift; cmd_launch "$@" ;;
    list) shift; cmd_list "$@" ;;
    remove|rm) shift; cmd_remove "$@" ;;
    prune) shift; cmd_prune "$@" ;;
    -h|--help|"") usage ;;
    *)
      echo "Error: unknown command '$cmd'" >&2
      usage >&2
      exit 1
      ;;
  esac
}

main "$@"
