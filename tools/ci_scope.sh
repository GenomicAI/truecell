#!/usr/bin/env bash
# What a push to main still has to test: prints none, docs or full.
#
#   none  these exact files passed the whole CI run of their pull request
#   docs  the push changed documentation only
#   full  anything else, and whenever this script cannot tell
#
# Usage: ci_scope.sh <commit main was at before the push>
# Needs a full clone, GITHUB_REPOSITORY, and a GH_TOKEN that can read Actions runs.
set -uo pipefail
before=${1:-}

# A merge whose files are those of the branch it merged: nothing new came from main.
if branch=$(git rev-parse --quiet --verify 'HEAD^2') && git diff --quiet HEAD "$branch"; then
  runs="repos/$GITHUB_REPOSITORY/actions/workflows/ci.yml/runs"
  passed=$(gh api "$runs?head_sha=$branch&event=pull_request&status=success" --jq .total_count)
  if [[ $passed =~ ^[1-9][0-9]*$ ]]; then
    echo none
    exit
  fi
fi

# --no-renames: a module moved into docs/ is also a module removed from truecell/.
if changed=$(git diff --name-only --no-renames "$before" HEAD) &&
   ! grep -qvE '^(docs/.*|.*\.md|mkdocs\.yml|CITATION\.cff)$' <<<"$changed"; then
  echo docs
  exit
fi

echo full
