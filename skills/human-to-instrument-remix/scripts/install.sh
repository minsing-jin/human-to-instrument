#!/usr/bin/env bash
set -euo pipefail

SKILL_NAME="human-to-instrument-remix"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SRC_DIR="$REPO_ROOT/skills/$SKILL_NAME"
# Install into omp native (~/.omp/agent/skills), universal (~/.agents/skills for Codex & Gemini CLI), and Claude Code (~/.claude/skills)
mkdir -p "$HOME/.omp/agent/skills" "$HOME/.agents/skills" "$HOME/.claude/skills"
ln -sfn "$SRC_DIR" "$HOME/.omp/agent/skills/$SKILL_NAME"
ln -sfn "$SRC_DIR" "$HOME/.agents/skills/$SKILL_NAME"
ln -sfn "$SRC_DIR" "$HOME/.claude/skills/$SKILL_NAME"

echo "Installed $SKILL_NAME across all 4 agent ecosystems:"
echo "  - omp (native):       $HOME/.omp/agent/skills/$SKILL_NAME -> $SRC_DIR"
echo "  - Codex / Gemini CLI: $HOME/.agents/skills/$SKILL_NAME -> $SRC_DIR"
echo "  - Claude Code:        $HOME/.claude/skills/$SKILL_NAME -> $SRC_DIR"
echo ""
echo "Usage:"
echo "  - omp:        /skill:$SKILL_NAME"
echo "  - Codex:      \$$SKILL_NAME"
echo "  - Claude:     /$SKILL_NAME"
echo "  - Gemini CLI: automatically activated via SKILL.md"
echo ""
echo "Optional MCP server registration:"
echo "  claude mcp add human-to-instrument -- $REPO_ROOT/.venv/bin/h2i-mcp"
