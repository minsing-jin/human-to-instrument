#!/usr/bin/env bash
set -euo pipefail

SKILL_NAME="human-to-instrument-remix"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC_DIR="$REPO_ROOT/skills/$SKILL_NAME"

# Install into universal .agents/skills (OpenAI Codex + Gemini CLI) and symlink for Claude Code (.claude/skills)
mkdir -p "$HOME/.agents/skills" "$HOME/.claude/skills"
ln -sfn "$SRC_DIR" "$HOME/.agents/skills/$SKILL_NAME"
ln -sfn "$SRC_DIR" "$HOME/.claude/skills/$SKILL_NAME"

echo "Installed $SKILL_NAME:"
echo "  - Codex / Gemini CLI: $HOME/.agents/skills/$SKILL_NAME -> $SRC_DIR"
echo "  - Claude Code:        $HOME/.claude/skills/$SKILL_NAME -> $SRC_DIR"
echo ""
echo "To register MCP server in Claude Code:"
echo "  claude mcp add human-to-instrument -- $REPO_ROOT/.venv/bin/h2i-mcp"
