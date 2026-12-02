#!/bin/bash
# Rebuild, validate and render the deck. Usage: ./rebuild.sh
cd "$(dirname "$0")"
SCR=/private/tmp/claude-501/-Users-robertzhang-Documents-GitHub-aihw-atalla-models/43002a6e-c4c9-42dc-946d-da035146a080/scratchpad
export PPTX_SKILL_DIR="/Users/robertzhang/Library/Application Support/Claude/local-agent-mode-sessions/skills-plugin/db343580-d750-4a4a-a61b-b14a7d1dc47b/3fa6fe0a-69b2-48af-8586-232bca9976c2/skills/pptx" NODE_PATH=$SCR/nodeenv/node_modules
node build_deck.js | tail -1 && python3 "$PPTX_SKILL_DIR/scripts/office/validate.py" SB_Design_Review_FA26.pptx | tail -1
python3 "$PPTX_SKILL_DIR/scripts/office/soffice.py" --headless --convert-to pdf SB_Design_Review_FA26.pptx >/dev/null 2>&1
rm -f slide-*.jpg grid*.jpg; pdftoppm -jpeg -r 50 SB_Design_Review_FA26.pdf slide
python3 "$PPTX_SKILL_DIR/scripts/thumbnail.py" SB_Design_Review_FA26.pptx grid | tail -3
