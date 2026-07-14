#!/usr/bin/env bash
# Downloads the 8 FIA 2026 Formula 1 regulation PDFs this project ingests.
#
# The PDFs are © FIA and are NOT redistributed in this repo — this script
# fetches them from the FIA's own hosts. Only notebook 01 (ingestion) needs
# them; everything else runs off the committed data/processed/ chunk files.
#
# Usage:  bash data/raw/download_regulations.sh   (run from the repo root OR this dir)
set -euo pipefail
cd "$(dirname "$0")"
UA="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/126.0"

fetch () {  # fetch <output-name> <url>
  echo "→ $1"
  curl -fsSL -A "$UA" -o "$1" "$2"
  # sanity check: must be a real PDF, not an HTML error page
  case "$(file -b --mime-type "$1")" in
    application/pdf) ;;
    *) echo "  ✗ not a PDF (host may have moved the file) — check $2"; rm -f "$1"; exit 1;;
  esac
}

# fia.com sits behind Cloudflare and 403s scripts; api.fia.com and the
# statsf1.com mirror serve the same documents without the wall.
fetch fia_2026_sporting_regulations.pdf                  "https://www.statsf1.com/reglement/sportif.pdf"
fetch fia_2026_technical_regulations.pdf                 "https://www.statsf1.com/reglement/technique.pdf"
fetch fia_2026_general_regulatory_provisions.pdf         "https://www.statsf1.com/reglement/general.pdf"
fetch fia_2026_power_unit_sporting_regulations.pdf       "https://api.fia.com/sites/default/files/fia_2026_formula_1_sporting_regulations_pu_-_issue_5_-_2024-03-29_0.pdf"
fetch fia_2026_power_unit_technical_regulations.pdf      "https://api.fia.com/sites/default/files/fia_2026_formula_1_technical_regulations_pu_-_issue_7_-_2024-06-11_1.pdf"
fetch fia_2026_operational_regulations.pdf               "https://api.fia.com/sites/default/files/fia_2026_f1_regulations_-_section_f_operational_-_iss01_-_2024-12-11.pdf"
fetch fia_2026_financial_regulations_f1_teams.pdf        "https://api.fia.com/system/files/documents/fia_2026_f1_regulations_-_section_d_financial_regulations_-_f1_teams_iss_04_-_2025-12-10_0.pdf"
fetch fia_2026_financial_regulations_pu_manufacturers.pdf "https://api.fia.com/system/files/documents/fia_2026_f1_regulations_-_section_e_financial_-_pu_manufacturers_-_iss_04_-_2026-04-28.pdf"

echo "✓ all 8 regulation PDFs downloaded into $(pwd)"
