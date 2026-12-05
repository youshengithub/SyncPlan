#!/usr/bin/env python3
"""Regenerate action_chains PDF with the unified layout."""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
from visualize_chains import (load_chain_log, load_step_history, build_chains,
                               render_chains_pdf, generate_chains_from_history)

result_dir = sys.argv[1] if len(sys.argv) > 1 else \
    '/path/to/workspace/Adaptive-ToM/overcooked/results/full_replan_40step/syncplan_director_vs_syncplan_director_qwen3-4b/0'

# Load step history (.json or .jsonl)
for ext in ['syncplan_step_history.json', 'syncplan_step_history.jsonl']:
    step_path = os.path.join(result_dir, ext)
    if os.path.exists(step_path):
        break

if step_path.endswith('.json'):
    step_hist = json.load(open(step_path))
else:
    step_hist = []
    for line in open(step_path):
        if line.strip():
            step_hist.append(json.loads(line))
print(f"📖 Loaded {len(step_hist)} steps")

# Load chain log
all_entries = []
for f in ['agent_0_chains.jsonl', 'agent_1_chains.jsonl']:
    p = os.path.join(result_dir, f)
    if os.path.exists(p):
        for line in open(p):
            if line.strip():
                all_entries.append(json.loads(line))

if not all_entries:
    p = os.path.join(result_dir, 'chain_log.jsonl')
    if os.path.exists(p):
        for line in open(p):
            if line.strip():
                all_entries.append(json.loads(line))

if all_entries:
    chains_obj = build_chains(all_entries)
else:
    print("⚠️  No chain log found, reconstructing from step history...")
    raw = generate_chains_from_history(step_hist)
    chains_obj = build_chains(raw)

print(f"🔗 Built {len(chains_obj)} chains")

pdf_path = os.path.join(result_dir, 'action_chains_unified.pdf')
render_chains_pdf(chains_obj, step_hist, pdf_path,
                  agent_names=['Player 1', 'Player 2'])
