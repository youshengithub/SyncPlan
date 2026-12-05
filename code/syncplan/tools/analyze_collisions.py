#!/usr/bin/env python3
"""
Analyze SyncPlan step history to find steps where both players are sent to the same location
or assigned to interact with the same facility in the same loop iteration.
"""
import json
import re
import sys

result_dir = sys.argv[1] if len(sys.argv) > 1 else \
    '/path/to/workspace/Adaptive-ToM/overcooked/results/full_replan_40step/syncplan_director_vs_syncplan_director_qwen3-4b/0'

# Load step history
import os
for ext in ['syncplan_step_history.json', 'syncplan_step_history.jsonl']:
    step_path = os.path.join(result_dir, ext)
    if os.path.exists(step_path):
        break

if step_path.endswith('.json'):
    with open(step_path) as f:
        step_hist = json.load(f)
else:
    step_hist = []
    with open(step_path) as f:
        for line in f:
            if line.strip():
                step_hist.append(json.loads(line))

print(f"📖 Loaded {len(step_hist)} steps\n")

# Parse target location from action text
def extract_target(action_text):
    """Extract target cell coordinate from action text."""
    m = re.search(r'move to \((\d+),\s*(\d+)\)', action_text)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    m = re.search(r'stay at \((\d+),\s*(\d+)\)', action_text)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    return None

def extract_facility(action_text):
    """Extract facility name from action text (from bracket annotations or interact)."""
    # Check for interact action
    m = re.search(r'interact with (.+)', action_text)
    if m:
        return m.group(1).strip()
    # Check for move action with facility annotations
    facilities = re.findall(r'can interact with (\w[\w\s]+\d*)', action_text)
    return facilities  # list of reachable facilities

def extract_subtask_target(subtask_text):
    """Extract the target facility/location from a subtask description."""
    if not subtask_text:
        return None
    # "fetch onion from Onion Dispenser 1" → "Onion Dispenser 1"
    m = re.search(r'(?:from|to|into|onto|at)\s+(.+)', subtask_text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return subtask_text.strip()


print("=" * 90)
print("ANALYSIS: Steps where both players target the SAME CELL")
print("=" * 90)

same_cell_steps = []
for step_data in step_hist:
    step_num = step_data.get("step", "?")
    actions = step_data.get("actions", [])
    if len(actions) < 2:
        continue
    
    t0 = extract_target(actions[0])
    t1 = extract_target(actions[1])
    
    if t0 and t1 and t0 == t1:
        same_cell_steps.append(step_data)
        ct = step_data.get("correction_type", "normal")
        fv = step_data.get("fv", [1, 1])
        parsed = step_data.get("parsed", {})
        p1_task = parsed.get("player1_task", "?")
        p2_task = parsed.get("player2_task", "?")
        
        print(f"\n🚨 Step {step_num} [correction={ct}, FV={fv}]")
        print(f"   Player 1 action: {actions[0]}")
        print(f"   Player 2 action: {actions[1]}")
        print(f"   → BOTH going to cell {t0}!")
        print(f"   P1 subtask: {p1_task}")
        print(f"   P2 subtask: {p2_task}")

if not same_cell_steps:
    print("\n✅ No steps found where both players move to the exact same cell.")

print(f"\nTotal same-cell collision steps: {len(same_cell_steps)}/{len(step_hist)}")


print("\n" + "=" * 90)
print("ANALYSIS: Steps where both players target the SAME FACILITY")
print("=" * 90)

same_facility_steps = []
for step_data in step_hist:
    step_num = step_data.get("step", "?")
    parsed = step_data.get("parsed", {})
    p1_task = parsed.get("player1_task", "")
    p2_task = parsed.get("player2_task", "")
    
    if not p1_task or not p2_task:
        continue
    
    t1 = extract_subtask_target(p1_task)
    t2 = extract_subtask_target(p2_task)
    
    if t1 and t2 and t1.lower() == t2.lower():
        same_facility_steps.append(step_data)
        actions = step_data.get("actions", [])
        ct = step_data.get("correction_type", "normal")
        fv = step_data.get("fv", [1, 1])
        
        print(f"\n⚠️  Step {step_num} [correction={ct}, FV={fv}]")
        print(f"   P1 subtask: {p1_task}")
        print(f"   P2 subtask: {p2_task}")
        print(f"   → BOTH targeting: {t1}")
        if len(actions) >= 2:
            print(f"   P1 action: {actions[0]}")
            print(f"   P2 action: {actions[1]}")

if not same_facility_steps:
    print("\n✅ No steps found where both players target the same facility.")

print(f"\nTotal same-facility steps: {len(same_facility_steps)}/{len(step_hist)}")


print("\n" + "=" * 90)
print("ANALYSIS: Consecutive loops / repeated actions (stuck patterns)")
print("=" * 90)

# Detect consecutive steps where each agent repeats the same action
prev_actions = [None, None]
repeat_counts = [0, 0]
loop_events = []

for step_data in step_hist:
    step_num = step_data.get("step", "?")
    actions = step_data.get("actions", [])
    
    for agent_idx in range(min(2, len(actions))):
        action = actions[agent_idx]
        if action == prev_actions[agent_idx]:
            repeat_counts[agent_idx] += 1
        else:
            if repeat_counts[agent_idx] >= 2:
                loop_events.append({
                    "agent": agent_idx,
                    "action": prev_actions[agent_idx],
                    "repeat_count": repeat_counts[agent_idx] + 1,
                    "end_step": step_num - 1,
                })
            repeat_counts[agent_idx] = 0
        prev_actions[agent_idx] = action

# Check final
for agent_idx in range(2):
    if repeat_counts[agent_idx] >= 2:
        loop_events.append({
            "agent": agent_idx,
            "action": prev_actions[agent_idx],
            "repeat_count": repeat_counts[agent_idx] + 1,
            "end_step": step_hist[-1].get("step", "?"),
        })

for evt in loop_events:
    agent_name = f"Player {evt['agent'] + 1}"
    print(f"\n🔁 {agent_name}: repeated \"{evt['action']}\" for {evt['repeat_count']} consecutive steps (ending at step {evt['end_step']})")

if not loop_events:
    print("\n✅ No significant action repetition loops detected (threshold: 3+ consecutive identical actions)")


print("\n" + "=" * 90)
print("ANALYSIS: Detailed step-by-step action + subtask trace")  
print("=" * 90)

# Print a compact trace of all steps
for step_data in step_hist:
    step_num = step_data.get("step", "?")
    actions = step_data.get("actions", [])
    ct = step_data.get("correction_type", "normal")
    fv = step_data.get("fv", [1, 1])
    parsed = step_data.get("parsed", {})
    p1_task = parsed.get("player1_task", "")
    p2_task = parsed.get("player2_task", "")
    flags = step_data.get("flags", [])
    
    # Highlight problematic steps
    marker = ""
    a0 = actions[0] if len(actions) > 0 else "?"
    a1 = actions[1] if len(actions) > 1 else "?"
    t0 = extract_target(a0)
    t1 = extract_target(a1)
    if t0 and t1 and t0 == t1:
        marker = " 🚨COLLISION"
    
    ct_tag = f"[FIX]" if ct != "normal" else ""
    fv_tag = f"FV={fv}" if fv != [1, 1] else ""
    
    extra = " ".join([ct_tag, fv_tag, marker]).strip()
    if extra:
        extra = f" ({extra})"
    
    print(f"\nS{step_num:>2}{extra}")
    print(f"  P1: {a0}")
    print(f"      task: {p1_task}")
    print(f"  P2: {a1}")
    print(f"      task: {p2_task}")
    
    # Show notable flags
    for flag in flags:
        if 'DONE' in flag or 'PLAN' in flag or 'BREAK' in flag or 'CORRECT' in flag or 'LOOP' in flag:
            print(f"      🏁 {flag}")
