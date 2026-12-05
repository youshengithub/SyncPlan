#!/usr/bin/env python3
"""
SyncPlan Action Chain Visualizer
============================
Reads chain_log.jsonl and syncplan_step_history.jsonl from an experiment directory,
and generates a beautiful PDF showing:
  - Each agent's action chains as vertical sequences of boxes
  - Done steps in solid color, failed steps in red, cancelled steps in grey
  - Broken chains connected to successor chains via dashed lines
  - Summary metrics at the bottom

Usage:
    python visualize_chains.py <result_dir> [--output <output.pdf>]

Example:
    python visualize_chains.py results/syncplan_100step_v2/.../0/
"""

import json
import argparse
import os
import sys
from collections import defaultdict
from typing import List, Dict, Any, Tuple

# We use matplotlib for PDF generation — no heavy dependencies needed
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for PDF
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.patheffects as pe


# ============================================================
# Data Loading
# ============================================================

def load_chain_log(path: str) -> List[Dict]:
    """Load chain_log.jsonl."""
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries

def load_step_history(path: str) -> List[Dict]:
    """Load syncplan_step_history.jsonl."""
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


# ============================================================
# Data Processing — Build Chain Objects
# ============================================================

class ActionChain:
    """Represents one action chain for one agent."""
    def __init__(self, chain_id: str, agent: int, created_step: int,
                 source: str, goal: str, actions: List[str]):
        self.chain_id = chain_id
        self.agent = agent
        self.created_step = created_step
        self.source = source  # "infer" or "correct"
        self.goal = goal
        self.actions = actions  # planned actions
        self.step_log: List[Dict] = []  # {pointer, planned, executed, match, status, step}
        self.break_info = None  # {step, break_at, reason, cancelled}
        self.completed = False
        self.predecessor = None  # chain_id of predecessor
        self.successor = None   # chain_id of successor


def build_chains(chain_log: List[Dict]) -> Dict[str, ActionChain]:
    """Build ActionChain objects from the flat log.
    
    Supports two data formats:
    1. Legacy format: "actions", "step" event, "complete" event
    2. SyncPlanAgent format: "subtasks", "subtask_done" event, "chain_complete" event
    """
    chains: Dict[str, ActionChain] = {}

    # Track per-chain subtask completion order for building step_log
    chain_done_counter: Dict[str, int] = {}  # chain_id → number of subtasks done so far

    for entry in chain_log:
        event = entry["event"]
        cid = entry.get("chain_id", "")

        if event == "create":
            # Support both "actions" (legacy) and "subtasks" (SyncPlanAgent) field names
            actions = entry.get("subtasks") or entry.get("actions") or []
            # Use first subtask as goal if no explicit goal
            goal = entry.get("goal", "")
            if not goal and actions:
                goal = f"Complete {len(actions)} subtasks"

            chain = ActionChain(
                chain_id=cid,
                agent=entry["agent"],
                created_step=entry["step"],
                source=entry.get("source", "infer"),
                goal=goal,
                actions=actions,
            )
            chain.predecessor = entry.get("predecessor")
            # Link predecessor's successor
            if chain.predecessor and chain.predecessor in chains:
                chains[chain.predecessor].successor = cid
            chains[cid] = chain
            chain_done_counter[cid] = 0

        elif event == "step":
            # Legacy format: explicit step events with pointer
            if cid in chains:
                chains[cid].step_log.append({
                    "pointer": entry.get("pointer", 0),
                    "planned": entry.get("planned_action", ""),
                    "executed": entry.get("executed_action", ""),
                    "match": entry.get("match", False),
                    "status": entry.get("status", "done"),
                    "step": entry.get("step", 0),
                })

        elif event == "subtask_done":
            # SyncPlanAgent format: a subtask was completed and popped
            if cid in chains:
                subtask_name = entry.get("subtask", "")
                step_num = entry.get("step", 0)
                chain = chains[cid]
                
                # Find the matching index in the original actions list by name
                # (handles out-of-order log entries correctly)
                pointer = -1
                for idx, act in enumerate(chain.actions):
                    if act == subtask_name:
                        # Make sure we haven't already logged this index
                        already_logged = any(sl["pointer"] == idx for sl in chain.step_log)
                        if not already_logged:
                            pointer = idx
                            break
                
                # If exact match not found, try fuzzy match (subtask name may differ slightly)
                if pointer == -1:
                    for idx, act in enumerate(chain.actions):
                        already_logged = any(sl["pointer"] == idx for sl in chain.step_log)
                        if not already_logged:
                            # Check if either is a substring of the other
                            if subtask_name.lower() in act.lower() or act.lower() in subtask_name.lower():
                                pointer = idx
                                break
                
                # Last resort: use sequential counter
                if pointer == -1:
                    pointer = chain_done_counter.get(cid, 0)
                
                chain.step_log.append({
                    "pointer": pointer,
                    "planned": subtask_name,
                    "executed": subtask_name,
                    "match": True,
                    "status": "done",
                    "step": step_num,
                })
                chain_done_counter[cid] = max(chain_done_counter.get(cid, 0), pointer + 1)

        elif event == "break":
            if cid in chains:
                done_so_far = chain_done_counter.get(cid, 0)
                cancelled = entry.get("cancelled_actions") or entry.get("remaining_subtasks") or []
                chains[cid].break_info = {
                    "step": entry.get("step", 0),
                    "break_at": entry.get("break_at", done_so_far),
                    "reason": entry.get("reason", ""),
                    "cancelled": cancelled,
                }

        elif event in ("complete", "chain_complete"):
            if cid in chains:
                chains[cid].completed = True

    return chains


# ============================================================
# PDF Rendering
# ============================================================

# Color palette
COLORS = {
    "done":      "#4CAF50",   # Green — successfully executed
    "done_text": "#FFFFFF",
    "failed":    "#F44336",   # Red — action failed (infeasible)
    "failed_text": "#FFFFFF",
    "cancelled": "#BDBDBD",   # Grey — cancelled (never executed)
    "cancelled_text": "#757575",
    "chain_bg_infer":   "#E3F2FD",  # Light blue background for infer chains
    "chain_bg_correct": "#FFF3E0",  # Light orange background for correct chains
    "chain_border_infer":  "#1976D2",
    "chain_border_correct":"#E65100",
    "break_line": "#F44336",  # Red dashed line for breaks
    "link_line":  "#9E9E9E",  # Grey dashed line for predecessor link
    "agent0":    "#1565C0",   # Blue for Agent 0
    "agent1":    "#C62828",   # Red for Agent 1
}

BOX_W = 0.85      # Width of action box
BOX_H = 0.28      # Height of action box (taller for readability)
BOX_GAP = 0.03    # Vertical gap between boxes
CHAIN_PAD = 0.10  # Padding inside chain container
CHAIN_GAP_X = 0.12 # Horizontal gap between chains
AGENT_GAP_X = 5.0 # Horizontal gap between agents
HEADER_H = 0.30   # Chain header height


def truncate_text(text: str, max_len: int = 30) -> str:
    """Truncate long text with ellipsis."""
    if len(text) <= max_len:
        return text
    return text[:max_len - 2] + ".."


def get_action_status(chain: ActionChain, idx: int) -> str:
    """Determine the status of action at index idx in the chain."""
    # Check step_log for this pointer
    for sl in chain.step_log:
        if sl["pointer"] == idx:
            return sl["status"]  # "done" or "failed"

    # Check if it was cancelled (break happened at or before this index)
    if chain.break_info and idx >= chain.break_info["break_at"]:
        return "cancelled"

    # If chain completed and this index was within, it's done
    if chain.completed and idx < len(chain.actions):
        return "done"

    # If not yet reached
    return "pending"


def get_action_step(chain: ActionChain, idx: int) -> int:
    """Get the actual step number when action at idx was executed."""
    for sl in chain.step_log:
        if sl["pointer"] == idx:
            return sl["step"]
    return -1


def _draw_single_chain(ax, chain, chains_dict, chain_dims, x_left, y_top):
    """Draw a single chain box at (x_left, y_top). Returns position info dict."""
    cid = chain.chain_id
    cw, ch = chain_dims[cid]

    # Chain container box
    bg_color = COLORS["chain_bg_infer"] if chain.source == "infer" else COLORS["chain_bg_correct"]
    border_color = COLORS["chain_border_infer"] if chain.source == "infer" else COLORS["chain_border_correct"]

    container = FancyBboxPatch(
        (x_left, y_top - ch), cw, ch,
        boxstyle="round,pad=0.03",
        facecolor=bg_color, edgecolor=border_color,
        linewidth=0.8, alpha=0.9
    )
    ax.add_patch(container)

    # Chain header
    header_y = y_top - CHAIN_PAD - HEADER_H / 2
    src_label = "[I]" if chain.source == "infer" else "[C]"
    header_text = f"{src_label} {cid} (S{chain.created_step})"
    ax.text(x_left + cw / 2, header_y, header_text,
            ha="center", va="center", fontsize=5, fontweight="bold",
            color=border_color)

    # Goal subtitle
    if chain.goal:
        goal_text = truncate_text(chain.goal, 18)
        ax.text(x_left + cw / 2, header_y - 0.12, goal_text,
                ha="center", va="center", fontsize=3.5, fontstyle="italic",
                color="#666666")

    # ── Draw action boxes ──
    y_cursor = y_top - CHAIN_PAD - HEADER_H - 0.15
    action_positions = []

    for act_idx, action_text in enumerate(chain.actions):
        status = get_action_status(chain, act_idx)
        exec_step = get_action_step(chain, act_idx)

        if status == "done":
            bg = COLORS["done"]; tc = COLORS["done_text"]
        elif status == "failed":
            bg = COLORS["failed"]; tc = COLORS["failed_text"]
        elif status == "cancelled":
            bg = COLORS["cancelled"]; tc = COLORS["cancelled_text"]
        else:
            bg = "#FFFFFF"; tc = "#333333"

        bx = x_left + CHAIN_PAD
        by = y_cursor - BOX_H
        action_positions.append((bx + BOX_W / 2, by + BOX_H / 2))

        box = FancyBboxPatch(
            (bx, by), BOX_W, BOX_H,
            boxstyle="round,pad=0.02",
            facecolor=bg, edgecolor="#424242" if status != "cancelled" else "#9E9E9E",
            linewidth=0.4, alpha=0.95 if status != "cancelled" else 0.5,
        )
        ax.add_patch(box)

        display_text = action_text
        # Auto-size font — larger for readability
        if len(display_text) > 32:
            fs = 3.0
        elif len(display_text) > 26:
            fs = 3.3
        elif len(display_text) > 20:
            fs = 3.6
        elif len(display_text) > 14:
            fs = 4.0
        else:
            fs = 4.5
        ax.text(bx + BOX_W / 2, by + BOX_H / 2, display_text,
                ha="center", va="center", fontsize=fs,
                color=tc, fontweight="bold" if status == "done" else "normal",
                alpha=1.0 if status != "cancelled" else 0.5)

        if exec_step > 0:
            ax.text(bx + BOX_W + 0.02, by + BOX_H / 2,
                    f"S{exec_step}", ha="left", va="center",
                    fontsize=3, color="#888888")

        if (chain.break_info and act_idx == chain.break_info["break_at"]
                and status != "done"):
            ax.text(bx - 0.04, by + BOX_H / 2, "✖",
                    ha="right", va="center", fontsize=6,
                    fontweight="bold", color=COLORS["failed"])

        if act_idx > 0:
            prev_x, prev_y = action_positions[act_idx - 1]
            prev_by = prev_y - BOX_H / 2
            line_style = "-" if status != "cancelled" else ":"
            line_color = "#424242" if status != "cancelled" else "#BDBDBD"
            ax.plot([bx + BOX_W / 2, bx + BOX_W / 2],
                    [prev_by, by + BOX_H],
                    linestyle=line_style, color=line_color,
                    linewidth=0.5, alpha=0.6)

        y_cursor -= (BOX_H + BOX_GAP)

    # Find the break position for BREAK arrow start point
    break_action_pos = None
    if chain.break_info:
        brk_idx = chain.break_info["break_at"]
        # Use the last done subtask before break_at, or break_at itself
        # Find the last completed subtask
        last_done_idx = -1
        for sl in chain.step_log:
            if sl["status"] == "done" and sl["pointer"] > last_done_idx:
                last_done_idx = sl["pointer"]
        if last_done_idx >= 0 and last_done_idx < len(action_positions):
            break_action_pos = action_positions[last_done_idx]
        elif brk_idx < len(action_positions):
            break_action_pos = action_positions[brk_idx]

    return {
        "x_center": x_left + cw / 2,
        "y_top": y_top,
        "y_bottom": y_cursor + BOX_GAP,
        "action_positions": action_positions,
        "break_action_pos": break_action_pos,
    }


def render_chains_pdf(chains: Dict[str, ActionChain],
                      step_history: List[Dict],
                      output_path: str,
                      agent_names: List[str] = None):
    """Render the full chain visualization as a multi-page PDF.
    
    Layout: TWO ROWS on ONE page — compact, no wasted space.
      - Top row: Player 1's chains (left → right, each chain height = its own content)
      - Bottom row: Player 2's chains
      - BREAK arrows start from the last completed subtask.
    """

    if not agent_names:
        agent_names = ["Player 1", "Player 2"]

    # Group chains by agent
    agent_chains: Dict[int, List[ActionChain]] = defaultdict(list)
    for c in chains.values():
        agent_chains[c.agent].append(c)

    for agent_idx in agent_chains:
        agent_chains[agent_idx].sort(key=lambda c: c.created_step)

    num_agents = max(agent_chains.keys()) + 1 if agent_chains else 2

    # Compute each chain's dimensions — height depends on its own subtask count
    chain_dims = {}
    for cid, chain in chains.items():
        n_actions = len(chain.actions)
        h = HEADER_H + n_actions * (BOX_H + BOX_GAP) + CHAIN_PAD * 2
        w = BOX_W + CHAIN_PAD * 2
        chain_dims[cid] = (w, h)

    # Per-agent: max height (for background band) and total width
    agent_max_h = {}
    agent_total_w = {}
    for agent_idx in range(num_agents):
        ac = agent_chains.get(agent_idx, [])
        if ac:
            agent_max_h[agent_idx] = max(chain_dims[c.chain_id][1] for c in ac)
            agent_total_w[agent_idx] = sum(chain_dims[c.chain_id][0] for c in ac) + \
                                       CHAIN_GAP_X * (len(ac) - 1)
        else:
            agent_max_h[agent_idx] = 1.5
            agent_total_w[agent_idx] = BOX_W + CHAIN_PAD * 2

    total_w = max(agent_total_w.values()) + 0.3
    ROW_GAP = 0.5   # tight gap between rows
    LABEL_W = 0.6
    TITLE_H = 0.6
    LEGEND_H = 0.5

    total_h = TITLE_H + agent_max_h.get(0, 1.5) + ROW_GAP + agent_max_h.get(1, 1.5) + LEGEND_H + 0.4

    # ─── Create PDF ───
    with PdfPages(output_path) as pdf:
        fig_w = max(total_w + LABEL_W + 0.2, 6)
        fig_h = max(total_h, 2.5)
        fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h))
        ax.set_xlim(-LABEL_W - 0.2, total_w + 0.3)
        ax.set_ylim(-LEGEND_H - 0.3, total_h - LEGEND_H + 0.1)
        ax.axis("off")

        # Title — compact, at very top
        title_y = total_h - LEGEND_H - 0.1
        ax.text(total_w / 2, title_y, "SyncPlan Action Chains",
                ha="center", va="center", fontsize=11, fontweight="bold",
                color="#333333")

        # Row tops: each row starts right below title / previous row
        row_top = {}
        row_top[0] = title_y - TITLE_H * 0.4
        row_top[1] = row_top[0] - agent_max_h[0] - ROW_GAP

        all_chain_positions = {}

        for agent_idx in range(num_agents):
            ac = agent_chains.get(agent_idx, [])
            color = COLORS["agent0"] if agent_idx == 0 else COLORS["agent1"]
            name = agent_names[agent_idx] if agent_idx < len(agent_names) else f"Agent {agent_idx}"
            row_h = agent_max_h[agent_idx]
            rt = row_top[agent_idx]

            # Agent name label (vertical, left side)
            ax.text(-LABEL_W + 0.05, rt - row_h / 2, name,
                    ha="center", va="center", fontsize=7, fontweight="bold",
                    color=color, rotation=90)

            # Light background band
            region = FancyBboxPatch(
                (-0.05, rt - row_h - 0.04), total_w + 0.08, row_h + 0.08,
                boxstyle="round,pad=0.03",
                facecolor=color, edgecolor=color,
                linewidth=0.2, alpha=0.05
            )
            ax.add_patch(region)

            # Draw chains left to right — each chain uses its own height, top-aligned
            x_cursor = 0
            for chain in ac:
                cid = chain.chain_id
                cw, ch = chain_dims[cid]
                # Top-aligned: all chains start at row_top
                pos = _draw_single_chain(ax, chain, chains, chain_dims,
                                         x_cursor, rt)
                all_chain_positions[cid] = pos
                x_cursor += cw + CHAIN_GAP_X

        # ── Draw BREAK arrows ──
        for cid, chain in chains.items():
            if chain.predecessor and chain.predecessor in all_chain_positions and cid in all_chain_positions:
                pred_pos = all_chain_positions[chain.predecessor]
                curr_pos = all_chain_positions[cid]
                pred_chain = chains.get(chain.predecessor)

                if pred_pos["break_action_pos"]:
                    start_x = pred_pos["break_action_pos"][0] + BOX_W / 2 + 0.02
                    start_y = pred_pos["break_action_pos"][1]
                else:
                    start_x = pred_pos["x_center"] + BOX_W / 2 + 0.02
                    start_y = pred_pos["y_bottom"]

                end_x = curr_pos["x_center"]
                end_y = curr_pos["y_top"] - CHAIN_PAD * 0.3

                dx = end_x - start_x
                if abs(dx) < 0.2:
                    rad = 0.3
                else:
                    rad = 0.12 if dx >= 0 else -0.12

                ax.annotate(
                    "", xy=(end_x, end_y), xytext=(start_x, start_y),
                    arrowprops=dict(
                        arrowstyle="->,head_width=0.06,head_length=0.04",
                        linestyle="dashed",
                        color=COLORS["break_line"],
                        linewidth=0.7,
                        connectionstyle=f"arc3,rad={rad}",
                    ),
                )
                mid_x = (start_x + end_x) / 2
                mid_y = (start_y + end_y) / 2
                if pred_chain and pred_chain.break_info:
                    reason_text = pred_chain.break_info.get("reason", "replan")
                else:
                    reason_text = "replan"
                ax.text(mid_x, mid_y + 0.03,
                        f"BREAK: {reason_text}",
                        ha="center", va="bottom", fontsize=4,
                        color=COLORS["break_line"], fontstyle="italic",
                        fontweight="bold",
                        path_effects=[pe.withStroke(linewidth=1.5, foreground="white")])

        # Legend — compact, at the bottom
        legend_y = -LEGEND_H + 0.1
        legend_items = [
            ("Done", COLORS["done"], "#424242"),
            ("Failed/Break", COLORS["failed"], "#424242"),
            ("Cancelled", COLORS["cancelled"], "#424242"),
            ("Pending", "#FFFFFF", "#424242"),
            ("Infer chain", COLORS["chain_bg_infer"], COLORS["chain_border_infer"]),
            ("Correct chain", COLORS["chain_bg_correct"], COLORS["chain_border_correct"]),
        ]
        legend_total_w = len(legend_items) * 1.1
        legend_x0 = (total_w - legend_total_w) / 2
        for i, (label, fc, ec) in enumerate(legend_items):
            lx = legend_x0 + i * 1.1
            rect = FancyBboxPatch((lx, legend_y - 0.06), 0.15, 0.12,
                                  boxstyle="round,pad=0.01",
                                  facecolor=fc, edgecolor=ec,
                                  linewidth=0.3)
            ax.add_patch(rect)
            ax.text(lx + 0.19, legend_y - 0.01, label,
                    ha="left", va="center", fontsize=4.5, color="#333333")

        plt.tight_layout(pad=0.3)
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ── Summary Page ──
        fig, ax = plt.subplots(1, 1, figsize=(10, 7))
        ax.axis("off")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 7)

        ax.text(5, 6.5, "SyncPlan Action Chain Summary", ha="center", va="center",
                fontsize=16, fontweight="bold")

        # Compute summary stats
        total_chains = len(chains)
        broken_chains = sum(1 for c in chains.values() if c.break_info)
        completed_chains = sum(1 for c in chains.values() if c.completed)
        total_actions_planned = sum(len(c.actions) for c in chains.values())
        total_actions_done = sum(
            sum(1 for sl in c.step_log if sl["status"] == "done")
            for c in chains.values()
        )
        total_actions_cancelled = sum(
            len(c.break_info["cancelled"]) if c.break_info else 0
            for c in chains.values()
        )

        # Chain survival rate
        survival_rates = []
        for c in chains.values():
            if len(c.actions) > 0:
                done_count = sum(1 for sl in c.step_log if sl["status"] == "done")
                survival_rates.append(done_count / len(c.actions))
        avg_csr = sum(survival_rates) / len(survival_rates) if survival_rates else 0

        # Per agent stats
        agent_stats = {}
        for agent_idx in range(num_agents):
            ac = agent_chains.get(agent_idx, [])
            agent_stats[agent_idx] = {
                "chains": len(ac),
                "broken": sum(1 for c in ac if c.break_info),
                "completed": sum(1 for c in ac if c.completed),
                "avg_len": sum(len(c.actions) for c in ac) / len(ac) if ac else 0,
            }

        # Total steps
        total_steps = len(step_history) if step_history else 0
        corrections = sum(1 for s in step_history if s.get("correction_type") == "replan")

        # Render table
        summary_lines = [
            f"Total Steps: {total_steps}",
            f"Total Chains: {total_chains}   (Completed: {completed_chains}, Broken: {broken_chains})",
            f"Total Actions Planned: {total_actions_planned}   (Executed: {total_actions_done}, Cancelled: {total_actions_cancelled})",
            f"Chain Survival Rate (CSR): {avg_csr:.1%}",
            f"Corrections: {corrections}/{total_steps} steps ({corrections/total_steps*100:.1f}%)" if total_steps > 0 else "Corrections: 0",
            "",
        ]

        for agent_idx in range(num_agents):
            name = agent_names[agent_idx] if agent_idx < len(agent_names) else f"Agent {agent_idx}"
            st = agent_stats.get(agent_idx, {})
            summary_lines.append(
                f"{name}: {st.get('chains',0)} chains "
                f"({st.get('completed',0)} completed, "
                f"{st.get('broken',0)} broken, "
                f"avg length: {st.get('avg_len',0):.1f})"
            )

        y = 5.8
        for line in summary_lines:
            ax.text(1, y, line, ha="left", va="center", fontsize=10,
                    fontfamily="monospace")
            y -= 0.45

        # CSR bar chart
        if agent_chains:
            ax_bar = fig.add_axes([0.15, 0.08, 0.7, 0.25])
            for agent_idx in range(num_agents):
                ac = agent_chains.get(agent_idx, [])
                if not ac:
                    continue
                rates = []
                labels = []
                for c in ac:
                    done_count = sum(1 for sl in c.step_log if sl["status"] == "done")
                    rate = done_count / len(c.actions) if c.actions else 0
                    rates.append(rate)
                    labels.append(c.chain_id)

                color = COLORS["agent0"] if agent_idx == 0 else COLORS["agent1"]
                name = agent_names[agent_idx] if agent_idx < len(agent_names) else f"Agent {agent_idx}"
                x_offset = agent_idx * 0.35
                x_pos = [i + x_offset for i in range(len(rates))]
                bars = ax_bar.bar(x_pos, rates, width=0.3, label=name,
                                  color=color, alpha=0.7, edgecolor="white")

            ax_bar.set_ylabel("Survival Rate", fontsize=8)
            ax_bar.set_xlabel("Chain ID", fontsize=8)
            ax_bar.set_title("Chain Survival Rate (CSR) per Chain", fontsize=9)
            ax_bar.set_ylim(0, 1.1)
            ax_bar.axhline(y=1.0, color="#BDBDBD", linestyle=":", linewidth=0.5)
            ax_bar.legend(fontsize=7)
            ax_bar.tick_params(labelsize=7)

            # Set x ticks
            all_labels = []
            for agent_idx in range(num_agents):
                for c in agent_chains.get(agent_idx, []):
                    if c.chain_id not in all_labels:
                        all_labels.append(c.chain_id)

        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ── Timeline Page — step-by-step execution ──
        fig, ax = plt.subplots(1, 1, figsize=(14, max(total_steps * 0.3 + 2, 6)))
        ax.set_xlim(-0.5, 10)
        ax.set_ylim(-0.5, total_steps + 1.5)
        ax.axis("off")
        ax.invert_yaxis()

        ax.text(5, 0, "Step-by-Step Timeline", ha="center", va="center",
                fontsize=14, fontweight="bold")

        # Headers
        col_x = {0: 1.5, 1: 6.0}  # x positions for agent columns
        for agent_idx in range(num_agents):
            name = agent_names[agent_idx] if agent_idx < len(agent_names) else f"Agent {agent_idx}"
            color = COLORS["agent0"] if agent_idx == 0 else COLORS["agent1"]
            ax.text(col_x[agent_idx], 0.7, name, ha="center", va="center",
                    fontsize=11, fontweight="bold", color=color)

        # Step label column
        ax.text(-0.2, 0.7, "Step", ha="center", va="center",
                fontsize=9, fontweight="bold", color="#666666")

        for s_idx, step_data in enumerate(step_history):
            y = s_idx + 1.3
            step_num = step_data.get("step", s_idx + 1)
            fv = step_data.get("fv", [1, 1])
            actions = step_data.get("actions", [])
            ct = step_data.get("correction_type", "normal")

            # Step number
            step_color = "#F44336" if ct == "replan" else "#333333"
            ax.text(-0.2, y, f"S{step_num}", ha="center", va="center",
                    fontsize=7, fontweight="bold", color=step_color)

            # FV indicator
            fv_text = f"FV={fv}"
            ax.text(9.5, y, fv_text, ha="center", va="center",
                    fontsize=6, color="#888888")

            for agent_idx in range(min(num_agents, len(actions))):
                action = actions[agent_idx] if agent_idx < len(actions) else "?"
                is_feasible = fv[agent_idx] == 1 if agent_idx < len(fv) else True

                bg = COLORS["done"] if is_feasible and ct == "normal" else \
                     COLORS["failed"] if not is_feasible else \
                     "#FF9800"  # Orange for replan-corrected
                tc = "#FFFFFF"

                bx = col_x[agent_idx] - BOX_W / 2
                by = y - BOX_H / 2

                box = FancyBboxPatch(
                    (bx, by), BOX_W, BOX_H,
                    boxstyle="round,pad=0.02",
                    facecolor=bg, edgecolor="#424242",
                    linewidth=0.5, alpha=0.85,
                )
                ax.add_patch(box)

                display = truncate_text(action, 28)
                ax.text(col_x[agent_idx], y, display,
                        ha="center", va="center", fontsize=6, color=tc)

                # Chain ID label
                chain_info = step_data.get("chains", {}).get(f"agent_{agent_idx}", {})
                cid = chain_info.get("chain_id", "")
                if cid:
                    ax.text(col_x[agent_idx] + BOX_W / 2 + 0.15, y, cid,
                            ha="left", va="center", fontsize=5, color="#999999")

            # Correction marker
            if ct == "replan":
                ax.text(4.2, y, "[FIX]", ha="center", va="center", fontsize=6,
                        fontweight="bold", color=COLORS["failed"])

        plt.tight_layout(pad=0.3)
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

    print(f"✅ PDF saved to: {output_path}")
    return output_path


# ============================================================
# Fallback: Generate from step_history alone (no chain_log)
# ============================================================

def generate_chains_from_history(step_history: List[Dict]) -> List[Dict]:
    """
    If chain_log.jsonl doesn't exist (ran with old code),
    reconstruct approximate chains from step history.
    """
    chain_log = []
    chain_counter = 0
    active_chains = {}  # agent_idx → chain_id

    # Group consecutive actions into chains, breaking on correction
    for s_idx, step_data in enumerate(step_history):
        step_num = step_data.get("step", s_idx + 1)
        actions = step_data.get("actions", [])
        fv = step_data.get("fv", [1, 1])
        ct = step_data.get("correction_type", "normal")

        for agent_idx, action in enumerate(actions):
            is_feasible = fv[agent_idx] == 1 if agent_idx < len(fv) else True

            # Need new chain?
            need_new = (agent_idx not in active_chains)
            if ct == "replan" and not is_feasible:
                need_new = True
                # Break old chain
                old_cid = active_chains.get(agent_idx)
                if old_cid:
                    chain_log.append({
                        "event": "break",
                        "chain_id": old_cid,
                        "agent": agent_idx,
                        "step": step_num,
                        "break_at": 0,
                        "reason": "infeasible",
                        "cancelled_actions": [],
                    })

            if need_new:
                chain_counter += 1
                cid = f"C{chain_counter:03d}"
                old_cid = active_chains.get(agent_idx)
                # Collect upcoming actions for this chain
                future_actions = []
                for future_s in step_history[s_idx:]:
                    fa = future_s.get("actions", [])
                    fv2 = future_s.get("fv", [1, 1])
                    ct2 = future_s.get("correction_type", "normal")
                    if agent_idx < len(fa):
                        is_f2 = fv2[agent_idx] == 1 if agent_idx < len(fv2) else True
                        if ct2 == "replan" and not is_f2 and future_actions:
                            break
                        future_actions.append(fa[agent_idx])
                    else:
                        break

                chain_log.append({
                    "event": "create",
                    "chain_id": cid,
                    "agent": agent_idx,
                    "step": step_num,
                    "source": "correct" if ct == "replan" else "infer",
                    "goal": "",
                    "actions": future_actions,
                    "predecessor": old_cid,
                })
                active_chains[agent_idx] = cid

            # Log step
            cid = active_chains[agent_idx]
            chain_log.append({
                "event": "step",
                "chain_id": cid,
                "agent": agent_idx,
                "step": step_num,
                "pointer": 0,
                "planned_action": action,
                "executed_action": action,
                "match": True,
                "status": "done" if is_feasible else "failed",
            })

    return chain_log


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="SyncPlan Action Chain Visualizer")
    parser.add_argument("result_dir", help="Path to experiment result directory")
    parser.add_argument("--output", "-o", default=None, help="Output PDF path")
    parser.add_argument("--agent-names", nargs="+", default=["Player 1", "Player 2"])
    args = parser.parse_args()

    result_dir = args.result_dir

    # Find files
    chain_log_path = os.path.join(result_dir, "chain_log.jsonl")
    step_history_path = os.path.join(result_dir, "syncplan_step_history.jsonl")

    if not os.path.exists(step_history_path):
        print(f"❌ Error: {step_history_path} not found")
        sys.exit(1)

    step_history = load_step_history(step_history_path)
    print(f"📖 Loaded {len(step_history)} steps from step history")

    # Load or generate chain log
    if os.path.exists(chain_log_path) and os.path.getsize(chain_log_path) > 0:
        raw_chain_log = load_chain_log(chain_log_path)
        print(f"📖 Loaded {len(raw_chain_log)} chain log entries")
    else:
        print(f"⚠️  chain_log.jsonl not found or empty, reconstructing from step history...")
        raw_chain_log = generate_chains_from_history(step_history)
        print(f"📖 Reconstructed {len(raw_chain_log)} chain log entries")

    # Build chain objects
    chains = build_chains(raw_chain_log)
    print(f"🔗 Built {len(chains)} action chains")

    # Output path
    if args.output:
        output_path = args.output
    else:
        output_path = os.path.join(result_dir, "action_chains.pdf")

    # Render PDF
    render_chains_pdf(chains, step_history, output_path, args.agent_names)


if __name__ == "__main__":
    main()
