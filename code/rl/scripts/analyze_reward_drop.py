#!/usr/bin/env python3
"""分析 multi_rl_260618_170126_qwen25_3b 中 iter_0000 训练后 reward 下降的原因。"""
import json, re
from pathlib import Path
from collections import defaultdict

RUN_DIR = Path("/path/to/workspace/rl_runs/multi_rl_260618_170126_qwen25_3b")
ITERS = 20

def load_jsonl(path):
    recs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try: recs.append(json.loads(line))
                except: pass
    return recs

def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals)/len(vals) if vals else 0.0

def std(vals):
    vals = [v for v in vals if v is not None]
    if len(vals)<2: return 0.0
    m = mean(vals)
    return (sum((v-m)**2 for v in vals)/len(vals))**0.5

def pct(vals, p):
    vals = sorted(v for v in vals if v is not None)
    if not vals: return 0.0
    return vals[min(int(len(vals)*p/100), len(vals)-1)]

def sep(title="", w=72):
    if title: print(f"\n{'─'*10} {title} {'─'*(w-len(title)-12)}")
    else: print("─"*w)

def analyze_global_trend():
    sep("全局 Reward 趋势（20轮）")
    print(f"{'Iter':>6}  {'N游戏':>6}  {'avg_reward':>10}  {'task%':>7}  {'avg_score':>9}  {'avg_steps':>9}  {'avg_replan':>10}  {'grpo_MB':>8}")
    print("-"*80)
    for i in range(ITERS):
        rr = RUN_DIR/f"iter_{i:04d}"/"reward_records.jsonl"
        gp = RUN_DIR/f"iter_{i:04d}"/"grpo_data.jsonl"
        if not rr.exists(): print(f"  {i:04d}  [missing]"); continue
        recs = load_jsonl(rr)
        seen = {}
        for r in recs:
            k = r.get("run_dir", r.get("group_id", str(len(seen))))
            if k not in seen: seen[k] = r
        g = list(seen.values()); n = len(g)
        avg_r  = mean([x["reward"] for x in g])
        task_r = mean([x.get("task_completion",0) for x in g])*100
        avg_sc = mean([x.get("score",0) for x in g])
        avg_st = mean([x.get("completion_steps",0) for x in g])
        avg_rp = mean([x.get("replan_count",0) for x in g])
        mb = gp.stat().st_size/1024/1024 if gp.exists() else 0
        print(f"  {i:04d}  {n:>6}  {avg_r:>10.4f}  {task_r:>6.1f}%  {avg_sc:>9.1f}  {avg_st:>9.1f}  {avg_rp:>10.2f}  {mb:>7.1f}M")

def analyze_grpo_data(idx):
    sep(f"iter_{idx:04d} GRPO 数据质量")
    path = RUN_DIR/f"iter_{idx:04d}"/"grpo_data.jsonl"
    if not path.exists(): print("  [missing]"); return
    recs = load_jsonl(path)
    print(f"  总样本数: {len(recs)}")
    rewards = [r["reward"] for r in recs]
    print(f"\n  Reward 分布:")
    print(f"    mean={mean(rewards):.4f}  std={std(rewards):.4f}")
    print(f"    min={min(rewards):.4f}  p25={pct(rewards,25):.4f}  p50={pct(rewards,50):.4f}  p75={pct(rewards,75):.4f}  max={max(rewards):.4f}")
    buckets = defaultdict(int)
    for r in rewards: buckets[round(r*10)/10] += 1
    print(f"\n  Reward 直方图（步长0.1）:")
    for k in sorted(buckets):
        bar = "█"*(buckets[k]//(max(1,len(recs))//60+1))
        print(f"    {k:.1f}: {buckets[k]:>5}  {bar}")
    groups = defaultdict(list)
    for r in recs: groups[r["group_id"]].append(r["reward"])
    group_stds  = [std(v) for v in groups.values()]
    group_means = [mean(v) for v in groups.values()]
    group_sizes = [len(v) for v in groups.values()]
    zero_var = sum(1 for s in group_stds if s < 1e-6)
    all_high = sum(1 for v in groups.values() if min(v) > 0.65)
    all_low  = sum(1 for v in groups.values() if max(v) < 0.1)
    print(f"\n  Group 统计（共 {len(groups)} 个 group）:")
    print(f"    avg group size : {mean(group_sizes):.1f}")
    print(f"    avg group std  : {mean(group_stds):.4f}  ← 越大 GRPO 信号越强")
    print(f"    avg group mean : {mean(group_means):.4f}")
    print(f"    零方差 group   : {zero_var}/{len(groups)} ({100*zero_var/max(1,len(groups)):.1f}%)  ← 对训练无贡献")
    print(f"    全高分 group   : {all_high}/{len(groups)} ({100*all_high/max(1,len(groups)):.1f}%)  ← 正样本信号弱")
    print(f"    全低分 group   : {all_low}/{len(groups)} ({100*all_low/max(1,len(groups)):.1f}%)  ← 负样本信号弱")
    resp_lens = []
    for r in recs:
        resp = r.get("response","")
        if isinstance(resp, str): resp_lens.append(len(resp))
        elif isinstance(resp, list): resp_lens.append(sum(len(str(x)) for x in resp))
    if resp_lens:
        print(f"\n  Response 长度（字符）: mean={mean(resp_lens):.0f}  std={std(resp_lens):.0f}  min={min(resp_lens)}  max={max(resp_lens)}")

def analyze_train_log(idx):
    sep(f"iter_{idx:04d} 训练日志")
    adapter_log = RUN_DIR/f"iter_{idx:04d}"/"adapter"/"train_log.jsonl"
    train_log   = RUN_DIR/f"iter_{idx:04d}"/"train.log"
    if adapter_log.exists():
        recs = load_jsonl(adapter_log)
        if not recs: print("  [empty]"); return
        print(f"  训练步数: {len(recs)}")
        print(f"  字段: {list(recs[0].keys())}")
        def get(r, *keys):
            for k in keys:
                if k in r and r[k] is not None: return r[k]
            return None
        losses    = [v for v in [get(r,"loss") for r in recs] if v is not None]
        kls       = [v for v in [get(r,"kl","kl_div","kl_loss") for r in recs] if v is not None]
        rewards_t = [v for v in [get(r,"reward","mean_reward") for r in recs] if v is not None]
        grad_norms= [v for v in [get(r,"grad_norm","gradient_norm") for r in recs] if v is not None]
        lrs       = [v for v in [get(r,"lr","learning_rate") for r in recs] if v is not None]
        if losses:
            print(f"\n  Loss: 初始={losses[0]:.4f}  最终={losses[-1]:.4f}  mean={mean(losses):.4f}  max={max(losses):.4f}")
            if max(losses)>10: print(f"  ⚠️  Loss 异常峰值: {max(losses):.2f}")
        if kls:
            print(f"\n  KL散度: 初始={kls[0]:.4f}  最终={kls[-1]:.4f}  mean={mean(kls):.4f}  max={max(kls):.4f}")
            hk = sum(1 for k in kls if k>0.5)
            print(f"  KL>0.5 步数: {hk}/{len(kls)} ({100*hk/max(1,len(kls)):.1f}%)")
            if mean(kls)>0.3: print(f"  ⚠️  平均KL={mean(kls):.3f} 偏高，策略偏移过大！")
        if rewards_t:
            print(f"\n  训练时Reward: 初始={rewards_t[0]:.4f}  最终={rewards_t[-1]:.4f}  mean={mean(rewards_t):.4f}")
        if grad_norms:
            print(f"\n  梯度范数: mean={mean(grad_norms):.4f}  max={max(grad_norms):.4f}")
            if max(grad_norms)>5: print(f"  ⚠️  梯度范数过大！")
        if lrs:
            print(f"\n  学习率: 初始={lrs[0]:.2e}  最终={lrs[-1]:.2e}")
        print(f"\n  前5步:")
        for r in recs[:5]:
            print(f"    step={get(r,'step','global_step',''):>4}  loss={get(r,'loss') or 0:.4f}  kl={get(r,'kl','kl_div') or 0:.4f}  reward={get(r,'reward','mean_reward') or 0:.4f}  grad={get(r,'grad_norm') or 0:.3f}  lr={get(r,'lr','learning_rate') or 0:.2e}")
        print(f"\n  后5步:")
        for r in recs[-5:]:
            print(f"    step={get(r,'step','global_step',''):>4}  loss={get(r,'loss') or 0:.4f}  kl={get(r,'kl','kl_div') or 0:.4f}  reward={get(r,'reward','mean_reward') or 0:.4f}  grad={get(r,'grad_norm') or 0:.3f}  lr={get(r,'lr','learning_rate') or 0:.2e}")
        return recs
    if train_log.exists():
        with open(train_log) as f: content = f.read()
        losses = [float(m) for m in re.findall(r"'loss':\s*([0-9.eE+\-]+)", content)]
        kls    = [float(m) for m in re.findall(r"'kl(?:_div)?':\s*([0-9.eE+\-]+)", content)]
        if losses: print(f"  Loss: mean={mean(losses):.4f}  max={max(losses):.4f}  min={min(losses):.4f}")
        if kls:    print(f"  KL:   mean={mean(kls):.4f}  max={max(kls):.4f}")
        lines = content.strip().split("\n")
        print(f"\n  train.log 最后30行:")
        for l in lines[-30:]: print(f"    {l}")

def compare_iters(a, b):
    sep(f"iter_{a:04d} vs iter_{b:04d} Rollout 对比")
    def load_games(idx):
        rr = RUN_DIR/f"iter_{idx:04d}"/"reward_records.jsonl"
        if not rr.exists(): return []
        recs = load_jsonl(rr)
        seen = {}
        for r in recs:
            k = r.get("run_dir", r.get("group_id", str(len(seen))))
            if k not in seen: seen[k] = r
        return list(seen.values())
    def stats(games, label):
        if not games: print(f"  {label}: [no data]"); return
        n = len(games)
        avg_r  = mean([g["reward"] for g in games])
        task_r = mean([g.get("task_completion",0) for g in games])*100
        avg_sc = mean([g.get("score",0) for g in games])
        avg_st = mean([g.get("completion_steps",0) for g in games])
        avg_rp = mean([g.get("replan_count",0) for g in games])
        avg_dl = mean([g.get("deadlock_count",0) for g in games])
        avg_lm = mean([g.get("llm_call_count",0) for g in games])
        r_task = mean([g.get("r_task",0) for g in games])
        r_eff  = mean([g.get("r_efficiency",0) for g in games])
        r_prog = mean([g.get("r_progress",0) for g in games])
        r_repl = mean([g.get("r_replan",0) for g in games])
        r_sch  = mean([g.get("r_schema",0) for g in games])
        rewards = [g["reward"] for g in games]
        success = [g for g in games if g.get("task_completion",0)>0.5]
        fail    = [g for g in games if g.get("task_completion",0)<=0.5]
        print(f"\n  {label} (N={n}):")
        print(f"    avg_reward = {avg_r:.4f}  task_rate={task_r:.1f}%  avg_score={avg_sc:.1f}")
        print(f"    avg_steps  = {avg_st:.1f}  replan={avg_rp:.2f}  deadlock={avg_dl:.2f}  llm_calls={avg_lm:.2f}")
        print(f"    r_task={r_task:.3f}  r_eff={r_eff:.3f}  r_prog={r_prog:.3f}  r_replan={r_repl:.3f}  r_schema={r_sch:.3f}")
        print(f"    reward: min={min(rewards):.3f}  p25={pct(rewards,25):.3f}  p50={pct(rewards,50):.3f}  p75={pct(rewards,75):.3f}  max={max(rewards):.3f}")
        print(f"    成功={len(success)}  失败={len(fail)}")
    ga = load_games(a); gb = load_games(b)
    stats(ga, f"iter_{a:04d}")
    stats(gb, f"iter_{b:04d}")
    if ga and gb:
        dr = mean([g["reward"] for g in gb]) - mean([g["reward"] for g in ga])
        dt = (mean([g.get("task_completion",0) for g in gb]) - mean([g.get("task_completion",0) for g in ga]))*100
        print(f"\n  Δ reward = {dr:+.4f}  Δ task_rate = {dt:+.1f}%")
        if dr < -0.05: print(f"  ⚠️  reward 显著下降！")

def analyze_prompt(idx):
    sep(f"iter_{idx:04d} Prompt 格式分析")
    path = RUN_DIR/f"iter_{idx:04d}"/"grpo_data.jsonl"
    if not path.exists(): return
    recs = load_jsonl(path)
    system_prompts = defaultdict(int)
    prompt_types = defaultdict(int)
    has_training_kw = 0
    for r in recs:
        p = r.get("prompt","")
        if isinstance(p, list):
            prompt_types["messages"] += 1
            for msg in p:
                if isinstance(msg,dict) and msg.get("role")=="system":
                    sp = msg.get("content","")
                    system_prompts[sp[:120]] += 1
                    if "training" in sp.lower() or "instruction" in sp.lower():
                        has_training_kw += 1
        else:
            prompt_types["string"] += 1
    print(f"  总样本: {len(recs)}  类型: {dict(prompt_types)}")
    print(f"  含 training/instruction 关键词: {has_training_kw}")
    print(f"  不同 system prompt 数: {len(system_prompts)}")
    if system_prompts:
        print(f"\n  System prompt 分布（前3）:")
        for sp, cnt in sorted(system_prompts.items(), key=lambda x:-x[1])[:3]:
            print(f"    [{cnt:>5}次] {repr(sp[:100])}")
    if recs:
        p = recs[0].get("prompt","")
        if isinstance(p, list):
            for msg in p:
                if isinstance(msg,dict) and msg.get("role")=="system":
                    print(f"\n  第一条 system prompt（前500字）:\n{msg['content'][:500]}")
                    break
        elif isinstance(p, str):
            print(f"\n  第一条 prompt（前500字，string格式）:\n{p[:500]}")

def analyze_token_trend():
    sep("Response Token 长度趋势")
    print(f"{'Iter':>6}  {'avg_out':>8}  {'std_out':>8}  {'avg_in':>8}  {'avg_llm_calls':>14}")
    print("-"*55)
    for i in range(ITERS):
        rr = RUN_DIR/f"iter_{i:04d}"/"reward_records.jsonl"
        if not rr.exists(): continue
        recs = load_jsonl(rr)
        out = [r.get("output_tokens",0) for r in recs if r.get("output_tokens")]
        inp = [r.get("input_tokens",0)  for r in recs if r.get("input_tokens")]
        lc  = [r.get("llm_call_count",0) for r in recs if r.get("llm_call_count") is not None]
        print(f"  {i:04d}  {mean(out):>8.1f}  {std(out):>8.1f}  {mean(inp):>8.1f}  {mean(lc):>14.2f}")

if __name__ == "__main__":
    print("="*72)
    print("  GRPO RL 训练 Reward 下降原因分析")
    print("  Run: multi_rl_260618_170126_qwen25_3b")
    print("="*72)
    analyze_global_trend()
    analyze_grpo_data(0)
    analyze_train_log(0)
    analyze_grpo_data(1)
    compare_iters(0, 1)
    analyze_prompt(0)
    analyze_prompt(1)
    analyze_token_trend()
