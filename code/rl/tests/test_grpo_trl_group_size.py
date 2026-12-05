from llm_chain_rl.trainer.grpo_trl import choose_optimal_num_generations


def test_choose_optimal_num_generations_maximizes_total_retained_rows():
    group_sizes = [5] * 11 + [6] * 12 + [7] * 13 + [8] * 14

    plan = choose_optimal_num_generations(group_sizes)

    assert plan["num_generations"] == 5
    assert plan["retained_groups"] == 50
    assert plan["retained_rows"] == 250
    assert {
        cand["num_generations"]: cand["retained_rows"]
        for cand in plan["candidates"]
    } == {
        5: 250,
        6: 234,
        7: 189,
        8: 112,
    }


def test_choose_optimal_num_generations_can_choose_larger_than_min_group():
    group_sizes = [5] * 1 + [8] * 100

    plan = choose_optimal_num_generations(group_sizes)

    assert plan["num_generations"] == 8
    assert plan["retained_groups"] == 100
    assert plan["retained_rows"] == 800
