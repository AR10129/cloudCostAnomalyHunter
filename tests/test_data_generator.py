from datetime import date

from env.data_generator import ZOMBIE_IDLE_DAYS, generate_task1, generate_task2, generate_task3

SEEDS = range(1, 21)


def _task3_ids(seed):
    return tuple(p["resource_id"] for p in generate_task3(seed)["labels"]["anomalies"].values())


def test_generation_is_deterministic_per_seed() -> None:
    for gen in (generate_task1, generate_task2, generate_task3):
        assert gen(11) == gen(11)


def test_anomaly_placement_varies_across_seeds() -> None:
    assert len({tuple(generate_task1(s)["labels"]["zombies"]) for s in SEEDS}) == len(SEEDS)
    assert len({generate_task2(s)["labels"]["spike_start_date"] for s in SEEDS}) > 10
    assert len({generate_task2(s)["labels"]["service"] for s in SEEDS}) == 4
    assert len({_task3_ids(s) for s in SEEDS}) == len(SEEDS)


def test_task1_labels_match_data_and_decoys_exist() -> None:
    for seed in SEEDS:
        data = generate_task1(seed)
        as_of = date.fromisoformat(max(r["date"] for r in data["billing"]))
        zombies = set(data["labels"]["zombies"])
        idle_now = [r for r in data["infra_snapshot"]
                    if r["utilization_cpu_pct"] < 2 and r["inbound_traffic_mb"] < 1 and r["io_ops"] < 1]
        for r in data["infra_snapshot"]:
            assert r["last_accessed"] >= r["launched_at"]
        long_idle = {r["resource_id"] for r in idle_now
                     if (as_of - date.fromisoformat(r["last_accessed"])).days > ZOMBIE_IDLE_DAYS}
        assert long_idle == zombies
        assert len(idle_now) > len(zombies)  # batch-job decoys look idle but are recent


def test_task2_spike_is_the_only_sustained_jump() -> None:
    for seed in SEEDS:
        data = generate_task2(seed)
        labels = data["labels"]
        by_rid = {}
        for row in data["billing"]:
            by_rid.setdefault(row["resource_id"], []).append(row["cost_usd"])
        sustained = []
        for rid, costs in by_rid.items():
            mean = sum(costs) / len(costs)
            if sum(c > 2.5 * mean for c in costs) >= 4:
                sustained.append(rid)
        assert sustained == [labels["resource_id"]]
        assert labels["true_saving_usd"] > 0


def test_task3_labels_point_at_existing_resources() -> None:
    for seed in SEEDS:
        data = generate_task3(seed)
        ids = {r["resource_id"] for r in data["infra_snapshot"]} | {s["resource_id"] for s in data["saas_licenses"]}
        anomalies = data["labels"]["anomalies"]
        assert {p["resource_id"] for p in anomalies.values()} <= ids
        assert len({p["resource_id"] for p in anomalies.values()}) == 5
        unused = [s for s in data["saas_licenses"] if s["seats_active"] / s["seats_purchased"] < 0.75]
        assert [s["resource_id"] for s in unused] == [anomalies["unused_saas_seats"]["resource_id"]]
