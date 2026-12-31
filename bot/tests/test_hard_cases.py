from balatro_rl.hard_cases import HardCases, challenge
from balatro_rl.seed_queue import SeedQueue


def game(seed, won, hands_left=3, **kw):
    return {
        "seed": seed,
        "won": won,
        "ante": 8,
        "death": {"hands_left": hands_left, "blind": "The Wall"},
        **kw,
    }


def test_challenge():
    assert challenge(game("A", False)) == "lost"
    assert challenge(game("A", True, hands_left=1)) == "close"
    assert challenge(game("A", True, hands_left=3)) is None
    assert challenge(game("A", False, infra=True)) is None


def test_pool_pick_and_retire(tmp_path):
    h = HardCases(tmp_path, max_replays=3, retire_wins=2)
    assert h.consider(game("AAAA1111", False)) == "lost"
    assert h.consider(game("AAAA1111", False)) is None  # already in
    assert h.consider(game("BBBB2222", True)) is None
    assert h.consider(game("CCCC3333", True, hands_left=0)) == "close"
    assert set(h.pick(2)) == {"AAAA1111", "CCCC3333"}
    assert sum(h.pick(10).values()) == 6  # 2 seeds x 3 replays at most
    h.record_replay(game("AAAA1111", True), "h1")
    h.record_replay(game("AAAA1111", True), "h1")
    assert set(h.active()) == {"CCCC3333"}  # retired after 2 replay wins
    assert h.pick(1) == {"CCCC3333": 1}


def test_seed_queue_kind(tmp_path):
    q = SeedQueue(tmp_path)
    q.add_counts({"AAAA1111": 2, "CCCC3333": 1}, "train", "hard")
    q.add(["DDDD4444"], "train", 1)
    p = q.pending()
    assert [(x["seed"], x["kind"], x["left"]) for x in p] == [
        ("AAAA1111", "hard", 2),
        ("CCCC3333", "hard", 1),
        ("DDDD4444", None, 1),
    ]
