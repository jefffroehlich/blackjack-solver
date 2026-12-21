#!/usr/bin/env python3
"""
Exact composition-dependent Blackjack CLI advisor for a 6-deck shoe.
Pure Python standard library; zero external dependencies.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

RANK_LABELS = {
    1: "A", 2: "2", 3: "3", 4: "4", 5: "5",
    6: "6", 7: "7", 8: "8", 9: "9", 10: "T",
}

ACTION_NAMES = {
    "H": "HIT",
    "S": "STAND",
    "D": "DOUBLE",
    "P": "SPLIT",
    "R": "SURRENDER",
}


@dataclass
class Rules:
    num_decks: int = 6
    hits_soft_17: bool = True      # True = H17, False = S17
    das: bool = True               # Double after split
    late_surrender: bool = True    # Late surrender on initial 2 cards
    us_peek: bool = True           # True = US peek, False = ENHC (no hole card)
    blackjack_payout: float = 1.5  # 1.5 = 3:2, 1.2 = 6:5
    max_hands: int = 4             # Max hands after resplitting (4 = resplit up to 3x)
    rsa: bool = False              # Resplit Aces
    double_on: str = "any"         # "any", "9-11", or "10-11"

    def summary(self) -> str:
        s17 = "H17" if self.hits_soft_17 else "S17"
        das = "DAS" if self.das else "No-DAS"
        ls = "LS" if self.late_surrender else "No-LS"
        peek = "US-Peek" if self.us_peek else "ENHC"
        bj = "3:2" if abs(self.blackjack_payout - 1.5) < 1e-6 else "6:5"
        rsa = "RSA" if self.rsa else "No-RSA"
        return (
            f"{self.num_decks}D | {s17} | {das} | {ls} | {bj} | {peek} | "
            f"Double:{self.double_on} | MaxHands:{self.max_hands} | {rsa}"
        )


class Shoe:
    """Tracks remaining card counts indexed 1..10 (1=Ace, 10=T/J/Q/K)."""

    def __init__(self, num_decks: int = 6) -> None:
        self.num_decks = num_decks
        self.initial = [0] + [4 * num_decks] * 9 + [16 * num_decks]
        self.counts = self.initial.copy()
        self.history: list[list[int]] = []

    def reset(self) -> None:
        self.counts = self.initial.copy()
        self.history.clear()

    def snapshot(self) -> None:
        self.history.append(self.counts.copy())

    def undo(self) -> bool:
        if not self.history:
            return False
        self.counts = self.history.pop()
        return True

    def total_remaining(self) -> int:
        return sum(self.counts[1:])

    def total_initial(self) -> int:
        return sum(self.initial[1:])

    def remove(self, cards: list[int], save_snapshot: bool = True) -> None:
        # Validate atomically before mutating
        temp = self.counts.copy()
        for c in cards:
            if temp[c] <= 0:
                raise ValueError(
                    f"No '{RANK_LABELS[c]}' cards remaining in shoe!"
                )
            temp[c] -= 1
        if save_snapshot:
            self.snapshot()
        self.counts = temp

    def running_count(self) -> int:
        # Hi-Lo: +1 for 2-6, 0 for 7-9, -1 for 10/A
        used_low = sum(self.initial[r] - self.counts[r] for r in (2, 3, 4, 5, 6))
        used_high = sum(self.initial[r] - self.counts[r] for r in (1, 10))
        return used_low - used_high

    def true_count(self) -> float:
        rem = self.total_remaining()
        if rem <= 0:
            return 0.0
        decks_left = rem / 52.0
        return self.running_count() / decks_left

    def ten_density(self) -> float:
        rem = self.total_remaining()
        return (self.counts[10] / rem) if rem > 0 else 0.0

    def status_line(self) -> str:
        rem = self.total_remaining()
        init = self.total_initial()
        pen = 100.0 * (init - rem) / init if init else 0.0
        rc = self.running_count()
        tc = self.true_count()
        ten_pct = 100.0 * self.ten_density()
        return (
            f"Shoe: {rem}/{init} ({pen:.1f}% dealt) | "
            f"Hi-Lo RC: {rc:+d} / TC: {tc:+.2f} | "
            f"Tens left: {self.counts[10]} ({ten_pct:.2f}%)"
        )

    def full_breakdown(self) -> str:
        parts = [f"{RANK_LABELS[r]}:{self.counts[r]}" for r in range(1, 11)]
        return self.status_line() + "\n  " + "  ".join(parts)


# ---------------------------------------------------------------------------
# Hand & Probability Engine
# ---------------------------------------------------------------------------

def add_card(total: int, is_soft: bool, card: int) -> tuple[int, bool]:
    if card == 1:
        if total + 11 <= 21:
            return total + 11, True
        total += 1
    else:
        total += card
    if total > 21 and is_soft:
        total -= 10
        is_soft = False
    return total, is_soft


def hand_total(cards: list[int]) -> tuple[int, bool]:
    t, s = 0, False
    for c in cards:
        t, s = add_card(t, s, c)
    return t, s


def format_hand(cards: list[int]) -> str:
    t, s = hand_total(cards)
    card_str = ",".join(RANK_LABELS[c] for c in cards)
    kind = "soft " if s and t <= 21 else ""
    return f"[{card_str}] ({kind}{t})"


def peek_forbidden(upcard: int, rules: Rules) -> int:
    """Hole card rank ruled out by US dealer peek (0 if none)."""
    if not rules.us_peek:
        return 0
    if upcard == 1:
        return 10
    if upcard == 10:
        return 1
    return 0


def draw_weights(
    counts: list[int], rem_total: int, forb: int
) -> list[tuple[int, float]]:
    """
    Exact marginal probabilities for the next card drawn from the shoe,
    conditioning via Bayes' rule when a hidden dealer hole card cannot be `forb`.
    """
    if rem_total <= 0:
        return []
    weights: list[tuple[int, float]] = []
    if forb == 0:
        inv = 1.0 / rem_total
        for r in range(1, 11):
            c = counts[r]
            if c > 0:
                weights.append((r, c * inv))
        return weights

    if rem_total <= 1:
        return []
    m = rem_total - counts[forb]  # Eligible non-forbidden hole cards
    denom = rem_total - 1
    if m <= 0:
        return []
    for r in range(1, 11):
        c = counts[r]
        if c == 0:
            continue
        if r == forb:
            w = c / denom
        else:
            if m <= 1:
                continue
            w = (c * (m - 1)) / (m * denom)
        if w > 0.0:
            weights.append((r, w))
    return weights


def dealer_probs(
    upcard: int, counts: list[int], rem_total: int, rules: Rules
) -> tuple[float, float, float, float, float, float, float]:
    """
    Exact composition-dependent dealer final distribution:
    returns (p17, p18, p19, p20, p21, pbust, pbj).
    """
    h17 = rules.hits_soft_17
    forb = peek_forbidden(upcard, rules)
    t0, s0 = add_card(0, False, upcard)
    memo: dict[tuple, tuple[float, float, float, float, float, float, float]] = {}

    def rec(
        t: int, s: bool, rem: int
    ) -> tuple[float, float, float, float, float, float, float]:
        if rem <= 0:
            out = [0.0] * 7
            out[t - 17 if 17 <= t <= 21 else 5] = 1.0
            return tuple(out)  # type: ignore[return-value]

        key = (
            t, s,
            counts[1], counts[2], counts[3], counts[4], counts[5],
            counts[6], counts[7], counts[8], counts[9], counts[10],
        )
        cached = memo.get(key)
        if cached is not None:
            return cached

        p17 = p18 = p19 = p20 = p21 = pb = 0.0
        inv = 1.0 / rem
        for r in range(1, 11):
            cnt = counts[r]
            if cnt == 0:
                continue
            w = cnt * inv
            nt, ns = add_card(t, s, r)
            if nt > 21:
                pb += w
            elif nt >= 18 or (nt == 17 and not (ns and h17)):
                if nt == 17:
                    p17 += w
                elif nt == 18:
                    p18 += w
                elif nt == 19:
                    p19 += w
                elif nt == 20:
                    p20 += w
                else:
                    p21 += w
            else:
                counts[r] = cnt - 1
                sub = rec(nt, ns, rem - 1)
                counts[r] = cnt
                p17 += w * sub[0]
                p18 += w * sub[1]
                p19 += w * sub[2]
                p20 += w * sub[3]
                p21 += w * sub[4]
                pb += w * sub[5]

        res = (p17, p18, p19, p20, p21, pb, 0.0)
        memo[key] = res
        return res

    # Depth 0: dealer hole card (respecting peek exclusion or ENHC BJ)
    hole_denom = (rem_total - counts[forb]) if forb else rem_total
    if hole_denom <= 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)

    p17 = p18 = p19 = p20 = p21 = pb = pbj = 0.0
    inv_hole = 1.0 / hole_denom
    for r in range(1, 11):
        if r == forb:
            continue
        cnt = counts[r]
        if cnt == 0:
            continue
        w = cnt * inv_hole
        if (upcard == 1 and r == 10) or (upcard == 10 and r == 1):
            pbj += w
            continue
        nt, ns = add_card(t0, s0, r)
        if nt >= 18 or (nt == 17 and not (ns and h17)):
            if nt == 17:
                p17 += w
            elif nt == 18:
                p18 += w
            elif nt == 19:
                p19 += w
            elif nt == 20:
                p20 += w
            else:
                p21 += w
        else:
            counts[r] = cnt - 1
            sub = rec(nt, ns, rem_total - 1)
            counts[r] = cnt
            p17 += w * sub[0]
            p18 += w * sub[1]
            p19 += w * sub[2]
            p20 += w * sub[3]
            p21 += w * sub[4]
            pb += w * sub[5]

    return (p17, p18, p19, p20, p21, pb, pbj)


def build_stand_vals(
    dp: tuple[float, float, float, float, float, float, float]
) -> list[float]:
    p17, p18, p19, p20, p21, pbust, pbj = dp
    sv = [-1.0] * 22
    low_ev = 2.0 * pbust - 1.0
    for t in range(17):
        sv[t] = low_ev
    sv[17] = pbust - (p18 + p19 + p20 + p21 + pbj)
    sv[18] = (pbust + p17) - (p19 + p20 + p21 + pbj)
    sv[19] = (pbust + p17 + p18) - (p20 + p21 + pbj)
    sv[20] = (pbust + p17 + p18 + p19) - (p21 + pbj)
    sv[21] = (pbust + p17 + p18 + p19 + p20) - pbj
    return sv


def ev_hit_rec(
    t: int,
    s: bool,
    counts: list[int],
    rem_total: int,
    sv: list[float],
    forb: int,
    min_hole_cards: int,
    memo: dict[tuple, float],
) -> float:
    if rem_total <= min_hole_cards or t >= 21:
        return sv[t] if t <= 21 else -1.0

    key = (
        t, s,
        counts[1], counts[2], counts[3], counts[4], counts[5],
        counts[6], counts[7], counts[8], counts[9], counts[10],
    )
    cached = memo.get(key)
    if cached is not None:
        return cached

    ev = 0.0
    for r, w in draw_weights(counts, rem_total, forb):
        nt, ns = add_card(t, s, r)
        if nt > 21:
            ev -= w
        elif nt == 21 or rem_total - 1 <= min_hole_cards:
            ev += w * sv[nt]
        else:
            counts[r] -= 1
            hit_val = ev_hit_rec(
                nt, ns, counts, rem_total - 1, sv, forb, min_hole_cards, memo
            )
            counts[r] += 1
            ev += w * (hit_val if hit_val > sv[nt] else sv[nt])

    memo[key] = ev
    return ev


def ev_hit_root(
    t: int,
    s: bool,
    counts: list[int],
    rem_total: int,
    upcard: int,
    rules: Rules,
) -> float:
    """
    Depth-1 exact dealer-recomputing Hit EV:
    recomputes dealer distribution after each hypothetical first draw card,
    then continues exact player card-depletion recursion.
    """
    forb = peek_forbidden(upcard, rules)
    min_hole = 1 if rules.us_peek else 0
    if rem_total <= min_hole:
        dp = dealer_probs(upcard, counts, rem_total, rules)
        return build_stand_vals(dp)[t]

    ev = 0.0
    for r, w in draw_weights(counts, rem_total, forb):
        nt, ns = add_card(t, s, r)
        if nt > 21:
            ev -= w
        else:
            counts[r] -= 1
            dp = dealer_probs(upcard, counts, rem_total - 1, rules)
            sv = build_stand_vals(dp)
            if nt == 21 or rem_total - 1 <= min_hole:
                ev += w * sv[nt]
            else:
                memo: dict[tuple, float] = {}
                hit_val = ev_hit_rec(
                    nt, ns, counts, rem_total - 1, sv, forb, min_hole, memo
                )
                ev += w * (hit_val if hit_val > sv[nt] else sv[nt])
            counts[r] += 1
    return ev


def double_allowed(
    hand_len: int,
    total: int,
    is_soft: bool,
    is_split: bool,
    is_split_aces: bool,
    rules: Rules,
) -> bool:
    if hand_len != 2 or is_split_aces:
        return False
    if is_split and not rules.das:
        return False
    if rules.double_on == "any":
        return True
    if rules.double_on == "9-11":
        return (not is_soft) and (9 <= total <= 11)
    if rules.double_on == "10-11":
        return (not is_soft) and (10 <= total <= 11)
    return True


def ev_double(
    t: int,
    s: bool,
    counts: list[int],
    rem_total: int,
    upcard: int,
    rules: Rules,
) -> float:
    forb = peek_forbidden(upcard, rules)
    ev = 0.0
    for r, w in draw_weights(counts, rem_total, forb):
        nt, _ = add_card(t, s, r)
        if nt > 21:
            ev -= 2.0 * w
        else:
            counts[r] -= 1
            dp = dealer_probs(upcard, counts, rem_total - 1, rules)
            sv = build_stand_vals(dp)
            ev += 2.0 * w * sv[nt]
            counts[r] += 1
    return ev


def ev_split(
    pair_rank: int,
    counts: list[int],
    rem_total: int,
    upcard: int,
    rules: Rules,
    current_num_hands: int,
) -> float:
    """
    Composition-dependent pair-split EV with finite-resplit expectation
    (uses exact single-hand card removal and bounded resplit recursion).
    """
    forb = peek_forbidden(upcard, rules)
    min_hole = 1 if rules.us_peek else 0
    weights = draw_weights(counts, rem_total, forb)
    if not weights:
        return -1.0

    ev_non_sum = 0.0
    p_pair = 0.0
    ev_nosplit_r = 0.0
    base_t, base_s = add_card(0, False, pair_rank)
    is_aces = pair_rank == 1

    for c, w in weights:
        counts[c] -= 1
        nt, ns = add_card(base_t, base_s, c)
        dp = dealer_probs(upcard, counts, rem_total - 1, rules)
        sv = build_stand_vals(dp)

        if is_aces:
            # Split Aces receive one card only (no hit, no double)
            best_c = sv[nt]
        else:
            best_c = sv[nt]
            if nt < 21 and rem_total - 1 > min_hole:
                hit_val = ev_hit_root(nt, ns, counts, rem_total - 1, upcard, rules)
                if hit_val > best_c:
                    best_c = hit_val
            if double_allowed(2, nt, ns, True, False, rules) and rem_total - 1 > min_hole:
                dbl_val = ev_double(nt, ns, counts, rem_total - 1, upcard, rules)
                if dbl_val > best_c:
                    best_c = dbl_val

        counts[c] += 1

        if c == pair_rank:
            p_pair = w
            ev_nosplit_r = best_c
        else:
            ev_non_sum += w * best_c

    max_add_splits = max(0, rules.max_hands - current_num_hands - 1)
    can_resplit = (not is_aces or rules.rsa) and max_add_splits > 0 and p_pair > 0.0

    if not can_resplit:
        return 2.0 * (ev_non_sum + p_pair * ev_nosplit_r)

    e_non_avg = (ev_non_sum / (1.0 - p_pair)) if p_pair < 1.0 - 1e-12 else 0.0
    avail_r = counts[pair_rank]
    rmemo: dict[tuple[int, int, int], float] = {}

    def resolve_hands(unplayed: int, splits_left: int, used_r: int) -> float:
        if unplayed == 0:
            return 0.0
        rk = (unplayed, splits_left, used_r)
        if rk in rmemo:
            return rmemo[rk]
        if avail_r <= used_r or avail_r == 0:
            p = 0.0
        else:
            p = min(1.0, p_pair * (avail_r - used_r) / avail_r)

        non_branch = e_non_avg + resolve_hands(unplayed - 1, splits_left, used_r)
        no_resplit = ev_nosplit_r + resolve_hands(unplayed - 1, splits_left, used_r)
        if splits_left > 0 and p > 0.0:
            do_resplit = resolve_hands(unplayed + 1, splits_left - 1, used_r + 1)
            pair_branch = max(do_resplit, no_resplit)
        else:
            pair_branch = no_resplit
        res = (1.0 - p) * non_branch + p * pair_branch
        rmemo[rk] = res
        return res

    return resolve_hands(2, max_add_splits, 0)


def evaluate_moves(
    hand: list[int],
    upcard: int,
    shoe: Shoe,
    rules: Rules,
    is_split: bool,
    is_split_aces: bool,
    current_num_hands: int,
) -> list[tuple[str, float]]:
    """Return legal actions sorted best-to-worst as [(code, ev), ...]."""
    counts = shoe.counts.copy()
    rem_total = sum(counts[1:])
    t, s = hand_total(hand)
    min_hole = 1 if rules.us_peek else 0

    dp = dealer_probs(upcard, counts, rem_total, rules)
    sv = build_stand_vals(dp)
    results: list[tuple[str, float]] = [("S", sv[t])]

    if t < 21 and rem_total > min_hole:
        results.append(("H", ev_hit_root(t, s, counts, rem_total, upcard, rules)))

    if (
        double_allowed(len(hand), t, s, is_split, is_split_aces, rules)
        and rem_total > min_hole
    ):
        results.append(("D", ev_double(t, s, counts, rem_total, upcard, rules)))

    if (
        len(hand) == 2
        and hand[0] == hand[1]
        and current_num_hands < rules.max_hands
        and (not is_split_aces or rules.rsa)
        and rem_total > min_hole
    ):
        results.append(
            ("P", ev_split(hand[0], counts, rem_total, upcard, rules, current_num_hands))
        )

    if rules.late_surrender and len(hand) == 2 and not is_split and rules.us_peek:
        results.append(("R", -0.5))

    results.sort(key=lambda x: x[1], reverse=True)
    return results


# ---------------------------------------------------------------------------
# CLI Parsing & Interactive Loop
# ---------------------------------------------------------------------------

def parse_cards(text: str) -> list[int]:
    s = text.strip().upper().replace(",", " ").replace("-", " ")
    if not s:
        return []
    cards: list[int] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "1":
            if i + 1 < n and s[i + 1] == "0":
                cards.append(10)
                i += 2
            else:
                cards.append(1)
                i += 1
        elif ch == "A":
            cards.append(1)
            i += 1
        elif ch in ("T", "J", "Q", "K", "0"):
            cards.append(10)
            i += 1
        elif "2" <= ch <= "9":
            cards.append(int(ch))
            i += 1
        else:
            raise ValueError(f"Unrecognized card '{ch}' in '{text}'.")
    return cards


def configure_rules() -> Rules:
    rules = Rules()
    print("=" * 68)
    print("  BLACKJACK 6-DECK COMPOSITION-DEPENDENT CLI ADVISOR")
    print("=" * 68)
    print(f"Default rules: {rules.summary()}")
    resp = input("Press Enter for defaults, or type 'edit' to change rules: ").strip().lower()
    if resp not in ("e", "edit", "y", "yes"):
        return rules

    def ask_bool(prompt: str, default: bool) -> bool:
        tag = "Y/n" if default else "y/N"
        ans = input(f"  {prompt} [{tag}]: ").strip().lower()
        if not ans:
            return default
        return ans in ("y", "yes", "1", "true")

    s17_in = input("  Dealer on soft 17 [H17/S17, default H17]: ").strip().lower()
    if s17_in in ("s", "s17", "stand"):
        rules.hits_soft_17 = False

    rules.das = ask_bool("Double after split (DAS)?", rules.das)
    rules.late_surrender = ask_bool("Late surrender allowed?", rules.late_surrender)
    rules.us_peek = ask_bool("US peek (dealer checks BJ on A/10)?", rules.us_peek)

    bj_in = input("  Blackjack payout [3:2 or 6:5, default 3:2]: ").strip()
    if bj_in in ("6:5", "6/5", "1.2"):
        rules.blackjack_payout = 1.2

    dbl_in = input("  Double allowed on [any/9-11/10-11, default any]: ").strip().lower()
    if dbl_in in ("9-11", "9", "911"):
        rules.double_on = "9-11"
    elif dbl_in in ("10-11", "10", "1011"):
        rules.double_on = "10-11"

    mh_in = input("  Max split hands [2-4, default 4]: ").strip()
    if mh_in.isdigit() and 2 <= int(mh_in) <= 4:
        rules.max_hands = int(mh_in)

    rules.rsa = ask_bool("Resplit Aces (RSA)?", rules.rsa)
    print(f"Active rules: {rules.summary()}\n")
    return rules


def prompt_cards(
    prompt: str,
    shoe: Shoe,
    exact_count: Optional[int] = None,
    allow_empty: bool = False,
    allow_commands: bool = False,
) -> tuple[str, list[int]]:
    """
    Returns (cmd, cards). cmd == 'CARDS' on normal card entry, or uppercase command.
    """
    while True:
        raw = input(prompt).strip()
        low = raw.lower()
        if allow_commands and low in ("q", "quit", "exit"):
            return "QUIT", []
        if allow_commands and low in ("shuffle", "reset"):
            return "SHUFFLE", []
        if allow_commands and low in ("status", "shoe", "counts"):
            print(shoe.full_breakdown())
            continue
        if allow_commands and low == "undo":
            return "UNDO", []
        if allow_commands and low == "cancel":
            return "CANCEL", []
        if low.startswith("burn "):
            try:
                bcards = parse_cards(raw[5:])
                if bcards:
                    shoe.remove(bcards)
                    print(f"  Removed {len(bcards)} card(s). {shoe.status_line()}")
            except ValueError as e:
                print(f"  ! {e}")
            continue
        if not raw:
            if allow_empty:
                return "CARDS", []
            print("  ! Please enter card(s).")
            continue
        try:
            cards = parse_cards(raw)
        except ValueError as e:
            print(f"  ! {e}")
            continue
        if exact_count is not None and len(cards) != exact_count:
            print(f"  ! Expected {exact_count} card(s), got {len(cards)}.")
            continue
        try:
            shoe.remove(cards)
        except ValueError as e:
            print(f"  ! {e}")
            continue
        return "CARDS", cards


def print_insurance_info(shoe: Shoe, player_has_bj: bool, rules: Rules) -> None:
    p_ten = shoe.ten_density()
    if player_has_bj:
        ev_decline = rules.blackjack_payout * (1.0 - p_ten)
        rec = "TAKE EVEN MONEY" if ev_decline < 1.0 else "DECLINE EVEN MONEY"
        print(
            f"  [EVEN MONEY] {rec} "
            f"(Take: +1.0000 vs Decline: {ev_decline:+.4f} | "
            f"10-prob: {100*p_ten:.2f}%)"
        )
    else:
        ev_ins_unit = 3.0 * p_ten - 1.0
        rec = "TAKE INSURANCE" if ev_ins_unit > 0.0 else "SKIP INSURANCE"
        print(
            f"  [INSURANCE]  {rec} "
            f"(EV per 1u side bet: {ev_ins_unit:+.4f} | "
            f"10-prob: {100*p_ten:.2f}%, need >33.33%)"
        )


def parse_action_input(raw: str, best_code: str) -> tuple[str, list[int]]:
    s = raw.strip()
    if not s:
        return best_code, []
    low = s.lower()
    if low in ("undo", "cancel", "status", "shoe", "counts", "quit", "q", "exit", "bj", "dbj"):
        return low.upper(), []
    if low in ("h", "hit"):
        return "H", []
    if low in ("s", "stand"):
        return "S", []
    if low in ("d", "double", "dbl"):
        return "D", []
    if low in ("p", "split", "sp"):
        return "P", []
    if low in ("r", "surrender", "surr"):
        return "R", []

    # Shorthand: "H 5", "D 10", "h5", "d10"
    parts = s.split(None, 1)
    head = parts[0].upper()
    if len(parts) == 2 and head in ("H", "HIT", "D", "DOUBLE", "DBL"):
        return head[0], parse_cards(parts[1])
    if len(head) > 1 and head[0] in ("H", "D"):
        return head[0], parse_cards(s[1:])

    # Plain card(s) entered directly => treat as HIT with that drawn card
    return "H_CARD", parse_cards(s)


def play_round(shoe: Shoe, rules: Rules, round_num: int) -> bool:
    """Runs one interactive round. Returns False to quit."""
    round_start_counts = shoe.counts.copy()
    print("\n" + "-" * 68)
    print(f"ROUND #{round_num} | {shoe.status_line()}")
    if shoe.total_remaining() < 30:
        print("  ! Low shoe (<30 cards left) — type 'shuffle' to reset.")

    # Optional pre-round cards (burn / other players dealt before you)
    cmd, _ = prompt_cards(
        "Pre-round seen cards (Enter if none | status/shuffle/undo/quit): ",
        shoe,
        allow_empty=True,
        allow_commands=True,
    )
    if cmd == "QUIT":
        return False
    if cmd == "SHUFFLE":
        shoe.reset()
        print("  -> Shoe shuffled to 6 fresh decks (312 cards).")
        return True
    if cmd == "UNDO":
        print("  -> Undid last card entry." if shoe.undo() else "  -> Nothing to undo.")
        return True
    if cmd == "CANCEL":
        return True

    # Stage 1: Dealer upcard
    cmd, up_list = prompt_cards(
        "Dealer upcard (A,2-9,10/T/J/Q/K): ",
        shoe,
        exact_count=1,
        allow_commands=True,
    )
    if cmd == "QUIT":
        return False
    if cmd == "SHUFFLE":
        shoe.reset()
        print("  -> Shoe shuffled.")
        return True
    if cmd == "UNDO":
        shoe.undo()
        return True
    if cmd == "CANCEL":
        shoe.counts = round_start_counts
        return True
    upcard = up_list[0]

    # Stage 2: Player's initial 2 cards
    cmd, pcards = prompt_cards(
        "Your 2 cards (e.g. '8 8', 'A7', 'K 6'): ",
        shoe,
        exact_count=2,
        allow_commands=True,
    )
    if cmd == "QUIT":
        return False
    if cmd == "SHUFFLE":
        shoe.reset()
        print("  -> Shoe shuffled.")
        return True
    if cmd in ("UNDO", "CANCEL"):
        shoe.counts = round_start_counts
        return True

    ptotal, _ = hand_total(pcards)
    player_has_bj = ptotal == 21
    dealer_bj_revealed = False

    if upcard == 1:
        print_insurance_info(shoe, player_has_bj, rules)

    if player_has_bj:
        if upcard in (1, 10) and rules.us_peek:
            print(f"  >>> BLACKJACK! {format_hand(pcards)} vs {RANK_LABELS[upcard]}")
            ans = input("  Did dealer also have BJ? (type 'bj' if yes, Enter if no): ").strip().lower()
            if ans in ("bj", "dbj", "y", "yes"):
                hole = 10 if upcard == 1 else 1
                try:
                    shoe.remove([hole])
                    dealer_bj_revealed = True
                    print(f"  -> Push (dealer hole {RANK_LABELS[hole]} removed).")
                except ValueError as e:
                    print(f"  ! {e}")
        else:
            print(f"  >>> BLACKJACK! {format_hand(pcards)} — pays {rules.blackjack_payout:g}:1!")
    else:
        # Stage 3: Decision loop across hand(s) (handles splits & resplits)
        hands: list[dict] = [
            {"cards": pcards, "is_split": False, "is_split_aces": False}
        ]
        total_hands = 1
        idx = 0

        while idx < len(hands) and not dealer_bj_revealed:
            h = hands[idx]
            label = f"Hand {idx+1}/{len(hands)}" if len(hands) > 1 else "Hand"

            # Deal second card onto a newly split hand
            if h["is_split"] and len(h["cards"]) == 1:
                cmd, sc = prompt_cards(
                    f"{label} [{RANK_LABELS[h['cards'][0]]}, ?] drawn card: ",
                    shoe,
                    exact_count=1,
                    allow_commands=True,
                )
                if cmd == "QUIT":
                    return False
                if cmd == "CANCEL":
                    shoe.counts = round_start_counts
                    return True
                if cmd == "UNDO":
                    shoe.undo()
                    continue
                h["cards"].extend(sc)

            while True:
                cards = h["cards"]
                ht, _ = hand_total(cards)
                if ht > 21:
                    print(f"  {label}: {format_hand(cards)} -> BUST")
                    break

                # Split Aces stop after 1 card unless RSA triggers
                can_resplit_aces = (
                    h["is_split_aces"]
                    and len(cards) == 2
                    and cards[0] == 1
                    and cards[1] == 1
                    and rules.rsa
                    and total_hands < rules.max_hands
                )
                if h["is_split_aces"] and not can_resplit_aces:
                    print(f"  {label}: {format_hand(cards)} -> SPLIT ACE (auto-STAND)")
                    break

                if ht == 21:
                    print(f"  {label}: {format_hand(cards)} -> 21 (auto-STAND)")
                    break

                moves = evaluate_moves(
                    cards,
                    upcard,
                    shoe,
                    rules,
                    is_split=h["is_split"],
                    is_split_aces=h["is_split_aces"],
                    current_num_hands=total_hands,
                )
                best_code, best_ev = moves[0]

                print(
                    f"\n  {label}: {format_hand(cards)} vs Dealer {RANK_LABELS[upcard]}"
                )
                print(
                    f"  >>> BEST MOVE: {ACTION_NAMES[best_code]}  (EV: {best_ev:+.4f})"
                )
                for code, ev in moves:
                    marker = "  <-- BEST" if code == best_code else ""
                    print(f"      {ACTION_NAMES[code]:<10}: {ev:+.4f}{marker}")

                peek_note = (
                    " | bj=dealer BJ"
                    if (rules.us_peek and upcard in (1, 10) and idx == 0 and len(cards) == 2 and not h["is_split"])
                    else ""
                )
                raw_act = input(
                    f"  Action [Enter={best_code}, H/S/D/P/R, or drawn card{peek_note}]: "
                )
                try:
                    act, extra = parse_action_input(raw_act, best_code)
                except ValueError as e:
                    print(f"  ! {e}")
                    continue

                if act in ("QUIT", "Q", "EXIT"):
                    return False
                if act in ("STATUS", "SHOE", "COUNTS"):
                    print(shoe.full_breakdown())
                    continue
                if act == "CANCEL":
                    shoe.counts = round_start_counts
                    return True
                if act == "UNDO":
                    if len(cards) > 2 and shoe.undo():
                        cards.pop()
                        print("  -> Undid last hit card.")
                    else:
                        print("  -> Type 'cancel' to abort and reset this round.")
                    continue
                if act in ("BJ", "DBJ"):
                    if upcard in (1, 10):
                        hole = 10 if upcard == 1 else 1
                        try:
                            shoe.remove([hole])
                            dealer_bj_revealed = True
                            print(f"  -> Dealer BJ! Hole card {RANK_LABELS[hole]} removed.")
                            break
                        except ValueError as e:
                            print(f"  ! {e}")
                            continue
                    print("  ! Dealer can only have BJ with A or 10 showing.")
                    continue

                if act == "S":
                    break
                if act == "R":
                    if rules.late_surrender and len(cards) == 2 and not h["is_split"] and rules.us_peek:
                        print("  -> Surrendered (lost 0.5u).")
                        break
                    print("  ! Surrender is not legal right now.")
                    continue
                if act == "P":
                    if (
                        len(cards) == 2
                        and cards[0] == cards[1]
                        and total_hands < rules.max_hands
                        and (not h["is_split_aces"] or rules.rsa)
                    ):
                        r = cards[0]
                        is_ace = r == 1
                        h["cards"] = [r]
                        h["is_split"] = True
                        h["is_split_aces"] = is_ace
                        hands.insert(
                            idx + 1,
                            {"cards": [r], "is_split": True, "is_split_aces": is_ace},
                        )
                        total_hands += 1
                        print(f"  -> Split into {total_hands} total hands.")
                        # Draw card for current split hand immediately
                        cmd, sc = prompt_cards(
                            f"  {label} [{RANK_LABELS[r]}, ?] drawn card: ",
                            shoe,
                            exact_count=1,
                            allow_commands=True,
                        )
                        if cmd == "QUIT":
                            return False
                        if cmd == "CANCEL":
                            shoe.counts = round_start_counts
                            return True
                        if cmd == "UNDO":
                            shoe.undo()
                            continue
                        h["cards"].extend(sc)
                        continue
                    print("  ! Split is not legal right now.")
                    continue
                if act == "D":
                    ht_now, hs_now = hand_total(cards)
                    if not double_allowed(len(cards), ht_now, hs_now, h["is_split"], h["is_split_aces"], rules):
                        print("  ! Double is not legal right now.")
                        continue
                    if extra:
                        if len(extra) != 1:
                            print("  ! Double takes exactly 1 card.")
                            continue
                        try:
                            shoe.remove(extra)
                            cards.extend(extra)
                        except ValueError as e:
                            print(f"  ! {e}")
                            continue
                    else:
                        cmd, dc = prompt_cards(
                            f"  Double card drawn: ",
                            shoe,
                            exact_count=1,
                            allow_commands=True,
                        )
                        if cmd == "QUIT":
                            return False
                        if cmd == "CANCEL":
                            shoe.counts = round_start_counts
                            return True
                        cards.extend(dc)
                    print(f"  {label}: {format_hand(cards)} -> DOUBLED (done)")
                    break
                if act == "H_CARD":
                    try:
                        shoe.remove(extra)
                        cards.extend(extra)
                    except ValueError as e:
                        print(f"  ! {e}")
                    continue
                if act == "H":
                    if extra:
                        try:
                            shoe.remove(extra)
                            cards.extend(extra)
                        except ValueError as e:
                            print(f"  ! {e}")
                    else:
                        cmd, hc = prompt_cards(
                            f"  Hit card drawn: ",
                            shoe,
                            exact_count=1,
                            allow_commands=True,
                        )
                        if cmd == "QUIT":
                            return False
                        if cmd == "CANCEL":
                            shoe.counts = round_start_counts
                            return True
                        cards.extend(hc)
                    continue

                print("  ! Unrecognized action.")

            idx += 1

    # Stage 4: Remaining cards revealed at end of round
    hole_note = (
        "other players' cards"
        if dealer_bj_revealed
        else "dealer hole/draws + other players' cards"
    )
    cmd, _ = prompt_cards(
        f"End of round — enter {hole_note} (Enter if none): ",
        shoe,
        allow_empty=True,
        allow_commands=True,
    )
    if cmd == "QUIT":
        return False
    if cmd == "SHUFFLE":
        shoe.reset()
        print("  -> Shoe shuffled.")
    elif cmd == "UNDO":
        shoe.undo()
    return True


def main() -> None:
    rules = configure_rules()
    shoe = Shoe(num_decks=rules.num_decks)
    print(
        "\nCard format: A/1=Ace, 2-9, 10/T/J/Q/K/0=Ten. "
        "Spaces optional ('K6', '10 A', '88')."
    )
    print(
        "Commands anywhere: status | burn <cards> | undo | cancel | shuffle | quit\n"
    )
    round_num = 1
    while True:
        try:
            keep_going = play_round(shoe, rules, round_num)
            if not keep_going:
                print("\nExiting. Final shoe state:")
                print(shoe.full_breakdown())
                break
            round_num += 1
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break


if __name__ == "__main__":
    main()