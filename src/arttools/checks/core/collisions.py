"""Results that land in one cycle: two of them in one register, or in two registers that share a write port."""

from __future__ import annotations

import functools
import itertools
import re
from collections.abc import Callable

import numpy as np

from ... import isa
from ...isa.state import BLOCK, OFF, PER_CORE, blank, get, put, randomize, window
from ...sim.pipeline import Role, roles
from ...sim.write_ports import port
from ..cases import RUNNABLE, Case
from ..conflicts import fits
from ..fuzz import fuzz
from ..leaves import canonical, leaves_of
from ..report import Report, part
from ..sweep import Job, Result, judge, on_npu, sweep
from ..work import spread

FILES = {"r": r"r|l", "p": "p", "m": "m", "dn": "dn", "dj": "dj", "dc": "dc", "vector": r"x|w|y|ex|ey|q|qx|qy|qex|qey|el|eh", "accumulator": "bm|cm|dm",
         "store fifo": "sf", "load fifo": r"lf|lf0|lf1|lfe", "s": "s", "control": r"cr\w+|\w+Sign[01]", "status": r"sr\w+"}
LOOPS = {"sp", "lc", "ls", "le", "lr", "CORE_ID"}
ADDRESSES = ("p", "m", "dn", "dj", "dc")

Group = tuple[str, str, int, str, str]  # file, slot, cycle of the result, port ("own": nothing shares it), how the instruction names the register


def file_of(reg: str) -> str | None:
    return next((f for f, p in FILES.items() if re.fullmatch(p, isa.kind(reg))), None)


def group_of(name: str, w: Role) -> Group | None:
    """The result's group; None for a flag, which is ORed to its register."""
    f = file_of(w.reg)
    if not f or w.sticky or w.reg == "sp":
        return None
    slot = isa.INS[name]["slot"]
    shared = port(name, slot, w.name, w.reg, w.cycle, (0, "own"))[1]
    how = "tied" if w.name.endswith("_out") or w.name.startswith("dc") else "flag" if w.name.startswith("def ") else "result"
    return f, slot, w.cycle, shared if isinstance(shared, str) else "own", how


@functools.lru_cache(None)
def groups() -> dict[Group, list[tuple[str, str]]]:
    """Group -> the (instruction, operand) with a result of it. Two results in one register can only differ in what a group holds."""
    rng = np.random.default_rng(0)
    out: dict[Group, set[tuple[str, str]]] = {}
    for n in RUNNABLE:
        d = isa.INS[n]
        if n.startswith("NOP") or "cntr" in n or "[sp" in d["asm"]:
            continue
        # every kind of register that a result may go to, a few draws each
        wanted = {(o["name"], isa.kind(x)): x for o in d["operands"] if o["dir"] == "out" and "tied" not in o for x in isa.CLASSES.get(o["class"], ())}
        for operand, register in [*((o, x) for (o, _), x in wanted.items()), *[("", "")] * 4]:
            for _ in range(8):
                ops = isa.random_ops(n, rng) | ({operand: register} if operand else {})
                for o in d["operands"]:
                    if "tied" in o:
                        ops[o["name"]] = ops[o["tied"]]
                try:
                    c = Case(n, ops, rng)
                    c.ins.word()
                except (ValueError, AssertionError, KeyError):
                    continue
                if LOOPS & {str(v) for v in c.ops.values()}:
                    continue
                for w in roles(c.ins)[1]:
                    if g := group_of(n, w):
                        out.setdefault(g, set()).add((n, w.name))
                break
    return {k: sorted(v) for k, v in sorted(out.items())}


def shared(a: Role, b: Role) -> list[tuple[int, int]]:
    """The bytes of both."""
    return [(max(o, q), min(o + k, q + m)) for o, k in a.leaves for q, m in b.leaves if max(o, q) < min(o + k, q + m)]


def draw(name: str, role: str, g: Group, rng: np.random.Generator, *, like: Role | None = None) -> tuple[Case, Role] | None:
    """A case of ``name`` whose result ``role`` is of the group ``g`` and, with ``like``, shares bytes with it."""
    d = isa.INS[name]
    operand = next((o for o in d["operands"] if o["name"] == role and "tied" not in o), None)
    choices = [x for x in isa.CLASSES.get(operand["class"], ()) if file_of(x) == g[0]] if operand else []
    if like is not None and choices:
        same = [x for x in choices if shared(like, Role("", x, 1, "", False))]
        choices = ([like.reg] if like.reg in same else same) or choices
    for _ in range(60):
        ops = isa.random_ops(name, rng)
        if choices:
            ops[role] = str(rng.choice(choices))
            for o in d["operands"]:
                if "tied" in o:
                    ops[o["name"]] = ops[o["tied"]]
        try:
            c = Case(name, ops, rng)
            c.ins.word()
        except (ValueError, AssertionError, KeyError):
            continue
        if LOOPS & {str(v) for v in c.ops.values()}:
            continue
        for w in roles(c.ins)[1]:
            if w.name == role and group_of(name, w) == g and (like is None or shared(like, w)):
                return c, w
    return None


def _addresses(c: Case) -> set[str]:
    """The registers that ``prepare`` sets for the case's address."""
    if c.name.startswith("VLDB_4x"):
        return {str(c.ops["src"])}
    return {str(x) for x in (c.pointer, c.ops.get("dj"), c.ops.get("pos")) if x}


def _one_address(a: Case, b: Case) -> bool:
    """Whether the two take their addresses from one register, so that only one of them would be where ``prepare`` puts it. Not for two of the store
    FIFO, which stay at the pointer."""
    stream = lambda c: c.pointer == "p2" and "p2, sf" in c.asm
    return bool(_addresses(a) & _addresses(b)) and not (stream(a) and stream(b))


def body(a: Case, b: Case, d: int) -> list | None:
    """``b`` issued ``d`` cycles after ``a`` (0: in its bundle); None where they do not fit into one bundle."""
    out = [[a.ins, b.ins]] if not d else [a.ins, *([d - 1] if d > 1 else []), b.ins]
    try:
        isa.program(out, pad=False)
    except (ValueError, AssertionError):
        return None
    return out


def states(rng: np.random.Generator, a: Case, b: Case) -> np.ndarray:
    """16 random states, address registers of 20 bits, with the pointers of both."""
    s = randomize(blank(PER_CORE), rng)
    for r, (o, _) in OFF.items():
        if re.fullmatch(r"(p|m|dn|dj|dc)\d", r):
            s[:, o + 2] &= 0xF
            s[:, o + 3] = 0
    canonical(s)
    for c in (a, b):  # (only what accesses memory: prepare takes the index in the brackets of a vfloor for an address and would move p2)
        c.rng = rng
        if c.pointer or c.name.startswith("VLDB_4x"):
            c.prepare(s, 0)
    return s


# --- two results in one register ---------------------------------------------------------------------------------------

def _meet_alone(a: Case, wa: Role, b: Case, wb: Role) -> bool:
    """Whether the two meet in nothing but the one register."""
    (ra, sa), (rb, sb) = roles(a.ins), roles(b.ins)
    hit = lambda x, y: any(shared(p, q) for p in x for q in y)
    rest = lambda ws, w: [x for x in ws if x.name != w.name and not x.sticky]
    return not (hit(rest(sa, wa), [*sb, *rb]) or hit(rest(sb, wb), [*sa, *ra]))


def _one_register_jobs(item: tuple[Group, Group, int], rng: np.random.Generator) -> list[Job]:
    ga, gb, reps = item
    d = ga[2] - gb[2]
    da, db = groups()[ga], groups()[gb]
    out = []
    for _ in range(reps):
        for _try in range(12):
            (na, role_a), (nb, role_b) = da[int(rng.integers(len(da)))], db[int(rng.integers(len(db)))]
            if not d and isa.INS[na]["slot"] == isa.INS[nb]["slot"]:
                continue
            x = draw(na, role_a, ga, rng)
            y = x and draw(nb, role_b, gb, rng, like=x[1])
            if not x or not y or not _meet_alone(*x, *y) or _one_address(x[0], y[0]):
                continue
            code = body(x[0], y[0], d)
            if code is None:
                continue
            out.append(Job(code, states(rng, x[0], y[0]), f"two results in one {ga[0]} register"))
            break
    return out


@part
def one_register(r: Report) -> None:
    """Of two results for one register in one cycle, those of one write port leave the later one, those of different ports are ORed or one port wins.

    Every two kinds of results (slot, cycle, port) that can land together in one register of each file, on random registers and states, against the simulator."""
    g = groups()
    pairs = [(ga, gb) for (ga, _), (gb, _) in itertools.product(g.items(), repeat=2)
             if ga[0] == gb[0] and ga[2] >= gb[2] and (ga[2] > gb[2] or (ga[1] != gb[1] and ga <= gb))]
    if r.quick:
        pairs = [pairs[i] for i in r.rng("pairs").choice(len(pairs), len(pairs) // 4, replace=False)]
    sweep(r, _one_register_jobs, [(ga, gb, r.pick(8, 1)) for ga, gb in pairs], group=16)


# --- results in different registers of one port --------------------------------------------------------------------------

Member = tuple[str, str, Group]  # instruction, operand, group
Pair = tuple[Case, Role, Case, Role, int]  # the first and its result on the port, the second and its, the distance
Rule = Callable[[Pair, np.ndarray, np.ndarray, np.ndarray, np.ndarray], list[tuple[str, np.ndarray, np.ndarray]]]


@functools.lru_cache(None)
def on_port(name: str, rule: str) -> list[Member]:
    out = [(n, role, g) for g, members in groups().items() if g[3] == name for n, role in members]
    # (the data bus: only loads and moves, not fills, pops, pushes and flushes, which bring their own data)
    return [m for m in out if m[2][1] in ("lda", "mv") and not re.search("FILL|POP|PUSH|FLUSH", m[0])] if rule in ("bus", "bank") else out


def pair_on(name: str, rule: str, rng: np.random.Generator, *, d: int) -> Pair | None:
    """Two instructions that share no register, with results on the port that land together, ``d`` cycles apart."""
    members, want = on_port(name, rule), WANTED.get(rule)
    cycles = sorted({g[2] for _, _, g in members})
    later = [c for c in cycles if c + d in cycles]
    if not later:
        return None
    for _ in range(200):
        c = later[int(rng.integers(len(later)))]
        firsts, seconds = [m for m in members if m[2][2] == c + d], [m for m in members if m[2][2] == c]
        na, role_a, ga = firsts[int(rng.integers(len(firsts)))]
        nb, role_b, gb = seconds[int(rng.integers(len(seconds)))]
        if not d and (isa.INS[na]["slot"] == isa.INS[nb]["slot"] or not fits(na, nb)):
            continue
        x, y = draw(na, role_a, ga, rng), draw(nb, role_b, gb, rng)
        if not x or not y:
            continue
        (a, wa), (b, wb) = x, y
        (rx, wx), (ry, wy) = _used(a), _used(b)
        if wx & (ry | wy) or wy & rx or _one_address(a, b) or any(_own_overlap(c_, w) for c_, w in ((a, wa), (b, wb))):
            continue
        p = a, wa, b, wb, d
        if body(a, b, d) is not None and (want is None or want(p)):
            return p
    return None


def _used(c: Case) -> tuple[set[str], set[str]]:
    """What a case reads and writes, in the registers' smallest parts, without the flags that are ORed to their register."""
    rd, wr = roles(c.ins)
    return set().union(*(leaves_of(x.reg) for x in rd)), set().union(*(leaves_of(x.reg) for x in wr if not x.sticky))


def _own_overlap(c: Case, w: Role) -> bool:
    """Whether the result's register is also another result of its instruction (a load into the counter that it steps)."""
    return any(x.name != w.name and not x.sticky and shared(x, w) for x in roles(c.ins)[1])


def _ported(item: tuple[str, str, int, int, int]) -> Result:
    """(port, rule, distance, pairs, seed): the pairs on the NPU against the simulator, and against what the rule says their two registers hold."""
    name, rule, d, n, seed = item
    rng = np.random.default_rng([seed, d, *f"{name} {rule}".encode()])
    pairs: list[Pair] = []
    misses = 0
    while len(pairs) < n and misses < 4:  # (a port whose results cannot land together at this distance)
        p = pair_on(name, rule, rng, d=d)
        misses = 0 if p else misses + 1
        if p:
            pairs.append(p)
    if not pairs:
        return []
    st = [states(rng, p[0], p[2]) for p in pairs]
    codes = [(body(p[0], p[2], d), [p[0].ins], [p[2].ins]) for p in pairs]
    jobs = [Job(c[0], s, f"{name}: as the simulator has it") for c, s in zip(codes, st, strict=True) if c[0] is not None]
    alone = [Job(c[k], s, "alone") for k in (1, 2) for c, s in zip(codes, st, strict=True)]
    out = on_npu(jobs + alone)
    m = len(pairs)
    result = judge(jobs, out[:m])
    hit = 0
    for k, (p, s) in enumerate(zip(pairs, st, strict=True)):
        both, a, b = out[k], out[m + k], out[2 * m + k]
        hit += bool(((np.where(a != s, a, b) != both) & _registers(p)).any())
        for what, got, want in RULES[rule](p, s, a, b, both):
            wrong = np.flatnonzero((got != want).reshape(PER_CORE, -1).any(1))
            text = [f"{p[0].ins} ; {d}: {p[2].ins}: NPU {got[i].tobytes().hex()}, expected {want[i].tobytes().hex()}" for i in wrong[:1]]
            result.append((f"{name}: {what}", PER_CORE, len(wrong), text))
    if rule != "apart":  # (else the registers that the choices name do not collide at all)
        result.append((f"{name}: pairs in which one result disturbs the other", m, 0 if hit else m, []))
    return result


def _registers(p: Pair) -> np.ndarray:
    """The bytes of the two results on the port."""
    keep = np.zeros(BLOCK, bool)
    for w in (p[1], p[3]):
        for o, k in w.leaves:
            keep[o:o + k] = True
    return keep


def _bytes(s: np.ndarray, reg: str) -> np.ndarray:
    return get(s, reg).reshape(len(s), -1).view(np.uint8)


def _later(p: Pair, s: np.ndarray, a: np.ndarray, b: np.ndarray, both: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """The one issued last is written, the other register keeps its old value."""
    return [("the later one's result", _bytes(both, p[3].reg), _bytes(b, p[3].reg)), ("the earlier one's register", _bytes(both, p[1].reg), _bytes(s, p[1].reg))]


def _ored(p: Pair, s: np.ndarray, a: np.ndarray, b: np.ndarray, both: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Of one bundle: the or of both goes to the register of the mv or lng slot, else of the st slot; the other keeps its old value."""
    order = ("lda", "alu", "st", "mv", "lng")
    first = order.index(isa.INS[p[0].name]["slot"]) > order.index(isa.INS[p[2].name]["slot"])
    (win, mine), (lose, _) = ((p[1], a), (p[3], b)) if first else ((p[3], b), (p[1], a))
    value = _bytes(mine, win.reg) | _bytes(b if first else a, lose.reg)
    return [("the or of both", _bytes(both, win.reg), value), ("the other register", _bytes(both, lose.reg), _bytes(s, lose.reg))]


def _banks(reg: str) -> set[int]:
    """The banks of an x or y register on the x port: the lower and upper halves of even (0) and odd (1) registers."""
    return {int(leaf[2:]) % 2 for leaf in leaves_of(reg)}


def _x_later(p: Pair, s: np.ndarray, a: np.ndarray, b: np.ndarray, both: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """The later result is right; an earlier x register keeps its old value in the same banks, and else gets the later one's data."""
    out = [("the later one's result", _bytes(both, p[3].reg), _bytes(b, p[3].reg))]
    if re.fullmatch(r"x\d+", p[1].reg) and re.fullmatch(r"x\d+", p[3].reg):
        same = _banks(p[1].reg) & _banks(p[3].reg)
        what = "an earlier x register in the same banks keeps its old value" if same else "an earlier x register in other banks gets the later result"
        out.append((what, _bytes(both, p[1].reg), _bytes(s, p[1].reg) if same else _bytes(b, p[3].reg)))
    elif re.fullmatch(r"x\d+", p[1].reg) and re.fullmatch(r"y\d+", p[3].reg):
        out.append(("an earlier x register meets a y result and keeps its old value", _bytes(both, p[1].reg), _bytes(s, p[1].reg)))
    return out


def _parts_apart(p: Pair, s: np.ndarray, a: np.ndarray, b: np.ndarray, both: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """x, e and q parts never disturb each other."""
    return [("an x, an e or a q register beside another of these kinds", np.concatenate([_bytes(both, p[1].reg), _bytes(both, p[3].reg)], 1),
             np.concatenate([_bytes(a, p[1].reg), _bytes(b, p[3].reg)], 1))]


def _accumulator(p: Pair, s: np.ndarray, a: np.ndarray, b: np.ndarray, both: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    return [("the later one's result", _bytes(both, p[3].reg), _bytes(b, p[3].reg))]


def _bus(p: Pair, s: np.ndarray, a: np.ndarray, b: np.ndarray, both: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Loads and moves share one data bus: of two banks both get the later data."""
    return [("the later one's result", _bytes(both, p[3].reg), _bytes(b, p[3].reg)),
            ("the earlier one's bank takes the later one's data", _bytes(both, p[1].reg), _bytes(b, p[3].reg))]


def _one_bank(p: Pair, s: np.ndarray, a: np.ndarray, b: np.ndarray, both: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """A bank writes only the register of its last instruction."""
    return [("in one bank, the later one's result", _bytes(both, p[3].reg), _bytes(b, p[3].reg)),
            ("in one bank, the earlier one's register keeps its old value", _bytes(both, p[1].reg), _bytes(s, p[1].reg))]


def _reads_apart(p: Pair) -> bool:
    """Whether two of one bundle stay clear of the read ports that they could share, where one would get the other's source: that of the address
    registers read as data, and the second one of the r registers (add.nc's second source, the data of movs)."""
    def sources(c: Case, files: tuple[str, ...]) -> list[str]:
        d = isa.INS[c.name]
        return [o["name"] for o in d["operands"] if o["dir"] == "in" and o["name"] not in ("ptr", "mod") and isinstance(c.ops[o["name"]], str)
                and isa.kind(str(c.ops[o["name"]])) in files]
    a, b = p[0], p[2]
    second = lambda x, y: x.name.startswith("ADD_NC") and "s1" in sources(x, ("r",)) and y.name == "MOVS" and bool(sources(y, ("r",)))
    return not (sources(a, ADDRESSES) and sources(b, ADDRESSES)) and not second(a, b) and not second(b, a)


def _same_bank(p: Pair) -> bool:
    """lfl0 and lfl1 share a bank, and so do lfh0 and lfh1."""
    return p[1].reg[:2] == "lf" and p[1].reg[:3] == p[3].reg[:3]


def _kinds_apart(p: Pair) -> bool:
    kind = lambda reg: next((k for k, p in (("x", r"[xwy]\d+|w[lh]\d+"), ("e", r"e[lh]\d+"), ("q", r"q[lh]?\d")) if re.fullmatch(p, reg)), "")
    return bool(kind(p[1].reg) and kind(p[3].reg)) and kind(p[1].reg) != kind(p[3].reg)


RULES: dict[str, Rule] = {"later": _later, "or": _ored, "x": _x_later, "apart": _parts_apart, "acc": _accumulator, "bus": _bus, "bank": _one_bank}
WANTED: dict[str, Callable[[Pair], bool]] = {"apart": _kinds_apart, "x": lambda p: not _kinds_apart(p), "bus": lambda p: not _same_bank(p),
                                             "bank": _same_bank, "or": _reads_apart}


def _run(r: Report, items: list[tuple[str, str, int, int]]) -> None:
    """(port, rule, distance, pairs): the results are counted by label."""
    total: dict[str, list] = {}
    for result in spread(_ported, [(*x, r.seed) for x in items]):
        for label, n, bad, texts in result:
            t = total.setdefault(label, [0, 0, []])
            t[0] += n
            t[1] += bad
            t[2] += texts
    for label, (n, bad, texts) in total.items():
        r.count(label, n, bad, texts)


def _distances(name: str, rule: str = "") -> list[int]:
    cycles = {g[2] for _, _, g in on_port(name, rule)}
    return sorted({a - b for a in cycles for b in cycles if a >= b})


def _one_bank_ports() -> list[str]:
    return sorted({g[3] for g in groups() if g[3] in ("r WA", "r L", *ADDRESSES) or g[3].endswith("Sign")})


@part
def later_result_wins(r: Report) -> None:
    """Of two results of different bundles that meet on a port of r, l, p, m, dn, dj, dc or of a pair of sign registers, the later instruction's is
    written; the earlier one's register keeps its old value."""
    items = [(name, "later", d, r.pick(96, 16)) for name in _one_bank_ports() for d in _distances(name) if d]
    _run(r, items)


@part
def one_bundle_ored(r: Report) -> None:
    """Results of one bundle on the port of p, m, dn, dj, dc or of a sign pair give their OR to one register, that of the mv or lng slot, else of the st
    slot; the other register keeps its old value."""
    _run(r, [(name, "or", 0, r.pick(192, 32)) for name in _one_bank_ports() if not name.startswith("r ") and 0 in _distances(name)])


@part
def vector_ports(r: Report) -> None:
    """On a write port of the x registers the later instruction's result lands right, an earlier register gets a part of it or keeps its old value by the
    banks it shares, and x, e and q parts do not disturb each other."""
    items = [(name, "x", d, r.pick(192, 24)) for name in ("x A", "x B") for d in _distances(name)]
    items += [(name, "apart", d, r.pick(96, 16)) for name in ("x A", "x B") for d in _distances(name)]
    _run(r, items)


@part
def accumulator_port(r: Report) -> None:
    """On the accumulator port of loads and the mv slot the later instruction's result lands right; the earlier register's quarters follow four banks and lanes."""
    _run(r, [("acc L0", "acc", d, r.pick(192, 24)) for d in _distances("acc L0")])


@part
def fifo_data_bus(r: Report) -> None:
    """FIFO register loads and moves share one data bus: two that meet both write the later one's data, and a bank writes its last instruction's register."""
    _run(r, [("fifo", rule, d, r.pick(192, 24)) for rule in ("bus", "bank") for d in _distances("fifo", rule) if d])


FIFO_PARTS = ("lfl0", "lfl1", "lfh0", "lfh1", "lfe", "sfl", "sfh")


def _bus_jobs(item: tuple[str, str, int], rng: np.random.Generator) -> list[Job]:
    stored, moved, _ = item
    s = fuzz(blank(PER_CORE), rng)
    put(s, "p3", window(np.arange(PER_CORE)).astype(np.uint32) + 256)
    store, move = isa.I("VST_dmx_sts_fifohl_idx_imm", src=stored, ptr="p3", imm=0), isa.I("VMOV_alu_mv_mv_x", dst="x6", src=moved)
    return [Job([[store, move], isa.I(f"VMOV_alu_mv_mv_bus{rng.integers(3)}", dst="x0"), 8], s, "vst of a FIFO register beside a vmov of one, then vmov.bus")]


@part
def vector_bus_after_a_conflict(r: Report) -> None:
    """The vector bus of the mv slot keeps what it carried, not what the register holds: behind a vmov that got the OR of two FIFO registers, because a vst of another
    one was in its bundle, a vmov.bus reads that OR."""
    sweep(r, _bus_jobs, list(itertools.product(FIFO_PARTS, FIFO_PARTS, range(r.pick(12, 2)))), group=128)
