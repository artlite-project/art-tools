"""The core's stream and cascade moves (``mov ms``, ``mov .., ss``, ``vmov mcd``, ``vmov .., scd``): what they do and what the links between them hold.

A stream is tested over a loopback of a core's stream output to its own input, a cascade between two cores (``npu.links``). On whole states one test of a
stream move is one core: what it reads it has sent first, what it sends it reads back. A test of a cascade move is two cores: test i (rows 0 and 2 of a
column) receives what test i + 16 sends. Every test leaves the links empty. The times of the links are in ``link_timing``."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import numpy as np

from ... import isa
from ...isa import I
from ...isa.state import BLOCK, PER_CORE, blank, done, get, put, window
from ...npu.harness import run
from ...npu.links import CASCADE, LOOPBACK, WEST_EAST, row
from ...npu.rig import CORES, DM, Rig
from ...sim import machine
from ...sim import streams as sm
from ..code import END, MOVE, STORE, assemble, movx
from ..fuzz import fuzz
from ..report import Report, compare, describe_state, part
from ..sweep import Result
from ..work import spread

READS = ["MOV_lda", "MOV_nb_lda"]
WRITES = sm.FORMS_MOV + sm.FORMS_PH + sm.FORMS_CPH
SENDS = ["VMOV_st_mv_mcd_x", "VMOV_st_mv_mcd_bm"]
RECEIVES = ["VMOV_lda_mv_scd_x", "VMOV_lda_mv_scd_bm", "VMOV_0_mv_scd_cm", "VMOV_1_mv_scd_cm", "VMOV_0_mv_scd_dm_imm", "VMOV_1_mv_scd_dm_imm",
            "VMOV_2", "VMOV_3", "VMOV_lda_mv_scd_dm_reg", "VMOV_lda_mv_scd_dm_dyn"]
DEFS = sorted(READS + WRITES + SENDS + RECEIVES)
LANES = [f"bm{h}0" for h in ("ll", "lh", "hl", "hh")]  # the four 512-bit parts of dm0


# --- moves and programs ------------------------------------------------------------------------------------------------

def mv(dst: str, src: str) -> I:
    return I(MOVE, dst=dst, src=src)


def store(src: str, ptr: str = "p0") -> I:
    return I(STORE, src=src, ptr=ptr, imm=4)


def inc(reg: str) -> I:
    return I("ADD_add_r_ri", d0=reg, s0=reg, imm=1)


def write(src: str) -> I:
    """A word without TLAST."""
    return I("MOV_st_mMStream_tlast_imm", src=src)


def write_last(src: str) -> I:
    return I("MOV_tlast", src=src)


def write_nb(src: str) -> I:
    return I("MOV_nb_st_mMStream_tlast_imm", src=src)


def write_last_nb(src: str) -> I:
    return I("MOV_nb_tlast", src=src)


def read(dst: str) -> I:
    return I("MOV_lda", dst=dst)


def read_nb(dst: str) -> I:
    return I("MOV_nb_lda", dst=dst)


def send(src: str = "x0") -> I:
    return I("VMOV_st_mv_mcd_x", src=src)


def receive(dst: str = "x1") -> I:
    return I("VMOV_lda_mv_scd_x", dst=dst)


def receive_at(dst: str) -> I:
    """vmov dm, scd, r31."""
    return I("VMOV_lda_mv_scd_dm_reg", dst=dst, c="r31")


def receive_incr(dst: str) -> I:
    """vmov dm, scd, r31++."""
    return I("VMOV_lda_mv_scd_dm_dyn", dst=dst, r_out="r31", r="r31")


def at(d: int, ins: object) -> list:
    """``ins`` d bundles (>= 1) behind the item before."""
    return [*([d - 1] if d > 1 else []), ins]


def program(body: list) -> bytes:
    return assemble([*body, *END])


ENABLE = [movx("r15", 1), 8, mv("crSCDEn", "r15"), mv("crMCDEn", "r15"), 8]
HEAD = [movx("p0", DM), movx("r1", 0x100), movx("r2", 0x200), 8]
IDLE = program(ENABLE)
DRAIN = program([x for _ in range(90) for x in (read_nb("r4"), 8)])  # empties a loopback


def cores(programs: list[bytes], setup: list, data: np.ndarray | None = None, *, out_len: int = 4096, cycles: int = 1 << 16) -> np.ndarray:
    """A program per core -> uint32 [n, out_len / 4] of the data memories."""
    with Rig() as rig:
        return rig.run(programs, data, out_len=out_len, cycles=cycles, setup=setup).view(np.uint32)


def pairs(receivers: list[bytes], senders: list[bytes], data: np.ndarray | None = None, *, west: bool = False, out_len: int = 4096,
          cycles: int = 1 << 16) -> tuple[np.ndarray, np.ndarray]:
    """Receiver k takes the cascade of sender k: the sender is its northern neighbour (with ``west`` the western one). data: [2 n, bytes], receiver k's
    in row 2 k and sender k's in row 2 k + 1. -> (the receivers' data memories, the senders')."""
    n = len(receivers)
    assert len(senders) == n
    if not west:
        out = cores([p for x in zip(receivers, senders, strict=True) for p in x], CASCADE, data, out_len=out_len, cycles=cycles)
        return out[::2], out[1::2]
    got: list[list[np.ndarray]] = [[], []]
    for first in range(0, n, 16):
        m = min(16, n - first)
        at_receiver = [8 * (k // 4) + k % 4 + 4 for k in range(m)]
        programs = [IDLE] * (at_receiver[-1] + 1)
        for k, c in enumerate(at_receiver):
            programs[c], programs[c - 4] = receivers[first + k], senders[first + k]
        d = None
        if data is not None:
            d = np.zeros((len(programs), data.shape[1]), np.uint8)
            d[at_receiver], d[[c - 4 for c in at_receiver]] = data[2 * first:2 * (first + m):2], data[2 * first + 1:2 * (first + m):2]
        out = cores(programs, WEST_EAST, d, out_len=out_len, cycles=cycles)
        got[0].append(out[at_receiver])
        got[1].append(out[[c - 4 for c in at_receiver]])
    return np.concatenate(got[0]), np.concatenate(got[1])


# --- whole states: programs --------------------------------------------------------------------------------------------

def is_cascade(name: str) -> bool:
    return bool({"scd", "mcd"} & set(re.findall(r"\w+", isa.INS[name]["asm"])))


def free(ins: I, k: int, pool: range = range(16, 28)) -> list[str]:
    """k registers that are no operand of ``ins``."""
    used = {str(v) for v in ins.ops.values()}
    return [f"r{j}" for j in pool if f"r{j}" not in used][:k]


def read_programs(ins: I, n: int, rng: np.random.Generator) -> list[list]:
    """Words r1, r2 (r3) are sent, ``ins`` reads, the rest is drained. A .nb read also runs on a port with nothing visible."""
    a, b, c, d, e, f = free(ins, 6)
    drain = [10, mv(e, "srSS0"), read_nb(a), 10, mv(b, "srSS0"), read_nb(c), 10, mv(d, "srSS0"), 8]
    heads: list[list] = [[write("r1"), write_last("r2")], [write_last("r1"), write_last("r2")], [write("r1"), write("r2")]]
    if ins.name == "MOV_nb_lda":
        heads += [[write_last("r1"), 12, read_nb(f)], [write("r1"), write_last("r2"), 12, read_nb(f), read_nb(f)],
                  [write("r1"), write("r2"), 12, read_nb(f), read_nb(f)]]
    programs = [[*h, 12, ins, *drain] for h in heads]
    if ins.name == "MOV_nb_lda":  # (one word that waits for its second: the read fails, a third word frees it)
        programs.append([write_last("r1"), write("r2"), 12, read_nb(f), 12, ins, 10, mv(e, "srSS0"), write_last("r3"), 12, read_nb(a), 10, mv(b, "srSS0"),
                         read_nb(c), 10, mv(d, "srSS0"), 8])
    return [programs[k] for k in rng.integers(0, len(programs), n)]


def write_programs(ins: I, n: int) -> list[list]:
    """``ins`` sends, a TLAST word behind it (r0) completes its pair, and three reads show what arrived."""
    a, b, c, d, e, f, g = free(ins, 7)
    return [[ins, 4, mv(a, "srMS0"), write_last("r0"), 20, read_nb(b), 10, mv(c, "srSS0"), read_nb(d), 10, mv(e, "srSS0"), read_nb(f), 10, mv(g, "srSS0"),
             8]] * n


def _enable(cr: str, ins: I) -> list:
    r = free(ins, 1, range(7, 16))[0]
    return [movx(r, 1), 6, mv(cr, r), 8]


def takes(ins: I, states: np.ndarray) -> np.ndarray:
    """In which tests ``ins`` takes a cascade word."""
    m = machine.Machine(states)
    sm.ports(m).feed_cascade(np.zeros((len(states), 64), np.uint8))
    machine.OPS[ins.name](m, machine.Ins(ins))
    return sm.ports(m).cascade.pos == 1


def receiver_programs(ins: I, states: np.ndarray) -> list[list]:
    """For the receiving end of an instruction that reads scd: ``ins``, then, where it took nothing, a vmov that takes the word."""
    dst = str(ins.ops.get("dst", ""))
    drain = receive("x10" if dst == "x11" else "x11")
    a = [ins, 10, *_enable("crSCDEn", ins)]
    b = [*a, drain, 10]
    return [a if t else b for t in takes(ins, states).tolist()]


def sender_programs(ins: I, states: np.ndarray) -> list[list]:
    """For the sending end of a vmov mcd: ``ins``, then, where it sent nothing (crMCDEn 0), a send of x0."""
    a = [ins, 6, *_enable("crMCDEn", ins)]
    b = [*a, send("x0"), 6]
    return [a if e == 1 else b for e in get(states, "crMCDEn").tolist()]


SEND_X0 = [send("x0"), 4]
TAKE_X11 = [receive("x11"), 10]


# --- whole states: the NPU and the simulator ---------------------------------------------------------------------------

def _key(p: list) -> tuple:
    return tuple((i.name, tuple(i.ops.items()), i.extra) if isinstance(i, I) else tuple(_key(i)) if isinstance(i, list) else i for i in p)


def _eastward(n: int) -> np.ndarray:
    """Places for n tests such that test i + 16, which sends to test i, runs in the same row one column further west."""
    assert n % 512 == 0
    pair, sends, slot = np.arange(n) // 32 % 16, np.arange(n) // 16 % 2, np.arange(n) % 16
    core = 8 * (pair // 4) + 4 * (1 - sends) + pair % 4
    return np.arange(n) // 512 * 512 + 16 * core + slot


def on_npu(programs: list[list], states: np.ndarray, setup: list, *, batch: int = 8192) -> np.ndarray:
    """The states after each test's program. setup: LOOPBACK, CASCADE or WEST_EAST (``npu.links``)."""
    if setup is WEST_EAST:  # (the state after a test comes back to its test)
        place = _eastward(len(states))
        test = np.argsort(place)
        return on_npu([programs[t] for t in test], states[test], list(WEST_EAST), batch=batch)[place]
    code: dict[tuple, bytes] = {}
    snippets = []
    for p in programs:
        k = _key(p)
        if k not in code:
            code[k] = isa.program(p, pad=False)
        snippets.append(code[k])
    out = np.empty_like(states)
    for i in range(0, len(states), batch):
        with Rig() as rig:
            out[i:i + batch] = run(rig, snippets[i:i + batch], states[i:i + batch], setup=setup, cycles=1 << 15)
    return out


def _groups(programs: list[list], tests: np.ndarray) -> list[tuple[list, np.ndarray]]:
    g: dict[tuple, tuple[list, list[int]]] = {}
    for t in tests.tolist():
        g.setdefault(_key(programs[t]), (programs[t], []))[1].append(t)
    return [(p, np.array(j)) for p, j in g.values()]


def _machine(states: np.ndarray, tests: np.ndarray, first: int) -> machine.Machine:
    """A machine for some of a batch's tests; first: the batch's place on the NPU (the headers depend on the core)."""
    m = machine.Machine(states[tests])
    m.place = first + tests
    m.base = window(m.place).astype(np.int64)
    m.sp = m.base + BLOCK
    return m


def _execute(m: machine.Machine, p: list) -> None:
    for i in p:
        if isinstance(i, I):
            machine.OPS[i.name](m, machine.Ins(i))


def sim_loopback(programs: list[list], states: np.ndarray, first: int = 0) -> np.ndarray:
    out = states.copy()
    for p, tests in _groups(programs, np.arange(len(states))):
        m = _machine(states, tests, first)
        ports = sm.ports(m)
        ports.loopback = True
        _execute(m, p)
        assert not ports.stalled.any() and not ports.stream.left().any() and not ports.holds.any(), f"the test leaves the link unclean: {p}"
        out[tests] = m.s
    return out


def sim_cascade(programs: list[list], states: np.ndarray, first: int = 0) -> np.ndarray:
    """Test i's cascade input is what test i + 16 sends (rows 1 and 3 send, rows 0 and 2 receive)."""
    n = len(states)
    assert n % 64 == 0
    rows = row(np.arange(n))
    out = states.copy()
    words = np.zeros((n, 4, 64), np.uint8)
    count = np.zeros(n, int)
    for p, tests in _groups(programs, np.flatnonzero(rows % 2 == 1)):
        m = _machine(states, tests, first)
        _execute(m, p)
        ports = sm.ports(m)
        assert not ports.stalled.any(), f"a sender receives: {p}"
        for v, where in ports.cascade_sent:
            t = tests[where]
            if count[t].max(initial=0) == words.shape[1]:
                words = np.concatenate([words, np.zeros_like(words)], 1)
            words[t, count[t]] = v[where]
            count[t] += 1
        out[tests] = m.s
    for p, tests in _groups(programs, np.flatnonzero(rows % 2 == 0)):
        m = _machine(states, tests, first)
        ports = sm.ports(m)
        for k in range(int(count[tests + 16].max(initial=0))):
            ports.feed_cascade(words[tests + 16, k], count[tests + 16] > k)
        _execute(m, p)
        assert not ports.stalled.any() and not ports.cascade.left().any(), f"sends and receives of a pair do not match: {p}"
        out[tests] = m.s
    return out


# --- whole states: tests of an instruction -----------------------------------------------------------------------------

def random_ins(name: str, rng: np.random.Generator) -> I:
    while True:
        ops = isa.random_ops(name, rng)
        if not {"sp", "lc", "ls", "le", "CORE_ID"} & {str(v) for v in ops.values()}:
            return I(name, **ops)


def shape(name: str, s: np.ndarray, rng: np.random.Generator) -> None:
    """Enables mostly on; an index in r31 mostly inside the register."""
    n = len(s)
    for cr in ("crSCDEn", "crMCDEn"):
        put(s, cr, (rng.random(n) < 0.75).astype(np.uint32))
    if any(isa.CLASSES.get(o["class"]) == ["r31"] for o in isa.INS[name]["operands"]):
        v = get(s, "r31")
        pick = rng.random(n)
        v = np.where(pick < 0.6, rng.integers(0, 4, n), np.where(pick < 0.75, rng.integers(4, 9, n), np.where(pick < 0.85, 1 << rng.integers(2, 32, n), v)))
        put(s, "r31", v.astype(np.uint32))


def build(ins: I, s: np.ndarray, rng: np.random.Generator) -> list[list]:
    """The programs of one operand choice (the peer's enables are set in ``s``); for a cascade move half of the tests are the other end."""
    n = len(s)
    if ins.name in READS:
        return read_programs(ins, n, rng)
    if ins.name in WRITES:
        return write_programs(ins, n)
    subject = row(np.arange(n)) % 2 == (1 if ins.name in SENDS else 0)
    programs: list[list] = [[]] * n
    peer = np.flatnonzero(~subject)
    other = s[peer]
    put(other, "crSCDEn" if ins.name in SENDS else "crMCDEn", 1)
    s[peer] = other
    mine = np.flatnonzero(subject)
    for t, p in zip(mine.tolist(), (sender_programs if ins.name in SENDS else receiver_programs)(ins, s[mine]), strict=True):
        programs[t] = p
    for t in peer.tolist():
        programs[t] = TAKE_X11 if ins.name in SENDS else SEND_X0
    return programs


Case = tuple[np.ndarray, np.ndarray, np.ndarray]  # NPU states, simulated states, mask of the tests that differ


def run_cases(cases: list[tuple[I, np.ndarray]], rng: np.random.Generator, *, west: bool = False) -> list[Case]:
    """Each case: an instruction and its states; all of them on the stream, or all on the cascade. west: the cascade runs west to east."""
    programs = [p for i, s in cases for p in build(i, s, rng)]
    states = np.concatenate([s for _, s in cases])
    cascade = is_cascade(cases[0][0].name)
    hw = on_npu(programs, states, (WEST_EAST if west else CASCADE) if cascade else LOOPBACK)
    out, first = [], 0
    for _, s in cases:
        end = first + len(s)
        h = hw[first:end]
        sim = (sim_cascade if cascade else sim_loopback)(programs[first:end], states[first:end], first)
        out.append((h, sim, compare(h, sim) | ~done(h)))
        first = end
    return out


def judged(label: str, cases: list[tuple[I, np.ndarray]], out: list[Case], note: str = "") -> Result:
    """The entry of a worker's results for ``run_cases``."""
    tests, bad, differences = 0, 0, []
    for (ins, s), (h, sim, wrong) in zip(cases, out, strict=True):
        tests += len(s)
        bad += int(wrong.sum())
        for j in np.flatnonzero(wrong)[:1].tolist():
            if len(differences) < 2:
                differences.append(f"{ins}{note}, test {j}: {describe_state(ins, s[j], h[j], sim[j])}")
    return [(label, tests, bad, differences)]


def collect[T](r: Report, f: Callable[[T], Result], jobs: Sequence[T]) -> None:
    """Like ``checks.sweep.sweep`` for tests that need their own harness: f(job) runs in another process; the results are counted by label."""
    total: dict[str, list] = {}
    for results in spread(f, jobs):
        for label, n, bad, differences in results:
            t = total.setdefault(label, [0, 0, []])
            t[0] += n
            t[1] += bad
            t[2] += differences
    for label, (n, bad, differences) in total.items():
        r.count(label, n, bad, differences)


def _definition(job: tuple[str, int, int, int, bool]) -> Result:
    """(instruction, choices of operands, tests of each, seed, west)."""
    name, choices, tests, seed, west = job
    rng = np.random.default_rng([seed, int(west), *name.encode()])
    block = 64 if is_cascade(name) else PER_CORE
    size = -(-tests * (2 if is_cascade(name) else 1) // block) * block
    cases = []
    for s in np.split(fuzz(blank(choices * size), rng), choices):
        shape(name, s, rng)
        cases.append((random_ins(name, rng), s))
    return judged(name, cases, run_cases(cases, rng, west=west), ", west to east" if west else "")


@part
def states(r: Report) -> None:
    """The 32 stream and plain cascade moves change a core's state as documented, both ends of a cascade included."""
    collect(r, _definition, [(n, r.pick(64, 4), r.pick(256, 64), r.seed, False) for n in DEFS])


@part
def west_to_east(r: Report) -> None:
    """A vmov to or from the cascade does the same when the cascade runs west to east."""
    collect(r, _definition, [(n, r.pick(16, 4), r.pick(256, 64), r.seed, True) for n in DEFS if is_cascade(n)])


# --- every header field, address, TLAST, destination and index ---------------------------------------------------------

def _headers(job: tuple[str, list[dict], int]) -> Result:
    name, immediates, seed = job
    rng = np.random.default_rng([seed, *name.encode()])
    regs: dict[str, str | int] = {"id": "r3"} if name in sm.FORMS_PH else {"id": "r3", "addr": "m1"}
    if name.endswith("_reg"):
        regs["dst"] = "r28"
    n = 1024  # (two dispatches: 32 cores x 16 places each)
    cases = []
    for imm in immediates:
        s = fuzz(blank(n), rng)
        test = np.arange(n)
        ident = (test // 512 * 16 + test % 16) % 32  # (by dispatch and place: every id on every core)
        put(s, "r3", (rng.integers(0, 1 << 27, n) << 5 | ident).astype(np.uint32))
        cases.append((I(name, **regs, **imm), s))
    return judged(name, cases, run_cases(cases, rng))


@part
def headers(r: Report) -> None:
    """mov.ph and mov.cph build a packet and a control packet header with odd parity, from all 32 stream ids and every immediate, on every core."""
    types = [{"pcktType": t} for t in range(8)]
    operations = [{"nw": a, "op": b} for a in range(4) for b in range(4)]
    jobs = [(n, r.pick(types, types[1::5]), r.seed) for n in sm.FORMS_PH]
    collect(r, _headers, jobs + [(n, r.pick(operations, operations[1::7]), r.seed) for n in sm.FORMS_CPH])


@part
def addresses(r: Report) -> None:
    """A control packet header holds each of the 2^20 addresses in its bits 19:0."""
    per, n = 256, len(CORES)
    body = [movx("p0", DM), movx("p1", DM + 0x8000), movx("r4", 0), I("LDA_dms_lda_idx_imm", dst="r3", ptr="p1", imm=0), 8]
    for _ in range(per):
        body += [mv("m0", "r3"), 4, I("MOV_CPH_tlast", addr="m0", nw=1, op=2, id="r4"), read("r5"), 10, store("r5"), inc("r3")]
    programs = [program(body)] * n
    starts = np.arange(0, 1 << 20, per, dtype=np.uint32).reshape(-1, n)  # (a dispatch per row)
    starts = starts[r.pick(slice(None), slice(3, None, 16))]
    out = []
    for block in np.array_split(starts, -(-len(starts) // 16)):
        with Rig() as rig:
            out += [rig.run(programs, s[:, None].view(np.uint8).copy(), data_at=0x8000, out_len=4 * per, cycles=1 << 14,
                            setup=LOOPBACK).view(np.uint32) for s in block]
    address = (starts.reshape(-1, 1) + np.arange(per, dtype=np.uint32)).reshape(-1)
    got = np.concatenate(out).reshape(-1)
    r.arrays("headers of MOV_CPH_tlast (nw 1, op 2, id 0)", got, sm.control_header(address, 1, 2, np.zeros(len(address), np.uint32)),
             lambda k: f"address {address[k]:#07x}")


def _tlast_register(job: tuple[str, int]) -> Result:
    name, seed = job
    rng = np.random.default_rng([seed, *name.encode()])
    one = 1 << np.arange(32, dtype=np.uint64)
    values = np.concatenate([one, ~one & 0xFFFFFFFF, [0, 0xFFFFFFFF]]).astype(np.uint32)
    ops: dict[str, str | int] = {"dst": "r28"}
    ops |= {"src": "r3"} if name in sm.FORMS_MOV else {"id": "r3", "pcktType": 5} if name in sm.FORMS_PH else {"id": "r3", "addr": "m1", "nw": 2, "op": 1}
    s = fuzz(blank(16 * len(values)), rng)
    put(s, "r28", np.repeat(values, 16))
    cases = [(I(name, **ops), s)]
    return judged(name, cases, run_cases(cases, rng))


@part
def tlast_register(r: Report) -> None:
    """A stream write with r28 takes its TLAST from bit 0 of r28 alone: each single bit set and each single bit clear, 0 and ~0."""
    collect(r, _tlast_register, [(n, r.seed) for n in WRITES if n.endswith("_reg")])


def _write_form(name: str, src: str) -> I:
    ops: dict[str, str | int] = {"src": src} if name in sm.FORMS_MOV else {"id": src, "pcktType": 3} if name in sm.FORMS_PH else {"id": src, "addr": "m1",
                                                                                                                                  "nw": 1, "op": 1}
    if name.endswith("_reg"):
        ops["dst"] = "r28"
    return I(name, **ops)


@part
def full_port(r: Report) -> None:
    """On a stream port without room a .nb write sets srMS0 to 0 and drops its word, and a blocking write holds the core."""
    fill = [x for _ in range(39) for x in (write_last_nb("r1"), inc("r1"), 6)]  # (what a loopback holds of TLAST words)
    drain = [x for _ in range(45) for x in (read_nb("r4"), 10, mv("r5", "srSS0"), 1, store("r4"), store("r5"), 2)]
    programs = []
    for name in WRITES:
        body = [movx("p0", DM), movx("r1", 0x100), movx("r2", 0x999), movx("r28", 1), movx("m1", 5), movx("r6", 0x600D), 8, *fill, 40,
                store("r6"), 8, _write_form(name, "r2"), 6, mv("r7", "srMS0"), 1, store("r7"), store("r6"), 8, *drain]
        programs.append(program(body))
    out = cores(programs, LOOPBACK, np.zeros((len(programs), 1024), np.uint8), out_len=1024)
    for name, v in zip(WRITES, out, strict=True):
        got = v[3:93].reshape(45, 2)
        words = got[got[:, 1] >> 1 == 1, 0]
        if "_nb" in name:
            r.equal(f"{name}: (before it, srMS0, behind it)", (int(v[0]), int(v[1]), int(v[2])), (0x600D, 0, 0x600D))
            r.equal(f"{name}: the words in the loopback afterwards", words, np.arange(0x100, 0x100 + 39, dtype=np.uint32))
        else:
            r.equal(f"{name}: (before it, srMS0, behind it), never stored", (int(v[0]), int(v[1]), int(v[2])), (0x600D, 0, 0))


def _destinations(job: tuple[str, int, int]) -> Result:
    name, tests, seed = job
    rng = np.random.default_rng([seed, *name.encode()])
    cases = [(I(name, dst=f"r{k}"), fuzz(blank(tests), rng)) for k in range(32)]
    return judged(name, cases, run_cases(cases, rng))


@part
def destinations(r: Report) -> None:
    """A stream read writes any of r0..r31, with a plain word, a TLAST word, nothing visible behind either or a word without its pair at the port."""
    collect(r, _destinations, [(n, r.pick(128, 32), r.seed) for n in READS])


INDICES = [*range(9), *(1 << k for k in range(3, 32)), *((1 << k) | 2 for k in range(2, 32)), 0xFFFFFFFF, 0x7FFFFFFF]  # of r31


def _cascade_registers(job: tuple[str, int, int]) -> Result:
    name, step, seed = job
    rng = np.random.default_rng([seed, *name.encode()])
    operand = isa.INS[name]["operands"][0]
    indexed = name in ("VMOV_lda_mv_scd_dm_reg", "VMOV_lda_mv_scd_dm_dyn")
    cases = []
    for reg in isa.CLASSES[operand["class"]][::step]:
        ops = {operand["name"]: reg}
        if indexed:
            ops |= {"c": "r31"} if name.endswith("reg") else {"r_out": "r31", "r": "r31"}
        count = len(INDICES) if indexed else 1
        n = -(-4 * count // 32) * 64  # (32 tests of the subject in each block of 64)
        s = fuzz(blank(n), rng, ("bits",))
        subject = np.flatnonzero(row(np.arange(n)) % 2 == (1 if name in SENDS else 0))
        t = s[subject]
        k = np.arange(len(t))
        put(t, "crMCDEn" if name in SENDS else "crSCDEn", ((k // count) % 4 != 3).astype(np.uint32))
        if indexed:
            put(t, "r31", np.array(INDICES, np.uint32)[k % count])
        s[subject] = t
        cases.append((I(name, **ops), s))
    return judged(name, cases, run_cases(cases, rng))


@part
def cascade_registers(r: Report) -> None:
    """A vmov to or from the cascade takes every register of its class, obeys its enable, and with r31 takes a word for the quarters 0..3 only."""
    collect(r, _cascade_registers, [(n, r.pick(1, 4), r.seed) for n in SENDS + RECEIVES])


# --- random programs of many moves -------------------------------------------------------------------------------------

def stream_sequence(rng: np.random.Generator, r28: int, length: int = 15) -> list:
    """A random program of stream moves over a loopback: reads only where the port has a word (or .nb, far enough behind the last write), at most 8 words
    under way. It starts with a word sent and taken (a failed .nb read returns the last one) and ends with an empty link."""
    out: list = [write_last("r1"), read("r8")]
    held, visible = False, 0
    sources = [*(f"r{k}" for k in range(8)), *(f"{c}{k}" for c in ("p", "m", "dn", "dj", "dc") for k in range(8))]

    def send_one(name: str, tlast: int) -> None:
        nonlocal held, visible
        ops: dict[str, str | int] = {}
        for o in isa.INS[name]["operands"]:
            n = o["name"]
            ops[n] = "r28" if o["class"] == "mR28_tlast" else {"src": sources[rng.integers(len(sources))], "id": f"r{rng.integers(8)}",
                                                               "addr": f"m{rng.integers(8)}",
                                                               "pcktType": int(rng.integers(8)), "nw": int(rng.integers(4)), "op": int(rng.integers(4))}[n]
        out.append(I(name, **ops))
        visible += 2 if held else tlast
        held = not held and not tlast

    for _ in range(length):
        what = rng.random()
        dst = f"r{rng.integers(8, 20)}"
        if what < 0.5 and visible < 8:
            name = WRITES[rng.integers(len(WRITES))]
            send_one(name, r28 if name.endswith("_reg") else 0 if name.endswith("_imm") else 1)
            if rng.random() < 0.3:
                out += [4, mv(f"r{rng.integers(20, 28)}", "srMS0")]
        elif what < 0.75 and visible:
            out.append(read(dst))
            visible -= 1
        else:
            out += [12, read_nb(dst)]
            visible -= visible > 0
        if rng.random() < 0.4:
            out.append(int(rng.integers(1, 6)))
        if rng.random() < 0.3:
            out += [10, mv(f"r{rng.integers(20, 28)}", "srSS0")]
    if held:
        send_one("MOV_tlast", 1)
    return [*out, *[read(f"r{8 + k}") for k in range(visible)], 12]


def cascade_sequence(rng: np.random.Generator, length: int = 14) -> tuple[list, list]:
    """A random program of a receiver and one of its sender: every form, enables and r31 changing in between; as many words are taken as sent.
    r5 is 1 and r6 0."""
    enable = {name: [movx("r5", 1), movx("r6", 0), 4, mv(name, "r5"), 4] for name in ("crSCDEn", "crMCDEn")}
    recv, sender = [*enable["crSCDEn"]], [*enable["crMCDEn"]]
    on, index, words = True, None, 0
    for _ in range(length):
        what = rng.random()
        if what < 0.2:
            on = bool(rng.random() < 0.6)
            recv += [int(rng.integers(4, 7)), mv("crSCDEn", "r5" if on else "r6")]
        elif what < 0.45 or index is None:
            index = int(rng.choice([0, 1, 2, 3, 0, 1, 2, 3, 4, 7, 256, -1]))
            recv += [int(rng.integers(4, 7)), movx("r31", index)]
        else:
            name = RECEIVES[rng.integers(len(RECEIVES))]
            recv.append(random_ins(name, rng))
            if "_dm_reg" in name or "_dm_dyn" in name:
                words += on and 0 <= index < 4
                index = index + 1 if "_dyn" in name else index
            else:
                words += on
        if rng.random() < 0.3:
            recv.append(int(rng.integers(1, 8)))
    on, sent = True, 0
    while sent < words or rng.random() < 0.3:
        if sent == words:
            on = False
            sender.append(mv("crMCDEn", "r6"))
        elif rng.random() < 0.25 or not on:
            on = bool(rng.random() < 0.6)
            sender.append(mv("crMCDEn", "r5" if on else "r6"))
        sender.append(random_ins(SENDS[rng.integers(2)], rng))
        sent += on
        if rng.random() < 0.3:
            sender.append(int(rng.integers(1, 8)))
    return [*recv, 12], [*sender, 12]


@part
def sequences(r: Report) -> None:
    """Random programs of many moves over one link, the forms mixed and the enables, r28 and r31 changing in between, do what their moves do one by one."""
    rng = r.rng("sequences")
    n = r.pick(2048, 512)
    s = fuzz(blank(n), rng)
    programs = [stream_sequence(rng, int(v) & 1) for v in get(s, "r28").tolist()]
    c = fuzz(blank(n), rng, ("bits",))
    both: list[list] = [[]] * n
    for t in np.flatnonzero(row(np.arange(n)) % 2 == 0).tolist():
        both[t], both[t + 16] = cascade_sequence(rng)
    for what, p, before, setup, sim in (("stream", programs, s, LOOPBACK, sim_loopback), ("cascade", both, c, CASCADE, sim_cascade)):
        hw = on_npu(p, before, setup)
        want = sim(p, before)
        wrong = np.flatnonzero(compare(hw, want) | ~done(hw)).tolist()
        r.count(f"{what}: random programs", n, len(wrong),
                [f"{' ; '.join(str(x) for x in p[t] if isinstance(x, I))}: {describe_state(what, before[t], hw[t], want[t])}"
                                                            for t in wrong[:2]])


# --- what the links hold -----------------------------------------------------------------------------------------------

GAP = 24  # bundles in which every word of a loopback comes to rest
PLAIN, LAST, NB_READ = 0, 1, 2  # a move of a filling: a .nb write without TLAST, one with, a .nb read


def moves(seq: list[int]) -> bytes:
    """A program that does the moves of ``seq``; each stores its word and its status."""
    body = [*HEAD]
    for k in seq:
        body += [read_nb("r4"), 10, mv("r5", "srSS0"), 1, store("r4"), store("r5"), GAP - 12] if k == NB_READ else [
            (write_last_nb if k == LAST else write_nb)("r1"), 6, mv("r5", "srMS0"), 1, store("r1"), store("r5"), inc("r1"), GAP - 12]
    return program(body)


def _modelled(seq: list[int], got: np.ndarray, loop: sm.Loopback) -> np.ndarray:
    """What ``moves(seq)`` stores, [len(seq), 2], by the model of the loopback; a word that the model does not know is taken from ``got``."""
    out = got.copy()
    value = 0x100
    for j, k in enumerate(seq):
        if k == NB_READ:
            w, ok = loop.read()
            out[j] = (got[j, 0] if w is None else w[0], ok << 1 | (int(got[j, 1]) & 1 if w is None else w[1]))
        else:
            out[j] = value, loop.write(value, k)
            value += 1
    return out


def fillings(rng: np.random.Generator) -> list[list[int]]:
    """96 sequences of .nb writes and reads: plain words only, TLAST words only, writes in mixed shares, writes and reads."""
    seqs = [[PLAIN] * 90, [LAST] * 90]
    seqs += [(rng.random(90) < p).astype(int).tolist() for p in np.linspace(0.02, 0.98, 30)]
    for p in np.linspace(0.02, 0.98, 64):
        q = (rng.random(120) < p).astype(int)
        q[rng.random(120) < rng.uniform(0, 0.3)] = NB_READ
        seqs.append(q.tolist())
    return seqs


def _taken(got: np.ndarray) -> int:
    """How many of the writes of a filling without reads the port took."""
    return int(got[:, 1].sum())


@part
def loopback_capacity(r: Report) -> None:
    """A loopback holds 3 words in its output port, a pairing register, 31 double words in the switch, 4 in its input port; a TLAST word fills a double."""
    seqs = fillings(r.rng("capacity"))[::r.pick(1, 3)]
    seqs[:2] = [[PLAIN] * 90, [LAST] * 90]
    got = []
    for i in range(0, len(seqs), 32):
        part_ = seqs[i:i + 32]
        with Rig() as rig:
            rig.run([DRAIN] * 32, None, out_len=64, cycles=1 << 14, setup=LOOPBACK)
            out = rig.run([moves(q) for q in part_], None, out_len=1024, cycles=1 << 14, setup=LOOPBACK).view(np.uint32)
            got += [out[k, :2 * len(q)].reshape(-1, 2).copy() for k, q in enumerate(part_)]
    want = [_modelled(q, g, sm.Loopback()) for q, g in zip(seqs, got, strict=True)]
    wrong = [k for k, (g, w) in enumerate(zip(got, want, strict=True)) if (g != w).any()]
    texts = []
    for k in wrong[:2]:
        j = int(np.flatnonzero((got[k] != want[k]).any(1))[0])
        texts.append(f"sequence {k}, move {j}: (word, status) {got[k][j].tolist()}, the model {want[k][j].tolist()}")
    r.count("sequences of .nb writes and reads", len(seqs), len(wrong), texts)
    r.equal("plain words that .nb writes get in without a read", _taken(got[0]), 71)
    r.equal("TLAST words that .nb writes get in without a read", _taken(got[1]), 39)
    fill = [x for _ in range(90) for x in (write_nb("r1"), 8)]
    look = [x for _ in range(90) for x in (read_nb("r4"), 10, mv("r5", "srSS0"), 1, store("r5"), 2)]
    with Rig() as rig:
        rig.run([DRAIN], None, out_len=64, cycles=1 << 14, setup=LOOPBACK)
        found = rig.run([program([*HEAD, *fill, 200, *look])], None, out_len=360, cycles=1 << 14, setup=LOOPBACK).view(np.uint32)
    r.equal("plain words that reads of the same program find (the 71st waits for its pair)", int((found >> 1 & 1).sum()), 70)


@part
def loopback_reset(r: Report) -> None:
    """A core reset empties both stream ports and the 2 double words of the switch next to each; the 27 double words in the middle of a loopback stay."""
    rng = r.rng("reset")
    fills = [[PLAIN] * n for n in (1, 2, 5, 8, 9, 10, 40, 62, 66, 71)] + [[LAST] * n for n in (1, 4, 6, 7, 20, 39)]
    while len(fills) < 32:
        q = (rng.random(int(rng.integers(5, 80))) < rng.random()).astype(int)
        q[rng.random(len(q)) < 0.1] = NB_READ
        fills.append(q.tolist())
    look = program([*HEAD, *[x for _ in range(80) for x in (read_nb("r4"), 10, mv("r5", "srSS0"), 1, store("r4"), store("r5"), 2)]])
    one = program([*HEAD, write("r1"), 30])
    with Rig() as rig:
        rig.run([DRAIN] * 32, None, out_len=64, cycles=1 << 14, setup=LOOPBACK)
        rig.run([moves(q) for q in fills], None, out_len=64, cycles=1 << 14, setup=LOOPBACK)
        got = rig.run([look] * 32, None, out_len=640, cycles=1 << 14, setup=LOOPBACK).view(np.uint32).reshape(32, 80, 2).copy()
        rig.run([DRAIN] * 32, None, out_len=64, cycles=1 << 14, setup=LOOPBACK)
        rig.run([one] * 32, None, out_len=64, cycles=1 << 14, setup=LOOPBACK)
        rig.run([one] * 32, None, out_len=64, cycles=1 << 14, setup=LOOPBACK)
        single = rig.run([look] * 32, None, out_len=640, cycles=1 << 14, setup=LOOPBACK).view(np.uint32).reshape(32, 80, 2)
    want = got.copy()
    for k, q in enumerate(fills):
        loop = sm.Loopback()
        _modelled(q, np.zeros((len(q), 2), np.uint32), loop)
        loop.reset()
        for j in range(80):
            w, ok = loop.read()
            want[k, j] = (got[k, j, 0] if w is None else w[0], ok << 1 | (int(got[k, j, 1]) & 1 if w is None else w[1]))
    r.arrays("what the next program reads, by filling", got, want, lambda k: f"filling {k}: {len(fills[k])} moves, {fills[k][:12]}...")
    found = [int((got[k, :, 1] >> 1).sum()) for k in range(32)]
    r.equal("words found after 9 and 10 plain words", (found[4], found[5]), (0, 2))
    r.equal("words found after 6 and 7 TLAST words", (found[12], found[13]), (0, 1))
    r.equal("of 40 plain words the next program reads", got[6, :found[6], 0], np.arange(0x108, 0x128, dtype=np.uint32))
    r.equal("words read when two programs each leave a plain word", int((single[:, :, 1] >> 1 & 1).sum()), 0)


@part
def new_context(r: Report) -> None:
    """In a new hardware context the stream links are empty, and the word that a failed .nb read returns is random, another on each core."""
    look = program([*HEAD, *[x for _ in range(80) for x in (read_nb("r4"), 10, mv("r5", "srSS0"), 1, store("r4"), store("r5"), 2)]])
    cores([moves([PLAIN] * 40)] * 32, LOOPBACK, out_len=64)
    fresh = cores([look] * 32, LOOPBACK, out_len=640).reshape(32, 80, 2)
    r.equal("words found by 80 reads on each of 32 cores", int((fresh[:, :, 1] >> 1 & 1).sum()), 0)
    r.equal("different values that the failed reads of 32 cores return", len({(int(v[0, 0]), int(v[0, 1])) for v in fresh}), 32)


@part
def latch_after_reset(r: Report) -> None:
    """A failed .nb read returns the word that was last at the head of the port, with its TLAST in srSS0, and a core reset keeps it."""
    mine = np.arange(32, dtype=np.uint32) + 0xABC00
    take = [program([movx("p0", DM), movx("r1", int(v)), 8, write_last("r1"), read("r3"), 12]) for v in mine]
    fail = program([*HEAD, read_nb("r4"), 10, mv("r5", "srSS0"), 1, store("r4"), store("r5")])
    with Rig() as rig:
        rig.run([DRAIN] * 32, None, out_len=64, cycles=1 << 14, setup=LOOPBACK)
        rig.run(take, None, out_len=64, cycles=1 << 14, setup=LOOPBACK)
        got = rig.run([fail] * 32, None, out_len=64, cycles=1 << 14, setup=LOOPBACK).view(np.uint32)[:, :2]
    r.arrays("(word, srSS0) of a failed read in the next program", got, np.stack([mine, np.ones_like(mine)], 1), lambda k: f"core {k}")


@part
def cascade_capacity(r: Report) -> None:
    """A cascade link holds two words between two cores, in both directions."""
    for west, way in ((False, "north to south"), (True, "west to east")):
        body = [*HEAD, movx("r3", 0), *[store("r3")] * 8, *HEAD, *ENABLE]
        for i in range(8):
            body += [send(), 10, movx("r2", i + 1), 1, store("r2"), 10]
        other = {"none": [], "one": [receive()], "three": [receive()] * 3, "one with crSCDEn 0": [movx("r14", 0), 4, mv("crSCDEn", "r14"), 8, receive()]}
        _, s = pairs([program([*ENABLE, *v, 20]) for v in other.values()], [program(body)] * len(other), west=west, out_len=64)
        got = {k: int((v[:8] != 0).sum()) for k, v in zip(other, s, strict=True)}
        r.equal(f"{way}: sends that complete, by the receives of the other core", got, {"none": 2, "one": 3, "three": 5, "one with crSCDEn 0": 2})


@part
def cascade_edge(r: Report) -> None:
    """At the edge of the array a cascade has no room for a word: the first send of a core of the lowest row to the south, or of the last column to the east, waits for
    ever."""
    start = [*HEAD, *ENABLE, movx("r6", 0), 2, store("r6"), movx("p0", DM), 8]
    counted = lambda move: program([*start, *[x for _ in range(4) for x in (move, 20, inc("r6"), 2, I("ST_dms_sts_idx_imm", src="r6", ptr="p0", imm=0))]])
    for way, setup, last in (("south", CASCADE, lambda k: k % 4 == 0), ("east", WEST_EAST, lambda k: k // 4 == 7)):
        for what, move, room in (("sends", send(), 2), ("receives", receive(), 0)):
            out = cores([counted(move)] * 32, setup, out_len=64, cycles=1 << 12)
            r.arrays(f"to the {way}, all cores only do {what}: {what} that complete", out[:, 0], np.array([0 if last(k) else room for k in range(32)], np.uint32),
                     lambda k: f"core {k}")


@part
def cascade_reset(r: Report) -> None:
    """A reset of both cores empties the cascade link between them, and a new hardware context finds it empty."""
    def word(v: int) -> list:
        return [movx("r1", v), 2, I("VBCST_32", dst="x0", src="r1"), 6, send(), 8]

    extract = I("VEXTRACT_32_vec_extract_imm_vaddSign0", dst="r2", s1="x1", idx=0)
    look = program([*HEAD, *ENABLE, movx("r6", 0), 2, *[store("r6")] * 6, 6, movx("p0", DM), 2,
                    *[x for _ in range(5) for x in (receive(), 8, extract, 6, store("r2"), 2)]])

    def sends(*values: int) -> bytes:
        return program([*HEAD, *ENABLE, *[x for v in values for x in word(v)]])

    def found(out: np.ndarray) -> list[tuple[int, ...]]:
        return sorted({tuple(int(x) for x in v[:6] if x) for v in out})

    for west, setup, way in ((False, CASCADE, "north to south"), (True, WEST_EAST, "west to east")):
        def place(receiver: bytes, sender: bytes, west: bool = west) -> list[bytes]:
            if west:
                return ([sender] * 4 + [receiver] * 4) * 4
            return [receiver, sender] * 16

        at_receiver = [k for k in range(32) if (k // 4 % 2 if west else k % 2 == 0)]

        def step(rig: Rig, receiver: bytes, sender: bytes, *, place: Callable = place, setup: list = setup, at_receiver: list = at_receiver) -> np.ndarray:
            return rig.run(place(receiver, sender), None, out_len=64, cycles=1 << 14, setup=setup).view(np.uint32)[at_receiver].copy()

        with Rig() as rig:
            for n in (1, 2, 3):
                step(rig, IDLE, sends(*[0x10 * n + v for v in range(n)]))
                r.equal(f"{way}: words that the next program finds after {n} sent", found(step(rig, look, IDLE)), [()])
            r.equal(f"{way}: words found when 3 are sent in the same run", found(step(rig, look, sends(0x30, 0x31, 0x32))), [(0x30, 0x31, 0x32)])
            step(rig, IDLE, sends(0x40, 0x41))
        with Rig() as rig:
            r.equal(f"{way}: words found in a new context after 2 sent", found(step(rig, look, IDLE)), [()])


# --- quarters ----------------------------------------------------------------------------------------------------------

def _vectors(n: int) -> list:
    """Loads x0.. with the first n vectors of the data memory."""
    return [movx("p1", DM), 8, *[I("VLDA_dmx_lda_x_idx_imm", dst=f"x{j}", ptr="p1", imm=64 * j) for j in range(n)], 10]


def _dm(d: int, at_: int) -> list:
    """Stores dm<d> at DM + at_."""
    return [movx("p2", DM + at_), 2, *[I("VST_dmx_sts_bm_idx_imm", src=f"{b[:-1]}{d}", ptr="p2", imm=64 * j) for j, b in enumerate(LANES)]]


def _numbered(n: int, words: int) -> np.ndarray:
    """Data for ``pairs``: word j of each sender is 64 bytes of j + 1."""
    data = np.zeros((2 * n, 512), np.uint8)
    for j in range(words):
        data[1::2, 64 * j:64 * j + 64] = j + 1
    return data


@part
def indexed_receives(r: Report) -> None:
    """Receives with r31++ fill the quarters 0..3 in turn, also in consecutive bundles; with r31 above 3 one takes no word, and r31 counts on."""
    four = [receive_incr(f"dm{d}") for d in range(4)]
    save = [20, *[x for d in range(4) for x in _dm(d, 0x800 + 256 * d)], store("r31")]
    receivers = [program([*ENABLE, movx("p0", DM), movx("r31", 0), 8, wait, *four, *save]) for wait in (1, 600)]
    out, _ = pairs(receivers, [program([*ENABLE, *_vectors(4), *[send(f"x{j}") for j in range(4)], 20])] * 2, _numbered(2, 4))
    want = np.zeros((4, 4, 16), np.uint32)
    for j in range(4):
        want[j, j] = 0x01010101 * (j + 1)
    for v, when in zip(out, ("waiting for the words", "with the words there"), strict=True):
        r.equal(f"four r31++ receives in four bundles, {when}: dm0..dm3", v[0x200:0x300].reshape(4, 4, 16), want)
        r.equal(f"four r31++ receives in four bundles, {when}: r31", int(v[0]), 4)
    five = [receive_incr(f"dm{d}") for d in range(5)]
    body = [*ENABLE, movx("p0", DM), movx("r31", 0), 600, *five, 10, receive("x9"), 20, movx("p2", DM + 0x800), 2,
            I("VST_dmx_sts_x_idx_imm", src="x9", ptr="p2", imm=0), *_dm(4, 0x900), store("r31")]
    out, _ = pairs([program(body)], [program([*ENABLE, *_vectors(6), *[send(f"x{j}") for j in range(6)], 20])], _numbered(1, 6))
    r.equal("five r31++ receives: what the fifth puts into dm4", out[0, 0x240:0x280], np.zeros(64, np.uint32))
    r.equal("five r31++ receives: the word that the next receive gets (the fifth)", out[0, 0x200:0x210], np.full(16, 0x05050505, np.uint32))
    r.equal("five r31++ receives: r31", int(out[0, 0]), 5)


@part
def compiler_enable(r: Report) -> None:
    """vmov.k dm, scd with ``mov crSCDEn, #k`` 3 bundles behind it gets the word for k = 1 and 3; for 0 and 2 it gets zeros and the word stays in the link."""
    names = ["VMOV_0_mv_scd_dm_imm", "VMOV_1_mv_scd_dm_imm", "VMOV_2", "VMOV_3"]
    receivers = [program([*ENABLE, movx("p1", DM), 600, I(n, dst="dm0"), *at(3, I("MOV_alu_mv_mv_mv_cg", dst="crSCDEn", i=k)), *at(3, mv("crSCDEn", "r15")), 20,
                          I("VST_dmx_sts_bm_idx_imm", src=LANES[k], ptr="p1", imm=0), receive("x1"), 12,
                          I("VST_dmx_sts_x_idx_imm", src="x1", ptr="p1", imm=64), 8])
                 for k, n in enumerate(names)]
    out, _ = pairs(receivers, [program([*ENABLE, *_vectors(1), send(), 20])] * 4, np.full((8, 64), 7, np.uint8), out_len=128)
    for k, v in enumerate(out):
        arrived = k % 2
        r.equal(f"vmov.{k} dm with mov crSCDEn, #{k}: its quarter, then a vmov x behind it (it waits if the word is gone)",
                (hex(int(v[0])), hex(int(v[16]))), ("0x7070707", "0x0") if arrived else ("0x0", "0x7070707"))


@part
def position(r: Report) -> None:
    """mov.ph puts the core's column and row, as CORE_ID reads them, into its header; mov.cph puts nothing of the tile into its own."""
    packet = program([movx("p0", DM), movx("r1", 0), 8, I("MOV_PH_tlast", id="r1", pcktType=0), mv("r5", "CORE_ID"), 30, read("r3"), 12, store("r3"),
                      store("r5"), 8])
    control = program([movx("p0", DM), movx("r1", 5), movx("m1", 0x12345), 8, I("MOV_CPH_tlast", addr="m1", nw=2, op=1, id="r1"), 30, read("r3"), 12,
                       store("r3"), 8])
    got = cores([packet] * 32, LOOPBACK, out_len=64)
    header, core = got[:, 0], got[:, 1]
    r.arrays("mov.ph: the header without its parity bit, on 32 cores", header & 0x7FFFFFFF, (core & 31) << 16 | (core >> 16) << 21,
             lambda k: f"core {k}, CORE_ID {int(core[k]):#x}")
    r.equal("CORE_ID: 32 different cores", len(set(core.tolist())), 32)
    got = cores([control] * 32, LOOPBACK, out_len=64)[:, 0]
    want = sm.control_header(np.full(32, 0x12345, np.uint32), 2, 1, np.full(32, 5, np.uint32))
    r.arrays("mov.cph: the same operands on 32 cores", got, want, lambda k: f"core {k}")
