"""When the stream and cascade moves read and write, where a core waits for its links, and what crosses a cascade in which cycle. What the moves do and
what the links hold is in ``streams``.

A distance d means: the second thing is d bundles behind the first (1: the next one, 0: in its bundle, negative: in front). Expected times come from the
operand cycles of the documentation (``isa.cycles``) and from the pipeline simulator with links (``sim.linked``)."""

from __future__ import annotations

import copy
import dataclasses
import functools
import itertools
from collections import Counter, deque

import numpy as np

from ... import isa
from ...isa import I
from ...isa.state import DM, PER_CORE
from ...npu.links import CASCADE, LOOPBACK
from ...npu.rig import CORE_LOCK, TIMER_LOW, Rig
from ...sim import linked
from ...sim.locks import Locks, LockUnit
from ...sim.pipeline import STORE_AT, Core, store_time
from ..accesses import BUS, TM
from ..code import COUNTER, END, STORE, movx
from ..report import Report, part
from ..work import spread
from .locks import lock_at, lock_values
from .streams import (
    DRAIN,
    ENABLE,
    HEAD,
    IDLE,
    LANES,
    WRITES,
    at,
    cores,
    inc,
    mv,
    pairs,
    program,
    read,
    read_nb,
    receive,
    receive_at,
    receive_incr,
    send,
    store,
    write,
    write_last,
    write_last_nb,
    write_nb,
)

NORTH, WEST = 0x60000, 0x50000  # the neighbours' data memories in a core's address space


def count(dst: str) -> I:
    """A read of the cycle counter; l5 is r11:r10, l6 is r13:r12, l7 is r15:r14."""
    return I(COUNTER, dst=dst)


def nops(k: int) -> list:
    return [k] if k > 0 else []


def placed(a: I, b: I, d: int) -> list:
    """``a`` and ``b``, b at distance d behind a."""
    return [[a, b]] if d == 0 else [a, *at(d, b)] if d > 0 else [b, *at(-d, a)]


def cycle(name: str, role: str, **ops: str | int) -> int:
    """The documentation's cycle of an operand: of an instruction with these operands."""
    c = isa.cycles(name, ops)[role][0]
    assert c is not None, (name, role)
    return c


def first(ks: range, holds: list) -> int | None:
    return next((k for k, v in zip(ks, holds, strict=True) if v), None)


# --- operand cycles ----------------------------------------------------------------------------------------------------

@part
def stream_results(r: Report) -> None:
    """A stream read's register and srSS0, and a stream write's srMS0, are there as many bundles later as their documented cycles say."""
    ks = range(1, 17)
    both = [*HEAD, movx("r5", 0xAAAA), movx("r7", 0), mv("srSS0", "r7"), 8, write("r1"), write_last("r2"), 100]
    out = cores([program([*both, read_nb("r5"), *at(k, mv("r6", "r5")), 10, store("r6"), read_nb("r5"), 8]) for k in ks], LOOPBACK)
    r.equal("mov r, ss: the word is in r from distance", first(ks, [v != 0xAAAA for v in out[:, 0]]), cycle("MOV_nb_lda", "dst", dst="r5"))
    out = cores([program([*both, read_nb("r5"), *at(k, mv("r6", "srSS0")), 10, store("r6"), read_nb("r5"), 8]) for k in ks], LOOPBACK)
    r.equal("mov r, ss: srSS0 from distance", first(ks, [v != 0 for v in out[:, 0]]), cycle("MOV_nb_lda", "def srSS0", dst="r5"))
    out = cores([program([*HEAD, movx("r7", 0), mv("srMS0", "r7"), 8, write_nb("r1"), *at(k, mv("r6", "srMS0")), 10, store("r6"), write_last("r2"), 100,
                          read_nb("r5"), read_nb("r5"), 8]) for k in ks], LOOPBACK)
    r.equal("mov.nb ms: srMS0 from distance", first(ks, [v == 1 for v in out[:, 0]]), cycle("MOV_nb_st_mMStream_tlast_imm", "def srMS0", src="r1"))


@part
def moves_into_the_status(r: Report) -> None:
    """A mov into srMS0 or srSS0 that lands in the cycle of the stream instruction's own status stays, as it does in the registers of the sticky flags: from one
    bundle before the distance at which the status can be read."""
    ds, values = range(10), range(4)
    for reg, ins, before in (("srMS0", write_nb("r1"), []), ("srSS0", read_nb("r4"), [write_last("r1"), 20])):
        name, bits, own = ins.name, 1 if reg == "srMS0" else 3, 1 if reg == "srMS0" else 3
        from_ = cycle(name, f"def {reg}", **{k: str(v) for k, v in ins.ops.items()}) - 1
        programs = [program([*HEAD, movx("r7", v), 8, *before, *([ins, *at(d, mv(reg, "r7"))] if d else [[ins, mv(reg, "r7")]]), 14, mv("r5", reg), 2, store("r5"), 8])
                    for d in ds for v in values]
        out = np.concatenate([cores(programs[a:a + 32], LOOPBACK, out_len=64) for a in range(0, len(programs), 32)])
        r.arrays(f"{reg} after a mov at distance 0..9", out[:, 0], np.array([v & bits if d >= from_ else own for d in ds for v in values], np.uint32),
                 lambda k: f"distance {k // 4}, the value {k % 4}")


@part
def write_operands(r: Report) -> None:
    """A stream write reads its word, id, address and r28 in the cycle of its issue: a write of one of them counts from 1 bundle in front."""
    forms: dict[str, tuple[I, str, str]] = {f"mov ms, {c}": (write_last(f"{c}5"), "src", f"{c}5") for c in ("r", "p", "m", "dn", "dj", "dc")}
    forms["mov.ph id"] = (I("MOV_PH_tlast", id="r5", pcktType=0), "id", "r5")
    forms["mov.cph addr"] = (I("MOV_CPH_tlast", addr="m5", nw=0, op=0, id="r0"), "addr", "m5")
    forms["mov.cph id"] = (I("MOV_CPH_tlast", addr="m0", nw=0, op=0, id="r5"), "id", "r5")
    for name, ins in (("mov", I("MOV_st_mMStream_tlast_reg", src="r5", dst="r28")), ("mov.ph", I("MOV_PH_mMStream_tlast_reg", id="r5", pcktType=0, dst="r28")),
                      ("mov.cph", I("MOV_CPH_mMStream_tlast_reg", addr="m5", nw=0, op=0, id="r5", dst="r28"))):
        forms[f"{name} r28"] = (ins, "dst", "r28")
    ks = range(-2, 4)
    zero = [movx(x, 0) for x in ("r0", "m0", "r5", "p5", "m5", "dn5", "dj5", "dc5", "r28")]
    programs = []
    for ins, _, reg in forms.values():
        writer = movx(reg, 1 if reg == "r28" else 0x15)
        for k in ks:
            body = [[writer, ins]] if k == 0 else [writer, *at(k, ins)] if k > 0 else [ins, *at(-k, writer)]
            programs.append(program([*HEAD, *zero, 8, *body, 8, write_last("r0"), 30, read_nb("r3"), 10, mv("r4", "srSS0"), 1, store("r3"), store("r4"),
                                     read_nb("r3"), read_nb("r3"), 8]))
    out = cores(programs, LOOPBACK, out_len=64).reshape(len(forms), len(ks), -1)
    for (name, (ins, role, reg)), v in zip(forms.items(), out, strict=True):
        new = [bool(x[1] & 1) if reg == "r28" else 0x15 in (int(x[0]) & 31, int(x[0]) >> 24 & 31) for x in v]
        nearest = cycle("MOVXM", "dst", dst=reg, i=1) - cycle(ins.name, role, **ins.ops) + 1
        r.equal(f"{name}: the distances of a write in front that count", [-k for k, n in zip(ks, new, strict=True) if n],
                [-k for k in ks if k >= nearest])


@part
def send_operand(r: Report) -> None:
    """A cascade send reads its vector in the cycle of its issue: a vmov into it counts from 2 bundles in front."""
    data = np.zeros((32, 1024), np.uint8)
    data[:, :64], data[:, 64:128] = 1, 2
    load = [movx("p1", DM), 8, *[I("VLDA_dmx_lda_x_idx_imm", dst=f"x{4 + j}", ptr="p1", imm=64 * j) for j in range(2)],
            *[I("VLDA_dmx_lda_bm_idx_imm", dst=f"bmll{2 + j}", ptr="p1", imm=64 * j) for j in range(2)], 10]
    receiver = program([*ENABLE, *load, receive("x1"), 12, movx("p1", DM + 0x100), 2, I("VST_dmx_sts_x_idx_imm", src="x1", ptr="p1", imm=0), 8])
    ks = range(1, 6)
    for copy_, ins in ((I("VMOV_alu_mv_mv_x", dst="x4", src="x5"), send("x4")),
                       (I("VMOV_alu_mv_mv_cm", dst="cml2", src="cml3"), I("VMOV_st_mv_mcd_bm", src="bmll2"))):
        out, _ = pairs([receiver] * len(ks), [program([*ENABLE, *load, copy_, *at(k, ins), 20]) for k in ks], data[:2 * len(ks)], out_len=1024)
        r.equal(f"{isa.text(ins)}: a vmov into its source counts from distance", first(ks, [v[64] == 0x02020202 for v in out]),
                cycle(copy_.name, "dst", **copy_.ops) - cycle(ins.name, "src", **ins.ops) + 1)


@part
def control_reads(r: Report) -> None:
    """vmov from scd reads r31 and crSCDEn in its cycle 5, so writes up to 3 bundles behind it count, and vmov mcd reads crMCDEn in its cycle 1."""
    ds = range(-4, 8)
    load = [movx("p1", DM), 8, I("VLDA_dmx_lda_x_idx_imm", dst="x0", ptr="p1", imm=0), I("VLDA_dmx_lda_x_idx_imm", dst="x1", ptr="p1", imm=64), 10]
    send2 = program([*ENABLE, *load, send("x0"), send("x1"), 20])
    base = [*ENABLE, movx("p1", DM + 0x800), movx("r0", 0), movx("r3", 1), movx("r31", 0), 8]

    def data(n: int) -> np.ndarray:
        d = np.zeros((2 * n, 1024), np.uint8)
        d[1::2, :64], d[1::2, 64:128] = 0x11, 0x22
        return d

    def got(receivers: list[bytes], senders: list[bytes] | None = None) -> np.ndarray:
        return pairs(receivers, senders or [send2] * len(receivers), data(len(receivers)))[0]

    def vst(x: str, imm: int = 0) -> I:
        return I("VST_dmx_sts_x_idx_imm" if x.startswith("x") else "VST_dmx_sts_bm_idx_imm", src=x, ptr="p1", imm=imm)

    written = cycle("MOV_alu_mv_mv_mv_scl", "dst", dst="crSCDEn", src="r0")
    out = got([program([*base, *placed(receive("x5"), mv("crSCDEn", "r0"), d), 20, vst("x5"), 8]) for d in ds])
    r.equal("vmov x, scd: the distances behind it at which clearing crSCDEn still counts", [d for d, v in zip(ds, out, strict=True) if v[0x200] != 0x11111111],
            [d for d in ds if d <= cycle("VMOV_lda_mv_scd_x", "use crSCDEn", dst="x5") - 1 - written])
    out = got([program([*base, *placed(receive_at("dm1"), mv("r31", "r3"), d), 20, vst("bmll1"), vst("bmlh1", 64), 8]) for d in ds])
    r.equal("vmov dm, scd, r31: the distances behind it at which a write of r31 counts", [d for d, v in zip(ds, out, strict=True) if v[0x210] == 0x11111111],
            [d for d in ds if d <= cycle("VMOV_lda_mv_scd_dm_reg", "c", dst="dm1", c="r31") - 1 - written])
    ks = range(1, 10)
    out = got([program([*base, receive_incr("dm1"), *at(k, mv("r6", "r31")), 20, I("ST_dms_sts_idx_imm", src="r6", ptr="p1", imm=0), 8]) for k in ks])
    r.equal("vmov dm, scd, r31++: a mov reads the new r31 from distance", first(ks, [v[0x200] == 1 for v in out]),
            cycle("VMOV_lda_mv_scd_dm_dyn", "r_out", dst="dm1", r_out="r31", r="r31"))
    out = got([program([*base, receive("x5"), *at(k, vst("x5")), 20]) for k in ks])
    r.equal("vmov x, scd: a vst of x stores the word from distance", first(ks, [v[0x200] == 0x11111111 for v in out]),
            cycle("VMOV_lda_mv_scd_x", "dst", dst="x5"))
    senders = [program([*ENABLE, *load, movx("r0", 0), 8, *placed(send("x0"), mv("crMCDEn", "r0"), d), 10, mv("crMCDEn", "r15"), 8, send("x1"),
                        20]) for d in ds]
    out = got([program([*base, receive("x5"), 20, vst("x5"), 8])] * len(ds), senders)
    r.equal("vmov mcd: the distances at which clearing crMCDEn no longer stops the send", [d for d, v in zip(ds, out, strict=True) if v[0x200] == 0x11111111],
            [d for d in ds if d > cycle("VMOV_st_mv_mcd_x", "use crMCDEn", src="x0") - 1 - written])


@part
def moves_without_word(r: Report) -> None:
    """A receive with crSCDEn 0 or r31 above 3, and a send with crMCDEn 0, neither wait nor use the link; writes up to 3 bundles behind decide too."""
    cases: dict[str, tuple[list, list, bool]] = {"vmov x": ([], [receive()], False),
                                                 "vmov x, crSCDEn 0": ([movx("r14", 0), 4, mv("crSCDEn", "r14"), 8], [receive()], True)}
    for v in (0, 3, 4, 5, 7, 8, 256, 1 << 16, -1 << 31, -1):
        for what, ins in ((f"r31 = {v}", receive_at("dm1")), (f"r31++ = {v}", receive_incr("dm1"))):
            cases[what] = [movx("r31", v), 4], [ins], not 0 <= v < 4
    for k in range(1, 6):
        cases[f"crSCDEn 0 written {k} behind"] = [movx("r14", 0), 4], [receive(), *at(k, mv("crSCDEn", "r14"))], k <= 3
        cases[f"r31 = 9 written {k} behind"] = [movx("r31", 0), 4], [receive_at("dm1"), *at(k, movx("r31", 9))], k <= 3
    programs = [program([*HEAD, movx("r6", 0), 2, store("r6"), movx("p0", DM), movx("r6", 1), 4, *ENABLE, *before, *body, 20, store("r6"), 8])
                for before, body, _ in cases.values()]
    out = np.concatenate([pairs(programs[i:i + 16], [IDLE] * len(programs[i:i + 16]), out_len=64)[0] for i in range(0, len(programs), 16)])
    names = list(cases)
    r.arrays("on a link without a word, completes", out[:, 0] == 1, np.array([c for _, _, c in cases.values()]), lambda k: names[k])
    full = program([*HEAD, movx("r6", 0), 2, store("r6"), movx("p0", DM), movx("r6", 1), 4, *ENABLE, send(), 10, send(), 10, movx("r14", 0), 4,
                    mv("crMCDEn", "r14"), 8, send(), 10, store("r6"), 8])
    r.equal("a send with crMCDEn 0 into a full cascade completes", int(pairs([IDLE], [full], out_len=64)[1][0, 0]), 1)


# --- where a core waits ------------------------------------------------------------------------------------------------

@part
def blocking_read(r: Report) -> None:
    """A blocking stream read holds no bundle at its issue: the core issues the 5 bundles behind it, each once, and then stops."""
    ks = range(1, 13)
    on_the_way = [*HEAD, count("l5"), write("r1"), write_last("r1"), read("r3")]
    out = cores([program([*on_the_way, *at(k, count("l6")), 12, store("r10"), store("r12"), 8, read_nb("r3"), 8]) for k in ks], LOOPBACK)
    r.equal("word on its way: cycles lost in front of the bundle at distance 1..12", [int(v[1]) - int(v[0]) - 3 - k for k, v in zip(ks, out, strict=True)],
            [0] * 5 + [7] * 7)
    empty = [*HEAD, movx("r6", 0x600D), *[read_nb("r9")] * 8, 8]
    out = cores([program([*empty, read("r3"), *at(k, write_last("r1")), 20, store("r6"), 8]) for k in ks], LOOPBACK)
    r.equal("empty input: the distances at which a write sends the very word the read waits for", [k for k, v in zip(ks, out, strict=True) if v[0] == 0x600D],
            list(range(1, 6)))
    ks = range(1, 11)
    body = [*HEAD, movx("r6", 0), 8, write("r1"), write_last("r1"), read("r3")]
    out = cores([program([*body, *at(k, [inc("r6"), store("r2")]), write_last_nb("r2"), 20, store("r6"), *[read_nb("r4"), 12] * 2, mv("r5", "srSS0"), 2,
                          store("r4"), store("r5"), read_nb("r4"), 12, mv("r5", "srSS0"), 2, store("r5"), 8]) for k in ks], LOOPBACK)
    r.arrays("increment, store and write 1..10 bundles behind a waiting read, each done once", out[:, :5], np.tile([0x200, 1, 0x200, 3, 1], (len(ks), 1)),
             lambda k: f"distance {ks[k]}")


@part
def blocking_receive(r: Report) -> None:
    """A vmov from an empty cascade holds no bundle at its issue: the core issues the 4 bundles behind it, each once, and then stops."""
    ks = range(1, 13)
    late = program([*ENABLE, 3000, send(), 20])
    out, _ = pairs([program([*ENABLE, *HEAD, count("l5"), receive(), *at(k, count("l6")), 12, store("r10"), store("r12"), 8]) for k in ks], [late] * len(ks))
    r.equal("the core waits in front of the bundle at distance", first(ks, [int(v[1]) - int(v[0]) > 100 for v in out]), 5)
    out, _ = pairs([program([*ENABLE, *HEAD, movx("r6", 0), 8, receive(), *at(k, inc("r6")), 20, store("r6"), 8]) for k in ks], [late] * len(ks))
    r.arrays("an increment 1..12 bundles behind, done once", out[:, 0], np.ones(len(ks), np.uint32), lambda k: f"distance {ks[k]}")


@part
def blocking_write(r: Report) -> None:
    """A send into a full cascade, and a blocking stream write into a full port, act 1 cycle after their issue: the core stops before the next bundle."""
    ks = range(1, 13)
    later = program([*ENABLE, *HEAD, 3000, *[receive()] * 3, 20])
    full = [*ENABLE, *HEAD, send(), 10, send(), 10]
    _, out = pairs([later] * len(ks), [program([*full, count("l5"), send(), *at(k, count("l6")), 12, store("r10"), store("r12"), 8]) for k in ks])
    r.equal("send: the core waits in front of the bundle at distance", first(ks, [int(v[1]) - int(v[0]) > 100 for v in out]), 1)
    _, out = pairs([later], [program([*full, count("l5"), [send(), count("l6")], count("l7"), 12, store("r10"), store("r12"), store("r14"), 8])])
    counters = int(out[0, 1]) - int(out[0, 0]), int(out[0, 2]) - int(out[0, 1])
    r.equal("send: cycles up to the counter that its own bundle reads, and whether the next one waits", (counters[0], counters[1] > 1000), (1, True))
    fill = [x for _ in range(45) for x in (write_last_nb("r1"), inc("r1"), 6)]
    body = program([*HEAD, *fill, 20, count("l5"), [write_last("r2"), count("l6")], count("l7"), 12, store("r10"), store("r12"), store("r14"), 8])
    with Rig() as rig:  # (the port back to the core is closed until about cycle 1024)
        v = rig.run([body], None, out_len=64, cycles=1 << 12, setup=LOOPBACK[:3], late=LOOPBACK[3:]).view(np.uint32)[0]
    counters = int(v[1]) - int(v[0]), int(v[2]) - int(v[1])
    r.equal("stream write: cycles up to the counter that its own bundle reads, and whether the next one waits", (counters[0], counters[1] > 300), (1, True))


@part
def word_out_and_word_in(r: Report) -> None:
    """When a word is to go out and one to come in before the same bundle, the outgoing one does not wait, but while it has no room nothing is taken."""
    programs = []
    ds = range(8)
    for d in ds:
        low = program([movx("p0", DM), movx("r6", 0), 2, store("r6"), movx("p0", DM), *ENABLE, movx("r6", 1), receive(), 10, store("r6"), 8])
        mid = program([*ENABLE, *([[receive("x1"), send("x2")]] if d == 0 else [receive("x1"), *at(d, send("x2"))]), 20])
        programs += [IDLE, low, mid, IDLE]
    out = cores(programs, CASCADE, out_len=64)
    r.equal("the distances of a send behind a receive that waits for ever at which it goes out", [d for d in ds if out[4 * d + 1, 0] == 1], list(range(5)))
    sends = [x for i in range(8) for x in (send(), 10, movx("r2", i + 1), 1, store("r2"), 10)]
    top = program([*HEAD, movx("r3", 0), *[store("r3")] * 8, *HEAD, *ENABLE, *sends])
    programs = []
    for d in ds:
        mid = program([*ENABLE, send("x2"), 10, send("x2"), 100, *([[receive("x1"), send("x2")]] if d == 0 else [receive("x1"), *at(d, send("x2"))]), 20])
        programs += [IDLE, IDLE, mid, top]
    out = cores(programs, CASCADE, out_len=64)
    r.equal("with its own cascade full, the words that a core takes, by the distance of its send behind its receive",
            [int((out[4 * d + 3, :8] != 0).sum()) - 2 for d in ds], [0] * 5 + [1] * 3)


@part
def two_words_in(r: Report) -> None:
    """When a stream word and a cascade word are to come in before the same bundle, neither is taken before both are there: the cascade word keeps its place in the link
    while the core waits for the stream, and a .nb read beside a cascade wait looks for its word at the end of the wait."""
    ds = [-2, -1, 1, 2, 3]  # (the read takes its word 6 bundles behind its issue, the receive 5: they meet where the receive is 1 bundle behind the read)
    sends = [x for i in range(4) for x in (send(), 10, movx("r2", i + 1), 1, store("r2"), 10)]
    programs = []
    for d in ds:
        low = program([*ENABLE, 2000, *placed(read("r9"), receive(), d), 20])
        programs += [low, program([*HEAD, movx("r3", 0), *[store("r3")] * 4, *HEAD, *ENABLE, *sends])]
    out = cores([*programs, *[IDLE] * (32 - len(programs))], [*CASCADE, *LOOPBACK], out_len=64)
    r.equal("the cascade words that leave the link while the core waits for ever for a stream word, by the distance of the receive behind the read",
            [int((out[2 * k + 1, :4] != 0).sum()) - linked.Cascade.WORDS for k in range(len(ds))], [int(d < 1) for d in ds])
    ks = range(-5, 0)
    programs = []
    for k in ks:
        programs += [program([*ENABLE, *HEAD, movx("r9", 0x77), 8, write_last("r1"), 30, read("r8"), 20, write_last("r2"), *placed(read_nb("r9"), receive(), -k), 20, store("r9"), 8]),
                     program([*ENABLE, 2000, send(), 20])]
    out = cores([*programs, *[IDLE] * (32 - len(programs))], [*CASCADE, *LOOPBACK], out_len=64)
    r.equal("a word that comes in a receive's wait is there for a .nb read at distance", first(ks, [int(out[2 * n, 0]) == 0x200 for n in range(len(ks))]), -1)


@part
def full_loopback(r: Report) -> None:
    """A write into a full loopback needs the read that makes room to be 6 bundles ahead: 5 behind a mov r, ss it waits for ever."""
    fill = [x for _ in range(39) for x in (write_last_nb("r1"), inc("r1"), 6)]
    ks = range(1, 13)
    for name, ins in (("mov r, ss", read("r9")), ("mov.nb r, ss", read_nb("r9"))):
        with Rig() as rig:
            rig.run([DRAIN] * 32, None, out_len=64, cycles=1 << 14, setup=LOOPBACK)
            out = rig.run([program([*HEAD, movx("r6", 0), 2, store("r6"), movx("p0", DM), movx("r6", 0x600D), *fill, 40, ins, *at(k, write_last("r2")), 20,
                                    store("r6"), 8, *[read_nb("r4")] * 45, 8]) for k in ks], None, out_len=64, cycles=1 << 14, setup=LOOPBACK).view(np.uint32)
        r.equal(f"{name}: the distances of a blocking write behind it that complete", [k for k, v in zip(ks, out[:, 0].tolist(), strict=True) if v == 0x600D],
                list(range(6, 13)))


@part
def passing_on(r: Report) -> None:
    """A core that receives and sends in every bundle passes one word a cycle on, and sends each word 7 bundles behind the receive that took it."""
    n = 48
    load = [movx("p1", DM + 512), 8, *[I("VLDA_dmx_lda_x_idx_imm", dst=f"x{j}", ptr="p1", imm=64 * j - 512) for j in range(12)], 10]
    top = program([*ENABLE, *load, *HEAD, *[send(f"x{j % 12}") for j in range(n)], 20])
    mid = program([*ENABLE, *HEAD, 500, count("l5"), *[[receive("x1"), send("x1")]] * n, 12, count("l6"), 12, store("r10"), store("r12"), 8])
    low = program([*ENABLE, *HEAD, *[receive(f"x{j % 12}") for j in range(n)], 20, movx("p1", DM + 0x800 + 512), 2,
                   *[I("VST_dmx_sts_x_idx_imm", src=f"x{j}", ptr="p1", imm=64 * j - 512) for j in range(12)], 8])
    data = np.zeros((4, 768), np.uint8)
    for j in range(12):
        data[3, 64 * j:64 * j + 64] = j + 1
    out = cores([IDLE, low, mid, top], CASCADE, data)
    r.equal(f"cycles of {n} bundles that receive and send", int(out[2, 1]) - int(out[2, 0]) - 13, n)
    words = out[1, 0x200:0x200 + 12 * 16].reshape(12, 16)[:, 0] & 0xFF
    r.arrays("the word that the last core gets in receive j is the first core's j - 7", words,
             np.array([(j - 7) % 12 + 1 for j in range(n - 12, n)], np.uint32),
             lambda k: f"receive {n - 12 + k}")


@part
def frozen_pipeline(r: Report) -> None:
    """A core that waits on a link freezes its whole pipeline: a load on its way does not land during the wait."""
    latency = cycle("LDA_dms_lda_idx_imm", "dst", dst="r5", ptr="p1", imm=0)
    for what, setup in (("blocking read", LOOPBACK), ("vmov x, scd", CASCADE)):
        for d in (1, 4):
            programs = []
            ks = range(d + 1, d + 13)
            for k in ks:
                head = [*ENABLE, *HEAD, movx("p1", DM + 0x1000), movx("r5", 0x5555), 8, store("r5", "p1"), 8, movx("p1", DM + 0x1000), movx("r5", 0xAAAA), 8]
                wait = [write("r1"), write_last("r2"), read("r3")] if setup is LOOPBACK else [receive()]
                tail = [read_nb("r9")] if setup is LOOPBACK else []
                programs.append(program([*head, *wait, *at(d, I("LDA_dms_lda_idx_imm", dst="r5", ptr="p1", imm=0)), *at(k - d, mv("r6", "r5")), 20,
                                         store("r6"), 8, *tail, 8]))
            out = cores(programs, setup) if setup is LOOPBACK else pairs(programs, [program([*ENABLE, 3000, send(), 20])] * len(programs))[0]
            got = first(ks, [v == 0x5555 for v in out[:, 0]])
            r.equal(f"{what}, a load at distance {d}: its result is there for a move so many bundles behind the load", None if got is None else got - d,
                    latency)


# --- the memory during a wait ------------------------------------------------------------------------------------------

LOCKS_OVERFLOW = 0x1F120  # a bit for each lock that a release took above 63: writing 1 repairs it
PLACE, VECTOR = 0x1000, 0x800  # in data memory: the word that the accesses use, 64 bytes of ones
OLD, NEW = 0x01010104, 0x02020202  # what the word holds before the wait, and what it gets during the wait
SETUP = [*ENABLE, *HEAD, movx("p1", DM + PLACE), movx("p2", DM + PLACE + 64), movx("p3", DM + VECTOR), movx("r1", 0x03030303), movx("r26", -64), movx("r24", 0),
         movx("r31", 0), movx("r5", -1), mv("s0", "r24"), 8, I("VLDA_dmx_lda_x_idx_imm", dst="x0", ptr="p3", imm=0),
         *[I("VLDA_dmx_lda_bm_idx_imm", dst=x, ptr="p3", imm=0) for x in ("bmll0", "bmlh0")], I("VLDA_dmx_lda_fifohl_idx_imm", dst="sfl", ptr="p3", imm=0), 10]
ON_THE_WAY = {
    "st": I("ST_dms_sts_idx_imm", src="r1", ptr="p1", imm=0), "vst": I("VST_dmx_sts_x_idx_imm", src="x0", ptr="p1", imm=0),
    "vst.push": I("VST_PUSH_512", src="x0"), "vst.flush": I("VST_FLUSH_512_normal_flush"),
    "vst.srs": I("VST_SRS_2x_dm_sts_srs_cm_idx_imm_srsSign0", src="cml0", su="s0", ptr="p1", imm=0),
    "vst.push with a conversion": I("VST_PUSH_544_CONV_bfp16ebs16_ebs8", src="ex0"), "vst.flush with a conversion": I("VST_FLUSH_512_CONV_normal_flush"),
    "st.s8": I("ST_s8_idx_imm", src="r1", ptr="p1", imm=0), "st.s16": I("ST_s16_idx_imm", src="r1", ptr="p1", imm=0)}
LOAD = I("LDA_dms_lda_idx_imm", dst="r7", ptr="p1", imm=0)
AROUND = range(-9, 7)  # distances from the instruction that waits to the access
ODD, EVEN = [k for k in range(32) if k % 2], [k for k in range(32) if k % 2 == 0]  # cores: a cascade goes from an odd one to the even one below


@dataclasses.dataclass
class Wait:
    """An instruction at which the core stops, and how the wait ends: ``late`` register writes, or what the core at the cascade's other end does."""

    ins: I
    stop: int  # the first distance behind it at which no bundle is issued
    before: list = dataclasses.field(default_factory=list)
    setup: list = dataclasses.field(default_factory=list)
    late: list = dataclasses.field(default_factory=list)
    partner: list = dataclasses.field(default_factory=list)

    @property
    def receives(self) -> bool:
        """Whether it waits for a cascade word (from the core above it)."""
        return bool(self.partner) and self.ins.name != send().name


WAITS = {"acq": Wait(I("ACQ_mLockId_imm", id=49, s1="r5"), 4, setup=[(-1, CORE_LOCK + 16, 0)], late=[(-1, CORE_LOCK + 16, 1)]),
         "mov r, ss": Wait(read("r9"), 6, before=[write("r1"), write_last("r1"), 60], setup=LOOPBACK[:3], late=LOOPBACK[3:]),
         "vmov x, scd": Wait(receive("x5"), 5, setup=CASCADE, partner=[send()]),
         "vadd with scd": Wait(I("VADD_vmac_cm2_add_scd", dst="dm3", acc1="dm3", acc="r24"), 2, setup=CASCADE, partner=[send()]),
         "mov ms": Wait(write_last("r1"), 1, before=[x for _ in range(45) for x in (write_last_nb("r1"), 6)], setup=LOOPBACK[:3], late=LOOPBACK[3:]),
         "vmov mcd": Wait(send(), 1, before=[send(), 10, send(), 10], setup=CASCADE, partner=[receive()] * 3)}


def around(w: Wait, access: I) -> tuple[list[int], list[bytes]]:
    """The access at each distance from the instruction that waits (in one bundle with it only if their slots differ)."""
    slots = {isa.INS[x.name]["slot"] for x in (w.ins, access)}
    ds = [d for d in AROUND if d or len(slots) == 2]
    return ds, [program([*SETUP, *w.before, 30, *placed(w.ins, access, d), 20, store("r7"), 20]) for d in ds]


def arranged(w: Wait, codes: list[bytes], *, change: list | None = None, ends: bool = True) -> tuple[list[bytes], list[int]]:
    """The programs of the 32 cores and which of them run ``codes``, in which the core waits at w's instruction. ends: a partner at a cascade's other end does
    its part after about 1500 cycles, ``change`` before it."""
    places = (EVEN if w.receives else ODD)[:len(codes)]
    programs = [program([*ENABLE, 1500, *(change or []), *w.partner, 20]) if w.partner and ends else IDLE] * 32
    for k, p in zip(places, codes, strict=True):
        programs[k] = p
    return programs, places


def served(w: Wait, codes: list[bytes], data: np.ndarray, *, change: list | None = None, setup: list | None = None, late: list | None = None,
           ends: bool = True) -> np.ndarray:
    """The data memories [n, bytes] of the cores that run ``codes``, whose wait the host or the partner ends. change: what the partner does before that. setup,
    late: more register writes before the programs and just before the host ends the wait. Not ends: the cores still wait when their memory is read."""
    programs, places = arranged(w, codes, change=change, ends=ends)
    with Rig() as rig:
        return rig.run(programs, data, out_len=data.shape[1], cycles=1 << 14, setup=[*w.setup, *(setup or [])],
                       late=[*(late or []), *w.late] if w.late and ends else [], leave=not ends)[places]


def vectors(n: int = PLACE + 128) -> np.ndarray:
    """Data memories with what ``SETUP`` loads."""
    data = np.zeros((32, n), np.uint8)
    data[:, VECTOR:VECTOR + 64] = 1
    return data


def laid(*items: tuple[int, I]) -> list:
    """Bundles with these instructions at these distances."""
    ds = [d for d, _ in items]
    return [[i for d, i in items if d == t] or 1 for t in range(min(ds), max(ds) + 1)]


def in_wait(w: Wait, access: I, *, ends: bool) -> tuple[list[int], np.ndarray]:
    """The distances and the data memories [n, bytes]. ends: the word at PLACE is changed during the wait, by the host or by the core that then ends it; else
    the core waits until its memory is read, still enabled."""
    ds, codes = around(w, access)
    change = [movx("p5", (0x40000 if w.receives else NORTH) + PLACE), movx("r2", NEW), 8, I("ST_dms_sts_idx_imm", src="r2", ptr="p5", imm=0), 50]
    data = vectors()
    if ends:
        data[:, PLACE:PLACE + 4].view(np.uint32)[:] = OLD
    return ds, served(w, codes, data, change=change, late=[(k, PLACE, NEW) for k in ODD[:len(ds)]], ends=ends)


@part
def stores_during_a_wait(r: Report) -> None:
    """A wait does not hold back a store that is on its way to memory: one that writes in cycle c is, once the core has issued the bundle c - 5 behind it."""
    for what, w in WAITS.items():
        for name, ins in ON_THE_WAY.items():
            ds, out = in_wait(w, ins, ends=False)
            last = w.stop - 1 - (store_time(ins.name) - STORE_AT)
            r.arrays(f"{what} waits for ever: a {name} at this distance is in memory", out[:, PLACE:].any(1), np.array([d <= last for d in ds]),
                     lambda k, ds=ds: f"distance {ds[k]}")


@part
def loads_during_a_wait(r: Report) -> None:
    """Every load that the core issues before it stops reads memory before the wait ends, the one of an ``st.s8`` too, which may write its old word afterwards."""
    for what, w in WAITS.items():
        ds, out = in_wait(w, LOAD, ends=True)
        r.arrays(f"{what}: the word that an lda at this distance gets (the word changes during the wait)", out[:, :4].copy().view(np.uint32)[:, 0],
                 np.array([OLD if d < w.stop else NEW for d in ds], np.uint32), lambda k, ds=ds: f"distance {ds[k]}")
        ds, out = in_wait(w, ON_THE_WAY["st.s8"], ends=True)
        last = w.stop - 1 - (store_time("ST_s8_idx_imm") - STORE_AT)
        want = [NEW if d <= last else (OLD if d < w.stop else NEW) & ~0xFF | 3 for d in ds]
        r.arrays(f"{what}: the word that an st.s8 at this distance leaves (the word changes during the wait)", out[:, PLACE:PLACE + 4].copy().view(np.uint32)[:, 0],
                 np.array(want, np.uint32), lambda k, ds=ds: f"distance {ds[k]}")


@part
def byte_stores_that_meet_across_a_wait(r: Report) -> None:
    """Which stores meet in the store pipeline is a matter of bundles, wherever a wait falls between them: a byte store does not reach its own address if a push,
    a flush or a ``vst.srs`` stands 4 bundles behind it (they meet in the late address stage), if another byte store stands 1 to 3 bundles behind it, or if a
    store behind it writes in its cycle."""
    write_ = store_time("ST_s8_idx_imm")
    late = [name for name, ins in ON_THE_WAY.items() if name.startswith("vst.")]
    pairs_ = {(name, d): (d == 4 and name in late) or d == write_ - store_time(ON_THE_WAY[name].name) for name in ("st", *late) for d in r.pick((3, 4, 5, 6), (4, 6))}
    pairs_ |= {("st.s8", d): d < 4 for d in r.pick((1, 2, 3, 4, 5, 6), (3, 4))}
    first_ = I("ST_s8_idx_imm", src="r1", ptr="p5", imm=0)  # (r1, as in the others: two registers would meet at the read port)
    for what, w in WAITS.items():
        for (name, apart), meet in pairs_.items():
            second = ON_THE_WAY[name]
            ds = [d for d in AROUND if (d or w.ins.slot != first_.slot) and (d + apart or w.ins.slot != second.slot)]
            codes = [program([*SETUP, movx("p5", DM + PLACE + 0x40), *w.before, 30, *laid((0, w.ins), (d, first_), (d + apart, second)), 20])
                     for d in ds]
            out = served(w, codes, vectors())
            r.arrays(f"{what}, an st.s8 and a {name} {apart} bundles behind it: whether the byte arrives at its own address", out[:, PLACE + 0x40] == 3,
                     np.full(len(ds), not meet), lambda k, ds=ds: f"the st.s8 at distance {ds[k]}")


@part
def tile_registers_during_a_wait(r: Report) -> None:
    """``lda.tm`` and ``st.tm`` use their register in the cycle after the next bundle: in the last bundle before the core stops they wait with it, one bundle
    earlier they do not."""
    lock = 4  # (its value is the register: it survives the core's reset, and the next program reads it)
    head = [*SETUP, movx("p5", TM + lock_at(lock)), movx("r2", 9), 8]
    write_, read_ = I("ST_TM_idx_imm", src="r2", ptr="p5", imm=0), I("LDA_TM_idx_imm", dst="r7", ptr="p5", imm=0)
    for what, w in WAITS.items():
        ds = [d for d in AROUND if d or w.ins.slot != write_.slot]
        codes = [program([*head, *w.before, 30, *placed(w.ins, write_, d), 20]) for d in ds]
        programs, places = arranged(w, codes, ends=False)
        with Rig() as rig:
            rig.run(programs, vectors(), out_len=64, cycles=1 << 13, setup=[*w.setup, (-1, BUS, 1), (-1, lock_at(lock), 0)], leave=True)
            got = lock_values(rig)[places, lock]
        r.arrays(f"{what} waits for ever: the register after an st.tm of 9 at this distance", got, np.array([9 if d < w.stop - 1 else 0 for d in ds]),
                 lambda k, ds=ds: f"distance {ds[k]}")
        if w.late:  # (the host changes the register, then ends the wait)
            ds = [d for d in AROUND if d or w.ins.slot != read_.slot]
            out = served(w, [program([*head, *w.before, 30, *placed(w.ins, read_, d), 20, store("r7"), 20]) for d in ds], vectors(),
                         setup=[(-1, BUS, 1), (-1, lock_at(lock), 1)], late=[(-1, lock_at(lock), 2)])
            r.arrays(f"{what}: an lda.tm at this distance gets the register's value from before (1) or after the wait (2)",
                     out[:, :4].copy().view(np.uint32)[:, 0], np.array([1 if d < w.stop - 1 else 2 for d in ds], np.uint32), lambda k, ds=ds: f"distance {ds[k]}")
    ds, wait = [1, 2, 3], WAITS["acq"]
    break_ = [movx("r6", 1), I("REL_mLockId_imm", id=49, s1="r6"), 20]  # (from 63: the sum leaves the range, the value is 0 then)
    for what, register, value, change, before in (("whose lock an st.tm behind it gives", lock_at(1), 1, -1, []),
                                                  ("of a broken lock that an st.tm behind it repairs", LOCKS_OVERFLOW, 2, 0, break_)):
        codes = [program([*SETUP, movx("p5", TM + register), movx("r2", value), movx("r5", change), movx("r7", 1), 8, *before, *placed(wait.ins, write_, d), 20,
                          store("r7"), 20]) for d in ds]
        out = served(dataclasses.replace(wait, late=[]), codes, vectors(), setup=[(-1, BUS, 1), (-1, lock_at(1), 63 if before else 0)])
        r.arrays(f"an acq {what}: whether the core goes on", out[:, 0], np.array([d < wait.stop - 1 for d in ds], np.uint8),
                 lambda k: f"the st.tm at distance {ds[k]}")


# --- bank conflicts during a wait -------------------------------------------------------------------------------------

READ, BODY = 14, 40  # of a test: the bundle of the stream read, how many bundles it has
WINDOW = 14  # so many bundles in a row store the cycle counter, in l0 .. l13
STOP = WAITS["mov r, ss"].stop
SAME_BANK = [I("VLDA_dmx_lda_x_idx_imm", dst="x8", ptr="p4", imm=0), I("VLDB_dmx_ldb_x_idx_imm", dst="x9", ptr="p5", imm=0), I(STORE, src="r30", ptr="p6", imm=0)]
TO_ONE_BANK = [*[movx(p, DM + 0x4000) for p in ("p4", "p5", "p6")], movx("r30", 77), 16]  # what they need
HELD, LESS, ONE, NEVER_THERE = 30, "r28", "r29", "r30"  # the locks' value at the start of a program; changes of -1 and 1, and the 77 of r30: one of -51
CHANGES = [movx(LESS, -1), movx(ONE, 1), 1]
Test = tuple[int, tuple[tuple[int, int], ...], tuple[tuple[int, I], ...]]  # how long the read waits, (distance, cycles) of the conflicts, (distance, instruction)


def body(test: Test) -> list[list[I]] | None:
    """The bundles of a test: a stream read whose word comes so late that it waits, and around it bundles whose accesses meet in one bank. None if the slots do
    not suffice."""
    wait, conflicts, others = test
    rows: list[list[I]] = [[] for _ in range(BODY)]
    rows[READ + STOP + wait - (linked.Loopback.READY + 1)].append(write_last("r30"))  # (the word is in the loopback one cycle behind the write's issue)
    rows[READ].append(read("r31"))
    for d, ins in others:
        rows[READ + d].append(ins)
    for d, cycles in conflicts:
        slots = {i.slot for i in rows[READ + d]}
        free = [i for i in SAME_BANK if i.slot not in slots]
        if len(free) <= cycles:
            return None
        rows[READ + d] += free[:cycles + 1]
    return rows


def conflicting(rng: np.random.Generator, n: int) -> list[Test]:
    """Every single conflict around every wait of up to 9 cycles, and n tests with several."""
    around_ = range(-8, 12)
    tests: list[Test] = [(w, ((d, x),), ()) for w in range(10) for d in around_ for x in (1, 2)]
    for _ in range(n):
        p = rng.choice([0.2, 0.4, 0.7])
        tests.append((int(rng.integers(14)), tuple((d, int(rng.integers(1, 3))) for d in around_ if rng.random() < p), ()))
    return [t for t in tests if body(t) is not None]


def on_both(r: Report, pieces: list[list], words: int, *, locks: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """uint32 [pieces, words]: what the pieces, which store so many words each at p7, leave on the NPU and in the simulator; they run one after the other, as
    many in a program as its memory holds. locks: the value of the core's own locks 0 to 3 at the start of each program."""
    head = [movx("p7", DM), movx("p3", TM + TIMER_LOW), *TO_ONE_BANK]
    programs, held = [isa.program(head, pad=False)], [0]
    for piece in pieces:
        x = isa.program(piece, pad=False)
        if len(programs[-1]) + len(x) > 0x3E00:
            programs.append(isa.program(head, pad=False))
            held.append(0)
        programs[-1] += x
        held[-1] += 1
    programs = [x + isa.program(END) for x in programs]
    programs = [x.ljust(-(-len(x) // 16) * 16, b"\0") for x in programs]
    simulated = list(spread(functools.partial(_on_core, locks=locks), list(enumerate(programs))))
    npu = []
    with Rig() as rig:
        for a in range(0, len(programs), 31):  # (none on the last core, whose timer the rig polls)
            some = programs[a:a + 31]
            npu += list(rig.run([*some, *[IDLE] * (32 - len(some))], None, out_len=4 * words * max(held), cycles=1 << 15,
                                setup=[*LOOPBACK, (-1, BUS, 1), *[(-1, lock_at(k), locks) for k in range(4) if locks is not None]]).view(np.uint32)[:len(some)])
    r.note(f"{len(pieces)} pieces in {len(programs)} programs")
    stored = lambda memories: np.concatenate([x[:n * words] for x, n in zip(memories, held, strict=True)]).reshape(-1, words)
    return stored(npu), stored(simulated)


def _on_core(numbered: tuple[int, bytes], locks: int | None) -> np.ndarray:
    """``looped`` on the core on which ``on_both`` runs its program of this number."""
    return looped(numbered[1], locks, numbered[0] % 31)


def looped(code: bytes, locks: int | None = None, place: int = 0) -> np.ndarray:
    """The data memory (uint32) that a program with its own loopback leaves in the simulator. locks: what the own locks hold at the start. place: the core's number, which
    a stream header holds."""
    core = Core(code, np.zeros((1, 1 << 16), np.uint8))
    core.place = np.array([PER_CORE * place])
    core.links = dict.fromkeys(("ms", "ss"), linked.Loopback())
    if locks is not None:
        core.locks = LockUnit(Locks([None] * 48 + [locks] * 16))
    assert not linked.run([core], limit=1 << 16), "waits for ever"
    return core.dm[0].copy().view(np.uint32)


def issue_cycles(test: Test, *, locks: int | None = None) -> int:
    """How many cycles the bundles of a test take in the simulator."""
    rows = body(test) or []
    x = looped(isa.program([movx("p7", DM), *TO_ONE_BANK, *CHANGES, count("l0"), *[x or 1 for x in rows], count("l1"), 8, I(STORE, src="r0", ptr="p7", imm=4),
                            I(STORE, src="r2", ptr="p7", imm=4), *END]), locks)
    return int(x[1]) - int(x[0]) - 1


def issued(r: Report, tests: list[Test], *, locks: int | None = None, before: list | None = None) -> tuple[np.ndarray, np.ndarray]:
    """[tests, bundles], of the NPU and of the simulator: in which cycle each bundle of a test is issued, in windows of bundles that read the cycle counter, a
    piece each. before: bundles in front of each piece."""
    windows = [range(a, min(a + WINDOW, BODY)) for a in range(0, BODY - 1, WINDOW - 1)]
    pieces = []
    for test in tests:
        for window in windows:
            rows = body(test) or []
            for n, t in enumerate(window):
                rows[t].append(count(f"l{n}"))
            pieces.append([*(before or []), *[x or 1 for x in rows], 14, *[I(STORE, src=f"r{2 * n}", ptr="p7", imm=4) for n in range(WINDOW)], 24])
    npu, simulated = ((x - x[:, :1]).reshape(len(tests), -1) for x in on_both(r, pieces, WINDOW, locks=locks))
    return npu, simulated


@part
def conflicts_during_a_wait(r: Report) -> None:
    """The accesses of the bundles in front of a wait reach their banks one bundle a cycle, also during the wait: a bank conflict that ends before the word comes
    costs nothing, and one that goes on after it holds the core, and the accesses behind it, until its last cycle."""
    tests = conflicting(r.rng("conflicts during a wait"), r.pick(1500, 150))
    npu, simulated = issued(r, tests)
    r.arrays("in which cycle each bundle is issued", npu, simulated, lambda k: f"a wait of {tests[k][0]} cycles, conflicts (distance, cycles) {tests[k][1]}")


def lock_instructions(rng: np.random.Generator) -> tuple[tuple[int, I], ...]:
    """One or two groups, at least 4 bundles apart: a lock instruction that is served at once, or an ``acq`` of more than the lock holds and 1 to 3 bundles behind it
    an instruction that gives both requests its own kind and change, so that the core waits until the refused one goes out again."""
    out, d = [], int(rng.integers(-8, 4))
    for _ in range(int(rng.integers(1, 3))):
        if rng.random() < 0.6:
            out.append((d, I("ACQ_mLockId_imm", id=48 + int(rng.integers(4)), s1=NEVER_THERE)))
            d += int(rng.integers(1, 4))
        name, change = ("ACQ_mLockId_imm", LESS) if rng.random() < 0.5 else ("REL_mLockId_imm", ONE)
        out.append((d, I(name, id=48 + int(rng.integers(4)), s1=change)))
        d += int(rng.integers(4, 10))
    return tuple(out)


@part
def one_hold_for_all(r: Report) -> None:
    """A lock that is not granted, a stream word that has not come and a bank conflict hold the core in the same way, and where they overlap the core stands only
    once: the bundles are issued in the cycles that the simulator gives with one rule for all. The cycle counter counts all of them."""
    rng = r.rng("one hold")
    drawn = conflicting(rng, r.pick(3000, 300))[-r.pick(3000, 300):]
    tests: list[Test] = [(w, c, lock_instructions(rng)) for w, c, _ in drawn]
    npu, simulated = issued(r, tests, locks=HELD, before=CHANGES)
    r.arrays("in which cycle each bundle is issued", npu, simulated, lambda k: f"a wait of {tests[k][0]} cycles, conflicts {tests[k][1]}, "
             f"locks {[(d, isa.text(i)) for d, i in tests[k][2]]}")


@part
def timer_during_a_wait(r: Report) -> None:
    """An ``lda.tm`` of the tile's timer reads it in the cycle after the next bundle is issued, whatever holds that bundle back: a wait, a bank conflict or both."""
    load = I("LDA_TM_idx_imm", dst="r28", ptr="p3", imm=0)
    tests: list[Test] = [(w, c, ((d, load),)) for w in range(8) for d in (-2, 1, 2, 3, 4, 5, 6) for c in ((), *[((a, x),) for a in range(-4, 8) for x in (1, 2)])]
    tests = [t for t in tests if body(t) is not None]
    pieces = []
    for test in tests:
        rows = body(test) or []
        rows[READ + test[2][0][0]].append(count("l0"))
        pieces.append([*[x or 1 for x in rows], 14, I(STORE, src="r0", ptr="p7", imm=4), I(STORE, src="r28", ptr="p7", imm=4), 10])
    npu, simulated = ((x[:, 1] - x[:, 0]).astype(np.int32) for x in on_both(r, pieces, 2))
    r.arrays("the timer minus the cycle counter of the same bundle", npu, simulated,
             lambda k: f"a wait of {tests[k][0]} cycles, conflicts {tests[k][1]}, the lda.tm at distance {tests[k][2][0][0]}")


@part
def byte_stores_and_stream_writes(r: Report) -> None:
    """An ``st.s8`` or ``st.s16`` reads its register 6 cycles after its issue over the port that brings the st slot its ``r`` register: 6 bundles behind it, the word
    of a stream write or the id of a header takes its place, and so does the second source of an ``add.nc``, for both."""
    rng = r.rng("the read port of r")
    pieces, what = [], []
    for name, d, size, add, _ in itertools.product(WRITES, (5, 6, 7), (8, 16), (False, True), range(r.pick(6, 1))):
        ops = {"id" if "id" in {o["name"] for o in isa.INS[name]["operands"]} else "src": "r2", "addr": "m1", "nw": int(rng.integers(4)), "op": int(rng.integers(4)),
               "pcktType": int(rng.integers(8)), "dst": "r28"}
        sent = [I(name, **{o["name"]: ops[o["name"]] for o in isa.INS[name]["operands"]})]
        row = laid((0, I(f"ST_s{size}_idx_imm", src="r1", ptr="p6", imm=0)), *[(d, x) for x in (*sent, *[I("ADD_NC_mv_add_rr", dst="r9", s0="r3", s1="r4")] * add)])
        values = [movx(x, int(v)) for x, v in zip(("r1", "r2", "r3", "r4", "m1"), rng.integers(1, 1024, 5), strict=True)]
        pieces.append([*values, movx("r9", 0), movx("r28", int(rng.integers(2))), 8, *row, 12, write_last("r0"), 24, *[x for k in (10, 11, 12) for x in (read_nb(f"r{k}"), 10)],
                       I("LDA_dms_lda_idx_imm", dst="r13", ptr="p6", imm=0), 8, *[I(STORE, src=f"r{k}", ptr="p7", imm=4) for k in (9, 10, 11, 12, 13)], 10])
        what.append(f"st.s{size}, {isa.INS[name]['asm']} {d} bundles behind it{', with an add.nc' * add}")
    npu, simulated = on_both(r, pieces, 5)
    r.arrays("the sum, three reads of the stream, the word in memory", npu, simulated, what.__getitem__)


@part
def pairing(r: Report) -> None:
    """A stream word without TLAST waits for a second word before it arrives, also a header of mov.ph or mov.cph."""
    forms = {"mov": write("r1"), "mov.nb": write_nb("r1"), "mov.ph": I("MOV_PH_mMStream_tlast_imm", id="r1", pcktType=1),
             "mov.cph": I("MOV_CPH_mMStream_tlast_imm", addr="m1", nw=1, op=1, id="r1")}
    probe = [read_nb("r4"), 10, mv("r6", "srSS0"), 1, store("r4"), store("r6")]
    out = cores([program([*HEAD, movx("m1", 9), 8, *[read_nb("r9")] * 8, 8, f, 3000, *probe, write("r2"), 30, *probe, *probe, 8]) for f in forms.values()],
                LOOPBACK)
    for k, v in zip(forms, out, strict=True):
        r.equal(f"{k} without TLAST: words found after 3000 cycles, and behind a second word", (int(v[1] >> 1), int(v[3] >> 1) + int(v[5] >> 1)), (0, 2))


@part
def read_behind_write(r: Report) -> None:
    """A .nb read finds a word of a loopback from 8 bundles behind the write that completes it; before that it returns the last word again."""
    ks = range(1, 11)
    arrival = linked.Loopback.READY - 5  # (from the cycle in which the word is put in, one behind the issue, to the take 6 behind the read's)
    for what, words in (("a pair", [write("r1"), write_last("r2")]), ("one TLAST word", [write_last("r1")])):
        out = cores([program([*HEAD, movx("r7", 0x700), 8, write_last("r7"), 20, read_nb("r3"), 12, *words, *at(k, read_nb("r4")), 12, mv("r5", "srSS0"), 2,
                              store("r4"), store("r5"), *[read_nb("r3"), 8] * 2]) for k in ks], LOOPBACK, out_len=64)
        word = 0x100
        want = np.array([[word, 2 | (what == "one TLAST word")] if k >= arrival else [0x700, 1] for k in ks])
        r.arrays(f"{what}: (word, srSS0) of a .nb read at distance 1..10", out[:, :2], want, lambda k: f"distance {ks[k]}")
    out = cores([program([*HEAD, write_last("r1"), 20, read_nb("r3"), read_nb("r4"), 12, mv("r5", "srSS0"), 2, store("r3"), store("r4"), store("r5"), 8])],
                LOOPBACK)
    r.equal("two .nb reads in two bundles, one word there: both get it, the second fails", out[0, :3], np.array([0x100, 0x100, 1], np.uint32))


@part
def one_per_bundle(r: Report) -> None:
    """A core writes its stream and reads it in every bundle, and takes a word from the cascade in every bundle, also from a sender that waits for room."""
    body = [*HEAD, count("l5"), *[[inc("r1"), write("r1")]] * 24, count("l6"), 100, store("r10"), store("r12"), 8, count("l5"),
            *[read(f"r{16 + i % 16}") for i in range(24)], count("l6"), 12, store("r10"), store("r12")]
    out = cores([program(body)], LOOPBACK)[0]
    r.equal("cycles of 24 writes, of 24 reads", (int(out[1]) - int(out[0]) - 1, int(out[3]) - int(out[2]) - 1), (24, 24))
    n = 47
    sender = program([*ENABLE, *HEAD, count("l5"), *[send()] * (n + 1), count("l6"), 12, store("r10"), store("r12"), 8])

    def receiver(gap: int, start: int) -> bytes:
        takes = [x for _ in range(n) for x in (receive(), *nops(gap))]
        return program([*ENABLE, *HEAD, *nops(start), receive(), 12, count("l5"), *takes, 12, count("l6"), 12, store("r10"), store("r12"), 8])
    for west, way in ((False, "north to south"), (True, "west to east")):
        got, _ = pairs([receiver(0, 0), receiver(1, 0), receiver(0, 2000)], [sender] * 3, west=west)
        r.equal(f"{way}: cycles of {n} receives in as many bundles, in twice as many, behind a sender that waits",
                [int(v[1]) - int(v[0]) - 13 for v in got], [n, 2 * n, n])


# --- r31 around the receives -------------------------------------------------------------------------------------------

def _quarter(v: np.ndarray) -> int | None:
    """Which quarter of a stored dm register holds a word, None for none."""
    q = np.flatnonzero(v.reshape(4, 16).any(1))
    return int(q[0]) if len(q) == 1 else None


def _store_dm(d: int, at_: int) -> list:
    return [movx("p2", DM + at_), 2, *[I("VST_dmx_sts_bm_idx_imm", src=f"{b[:-1]}{d}", ptr="p2", imm=64 * j) for j, b in enumerate(LANES)]]


def _words(n: int) -> list:
    """A sender of four words, and the data of n pairs."""
    load = [movx("p1", DM), 8, *[I("VLDA_dmx_lda_x_idx_imm", dst=f"x{j}", ptr="p1", imm=64 * j) for j in range(4)], 10]
    data = np.zeros((2 * n, 1024), np.uint8)
    for j in range(4):
        data[1::2, 64 * j:64 * j + 64] = j + 1
    return [program([*ENABLE, *load, *[send(f"x{j}") for j in range(4)], 20]), data]


@part
def index_loop(r: Report) -> None:
    """In a loop of r31++ receives a write of r31 = 0 counts up to 3 bundles behind its receive, or from 5 behind the last r31++ of the round before."""
    ms, next_at = range(1, 17), 12
    receivers = []
    for m in ms:
        slots: list[list[I]] = [[] for _ in range(20)]
        slots[0].append(receive_incr("dm0"))
        slots[next_at].append(receive_incr("dm1"))
        slots[m].append(mv("r31", "r0"))
        receivers.append(program([*ENABLE, movx("p0", DM), movx("r0", 0), movx("r31", 3), 600, *[s or 1 for s in slots], 20, *_store_dm(0, 0x800),
                                  *_store_dm(1, 0x900), store("r31")]))
    sender, data = _words(len(ms))
    out, _ = pairs(receivers, [sender] * len(ms), data)
    got = [(_quarter(v[0x200:0x240]), _quarter(v[0x240:0x280])) for v in out]
    # (the receive's index is read in its cycle 5: up to 3 behind it the write is for this receive; 4 behind it meets r31++ in one cycle: the OR)
    read_at = cycle("VMOV_lda_mv_scd_dm_dyn", "r", dst="dm0", r_out="r31", r="r31")
    want = []
    for m in ms:
        if m <= read_at - 2:
            want.append((0, 1))
        elif m == read_at - 1 or m >= next_at + read_at - 1:
            want.append((3, None))
        else:
            want.append((3, 0))
    r.equal("(quarter of the last receive of a round, of the next one) with the write 1..16 bundles behind the first", got, want)
    receivers = [program([*ENABLE, movx("r31", 0), 600, receive_incr("dm0"), *at(k, movx("r31", 2)), 20, receive("x9"), receive("x9"), receive("x9"), 10,
                          *_store_dm(0, 0x800), movx("p0", DM), 2, store("r31")]) for k in range(1, 8)]
    sender, data = _words(7)
    out, _ = pairs(receivers, [sender] * 7, data)
    r.equal("r31 = 0, r31++, a write of 2 at distance 1..7: (quarter used, r31 after)", [(_quarter(v[0x200:0x240]), int(v[0])) for v in out],
            [(2, 3)] * 3 + [(0, 3)] + [(0, 2)] * 3)


@part
def two_results(r: Report) -> None:
    """Results that land in one register in one cycle: r31++ and a mov into r31 leave the OR of both; a stream word or a load beats a later mov."""
    values = [(2, 5), (0, 6), (6, 1), (5, 8), (7, 1), (3, 0)]
    out, _ = pairs([program([*ENABLE, movx("r31", a), 600, receive_incr("dm0"), *at(4, movx("r31", b)), 20, movx("p0", DM), 2, store("r31"), 8]) for a,
                    b in values],
                   [program([*ENABLE, send(), 20])] * len(values), out_len=64)
    r.arrays("r31++ of a and a mov of b 4 bundles behind it: a + 1 | b", out[:, 0], np.array([a + 1 | b for a, b in values], np.uint32),
             lambda k: f"(a, b) = {values[k]}")
    a_ = np.array([a for a, _ in values], np.uint32)
    out = cores([program([*HEAD, movx("r1", a), movx("r7", b), 8, write_last("r1"), 20, read_nb("r3"), *at(6, mv("r3", "r7")), 12, store("r3"), 8]) for a,
                 b in values],
                LOOPBACK, out_len=64)
    r.arrays("mov r, ss of a and a mov of b into r 6 bundles behind it: a stays", out[:, 0], a_, lambda k: f"(a, b) = {values[k]}")
    out = cores([program([*HEAD, movx("p1", DM + 0x1000), movx("r1", a), movx("r7", b), 8, store("r1", "p1"), movx("p1", DM + 0x1000), 8,
                          I("LDA_dms_lda_idx_imm", dst="r3", ptr="p1", imm=0), *at(6, mv("r3", "r7")), 12, store("r3"), 8]) for a, b in values], LOOPBACK,
                          out_len=64)
    r.arrays("a load of a and a mov of b into its register 6 bundles behind it: a stays", out[:, 0], a_, lambda k: f"(a, b) = {values[k]}")


# --- from core to core -------------------------------------------------------------------------------------------------

PERIOD, STORES = 4, 220  # cycles between the stores of the sender's clock, how many


def _clocks(west: bool, rep: int, before: list, after: list, then: list) -> tuple[np.ndarray, np.ndarray]:
    """16 pairs whose clocks can be compared: the sender runs ``before``, stores a counter every PERIOD cycles, reads the cycle counter into l6 and runs
    ``after``; the receiver loads that counter once from its neighbour's memory and runs ``then``."""
    body = [*ENABLE, *nops(1000 if west else 0), *before, movx("p1", DM + 0x2000), movx("p0", DM), movx("r5", 0), 8, count("l5"), 7]
    for _ in range(STORES):
        body += [I("ST_dms_sts_idx_imm", src="r5", ptr="p1", imm=0), inc("r5"), PERIOD - 2]
    sender = program([*body, count("l6"), *after])
    receivers = [program([*ENABLE, movx("p1", (WEST if west else NORTH) + 0x2000), movx("p0", DM), 8, 260 + 16 * rep + k, count("l5"),
                          I("LDA_dms_lda_idx_imm", dst="r3", ptr="p1", imm=0), 19, count("l7"), *then, 12, store("r10"), store("r12"), store("r3"),
                          store("r14"), 8]) for k in range(16)]
    return pairs(receivers, [sender] * 16, west=west, out_len=64)


def _offset(start: int, seen: int, mid: int, s: list[int]) -> tuple[int, int] | None:
    """(at least, at most) that the sender's cycle counter is ahead of the receiver's, from the receiver's start, the counter it saw and its counter
    behind the load, and the sender's two reads. A load is taken to see a store of the cycle before, as within one core; a cycle that either side
    loses says that load and store met in one."""
    if seen in (0, STORES - 1):
        return None
    lost_s, lost_r = s[1] - s[0] - 8 - STORES * PERIOD, mid - start - 21
    stored, load = s[0] + 8 + PERIOD * seen, start + 1
    early, late = stored + 1 - load, stored + PERIOD - load
    if lost_r:
        early = late = stored - load
    if lost_s:
        early = late = stored + PERIOD - load
    return early, late


@part
def core_to_core(r: Report) -> None:
    """A receive issued 3 cycles before the other core's send does not wait, a vadd from the send's cycle on: a word costs 4 cycles to its first use."""
    after = 600
    ops: dict[str, str | int] = {"dst": "dm1", "acc1": "dm2", "c": "r31", "acc": "r5"}
    takers = {"vmov": (receive(), cycle("VMOV_lda_mv_scd_x", "use crSCDEn", dst="x1")),
              "vadd": (I("VADD_vmac_cm2_add_scd", **ops), cycle("VADD_vmac_cm2_add_scd", "use crSCDEn", **ops))}
    for (west, way), (what, (take, read_at)) in itertools.product(((False, "north to south"), (True, "west to east")), takers.items()):
        expected = 1 + linked.Cascade.READY - read_at  # (the send's act, the link, the take)
        lo, hi, used = -99, 99, 0
        for rep in range(3):
            got, sent = _clocks(west, rep, [], [after - 1, send(), 20, store("r10"), store("r12"), 8], [movx("r31", 0), 8, take, 10, count("l6")])
            for v, s in zip(got[:, :4].astype(int).tolist(), sent[:, :2].astype(int).tolist(), strict=True):
                start, resumed, seen, mid = v
                if (offset := _offset(start, seen, mid, s)) is None:
                    continue
                used += 1
                issue = resumed - 11 - (s[1] + after)  # (a take that never waits, issued then, gets the word at once)
                lo, hi = max(lo, issue + offset[0]), min(hi, issue + offset[1])
        r.equal(f"{way}: the earliest issue of a {what} that does not wait, cycles behind the send (at least, at most)", (lo, hi), (expected, expected))
        r.equal(f"{way}, {what}: pairs of clocks that could be compared", used >= 24, True)


@part
def freed_place(r: Report) -> None:
    """A place in a cascade link is free for the next send 1 cycle after the receiver took its word."""
    expected = cycle("VMOV_lda_mv_scd_x", "use crSCDEn", dst="x1") + linked.Cascade.FREED  # (from the receive's issue to the sender's next bundle)
    for west, way in ((False, "north to south"), (True, "west to east")):
        lo, hi = -99, 99
        for rep in range(3):
            got, sent = _clocks(west, rep, [send(), 10, send(), 10], [8, send(), count("l7"), 8, store("r10"), store("r12"), store("r14"), 8],
                                [2000, count("l6"), receive(), 10])
            for v, s in zip(got[:, :4].astype(int).tolist(), sent[:, :3].astype(int).tolist(), strict=True):
                start, taken, seen, mid = v
                if (offset := _offset(start, seen, mid, s)) is None:
                    continue
                gap = s[2] - (taken + 1)  # (the receive is in the bundle behind the read of the counter)
                lo, hi = max(lo, gap - offset[1]), min(hi, gap - offset[0])
        r.equal(f"{way}: cycles from a receive's issue to the bundle behind a send that waited for its place (at least, at most)", (lo, hi),
                (expected, expected))


# --- programs that wait for each other, cycle by cycle -----------------------------------------------------------------

DATA, VECTORS = 0x4000, 0x1000  # bytes of data memory that a program may fill; where its vectors start
SOURCE = 0x8000  # and its first data
LATER = 205  # cycles from the start of a core to that of the next one, about
LOGS = 10  # l0 .. l9 hold counters
DELAY = 4  # bundles from a read of the counter to its store
LOADS = {"lda": "VLDA_dmx_lda_x_idx_imm", "ldb": "VLDB_dmx_ldb_x_idx_imm"}


class Writer:
    """Bundles of a program and what it stores where."""

    def __init__(self, regs: dict[str, int]):
        self.code: list = [movx(k, v) for k, v in {"p0": DM, "p1": DM + VECTORS, "p3": DM + SOURCE, **regs}.items()] + [8]
        self.logs: deque[tuple[int, int]] = deque()  # (the bundle that read the counter, its register)
        self.free = deque(range(LOGS))
        self.at = 0  # stored words
        self.vectors = 0  # stored vectors, from ``VECTORS`` on
        self.counters: list[int] = []  # which of the stored words are counters
        self.bundle = 0

    def add(self, ins: list[I], rng: np.random.Generator, data: list[str], loads: float = 0) -> None:
        """A bundle with ``ins`` and what its free slots can log: the counter, a counter read before, one of ``data``. loads: how often a free slot loads;
        the loads and the stores of the log meet in a few banks."""
        ins, slots = list(ins), {i.slot for i in ins}
        for slot, load in LOADS.items() if loads else ():
            if slot not in slots and rng.random() < loads:
                ins.append(I(load, dst="x6" if slot == "lda" else "x7", ptr=str(rng.choice(["p0", "p3", "p3"])), imm=int(rng.choice([0, 0, 64]))))
        if "st" not in slots:
            if self.logs and self.logs[0][0] + DELAY <= self.bundle and (len(self.free) < 3 or rng.random() < 0.7 or not data):
                k = self.logs.popleft()[1]
                ins.append(store(f"r{2 * k}"))
                self.counters.append(self.at)
                self.free.append(k)
                self.at += 1
            elif data:
                reg = str(rng.choice(data))
                if reg[0] != "r":
                    ins.append(I(f"VST_dmx_sts_{'x' if reg[0] == 'x' else 'bm'}_pstm_nrm_imm", src=reg, ptr="p1", imm=64))
                    self.vectors += 1
                else:
                    ins.append(store(reg))
                    self.at += 1
        if "mv" not in slots and self.free:
            k = self.free.popleft()
            ins.append(count(f"l{k}"))
            self.logs.append((self.bundle, k))
        self.code.append(ins or 1)
        self.bundle += 1

    def build(self) -> bytes:
        rng = np.random.default_rng(0)
        self.code.append(12)
        self.bundle += 12
        while self.logs:
            self.add([I("NOPM")], rng, [])
        code = isa.program([*self.code, 4, I("DONE"), 4], pad=False)
        code += isa.program([1], pad=False) * (-len(code) % 16 // 2)
        return code + isa.program([I("J_lng", i=len(code)), 5])


def loopback_program(rng: np.random.Generator, length: int = 160, loads: float = 0) -> tuple[bytes, list[int], int]:
    """A random program of stream moves in the bundles of a program that logs the counter: (program, which stored words are counters, stored words)."""
    w = Writer({"r28": int(rng.integers(2)), **{f"r{k}": int(rng.integers(1 << 31)) for k in range(20, 28)}})
    w.code += [write_last("r20"), 1, read("r24"), 30]  # (a failed read returns the last word: this one)
    done, half, taken = 0, False, 0  # words that a read can get, a word without partner, words that reads may have taken
    busy, reads = rng.choice([0.1, 0.3, 0.7], 2)
    for _ in range(length):
        ins = []
        if rng.random() < busy and done - taken < 30:
            tlast = rng.random() < 0.4
            form = (write_last_nb if tlast and rng.random() < 0.3 else write_last) if tlast else (write_nb if rng.random() < 0.3 else write)
            ins.append(form(f"r{rng.integers(20, 28)}"))
            done, half = (done + 1 + half, False) if tlast or half else (done, True)
        if rng.random() < reads:
            if done > taken and rng.random() < 0.6:
                ins.append(read(f"r{rng.integers(24, 28)}"))
                taken += 1
            else:
                ins.append(read_nb(f"r{rng.integers(24, 28)}"))
                taken += done > taken
        if rng.random() < 0.15:
            ins.append(mv(f"r{rng.integers(20, 24)}", str(rng.choice(["srSS0", "srMS0"]))))
        w.add(ins, rng, [f"r{k}" for k in range(20, 28)], loads)
    return w.build(), w.counters, w.at


RECEIVE = ("VMOV_lda_mv_scd_x", "VMOV_lda_mv_scd_bm", "VMOV_0_mv_scd_cm", "VMOV_1_mv_scd_cm", "VMOV_0_mv_scd_dm_imm", "VMOV_3", "VMOV_lda_mv_scd_dm_reg",
           "VMOV_lda_mv_scd_dm_dyn", "VADD_vmac_cm2_add_scd", "VADD_vmac_cm2_add_scd_incr")


class Endless(linked.Cascade):
    """A link that always has a word and always has room."""

    def word(self, now: int) -> np.ndarray:
        return np.zeros((1, 64), np.uint8)

    def take(self, now: int) -> None: ...

    def room(self, now: int) -> bool:
        return True


def member(rng: np.random.Generator, *, sends: float, receives: float, loads: float = 0, length: int = 150) -> Writer:
    """The program of one core of a column: how often its bundles send, receive and load."""
    w = Writer({"p2": DM + SOURCE, "r20": 0, "r21": 1, "r22": 2, "r23": 3, "r31": 0, **{f"r{k}": int(rng.integers(1 << 31)) for k in range(24, 28)}})
    w.code += [I("VLDA_dmx_lda_x_idx_imm", dst=f"x{k}", ptr="p2", imm=64 * k) for k in range(8)] + [8]
    w.code += [I("VMOV_alu_mv_mv_x", dst=f"bm{h}{k}", src=f"x{(k + j) % 8}") for k in range(5) for j, h in enumerate(("ll", "lh", "hl", "hh"))]
    w.code += [I("VMOV_alu_mv_mv_x", dst=f"x{8 + k}", src=f"x{k}") for k in range(4)]
    w.code += [mv("crSCDEn", "r21"), mv("crMCDEn", "r21"), 8]
    vectors = [f"bm{h}{k}" for k in range(5) for h in ("ll", "lh", "hl", "hh")] + [f"x{k}" for k in range(8, 12)]
    for _ in range(length):
        ins = []
        if rng.random() < sends:
            src = str(rng.choice(vectors))
            ins.append(I("VMOV_st_mv_mcd_" + ("x" if src[0] == "x" else "bm"), src=src))
        if rng.random() < receives:
            name = str(rng.choice(RECEIVE))
            dst = (f"x{rng.integers(8, 12)}" if name.endswith("scd_x") else str(rng.choice(vectors[:20])) if name.endswith("scd_bm")
                   else f"cm{rng.choice(['l', 'h'])}{rng.integers(5)}" if name.endswith("cm") else f"dm{rng.integers(5)}")
            ops: dict[str, str | int] = {"acc1": f"dm{rng.integers(5)}", "acc": f"r{rng.integers(24, 28)}"} if name.startswith("VADD") else {}
            ins.append(I(name, dst=dst, **ops))
        if rng.random() < 0.12:
            ins.append(mv("r31", f"r{rng.integers(20, 24)}") if rng.random() < 0.6 else mv(str(rng.choice(["crSCDEn", "crMCDEn"])),
                                                                                           f"r{rng.choice([20, 21, 21])}"))
        w.add(ins, rng, [*vectors, "r31"], loads)
    return w


def moves_of(code: bytes, dm: np.ndarray) -> Counter:
    """How many words a program takes and sends when it never waits."""
    c = Core(code, dm[None])
    c.links = {"scd": Endless(), "mcd": Endless()}
    linked.run([c])
    return Counter(link for _, link in c.moves)


def memory(seed: tuple[int, int]) -> np.ndarray:
    """uint8 [4, 65536]: the first data of the cores of a column."""
    dm = np.zeros((4, 1 << 16), np.uint8)
    dm[:, SOURCE:SOURCE + 512] = np.random.default_rng([3, *seed]).integers(0, 256, (4, 512), np.uint8)
    return dm


Member = tuple[bytes, list[int], int, int]  # program, which stored words are counters, stored words, stored vectors


def column(seed: tuple[int, int], loads: float = 0) -> list[Member]:
    """Programs of two to four cores of a column, the lowest first: the top one sends, the others receive and pass on. loads: how often a free slot loads."""
    rng = np.random.default_rng([2, *seed])
    n, out, dm = int(rng.choice([2, 2, 2, 3, 4])), [], memory(seed)
    need = 0
    for k in range(n):
        density = rng.choice([0.05, 0.2, 0.5, 0.8], 2)
        while True:
            w = member(rng, sends=density[0] if k else 0, receives=density[1] if k < n - 1 else 0, loads=loads)
            counted = moves_of(copy.deepcopy(w).build(), dm[k])
            if counted["mcd"] <= need + 2 * bool(k):
                break
            density[0] /= 1.5
        if k and counted["mcd"] < need:
            w.code += [mv("crMCDEn", "r21"), 3, *[send("x3")] * (need - counted["mcd"])]
        code = w.build()
        out.append((code, w.counters, w.at, w.vectors))
        need = moves_of(code, dm[k])["scd"]
    return out


def together(codes: list[bytes], dm: np.ndarray, start: list[int]) -> list[Core]:
    """A column in the simulator."""
    column_ = [Core(c, d[None]) for c, d in zip(codes, dm, strict=False)]
    for lower, upper in itertools.pairwise(column_):
        lower.links["scd"] = upper.links["mcd"] = linked.Cascade()
    column_[0].links.setdefault("mcd", Endless())
    column_[-1].links.setdefault("scd", Endless())
    assert not linked.run(column_, start), "waits for ever"
    return column_


def clocks(n: list[int], todo: list[dict[int, list[str]]], conflicts: list[dict[int, int]], start: list[int]) -> list[list[int]]:
    """A model of the clocks alone: in which cycle each core issues each bundle. todo: bundle -> what has to be taken ("scd") or given ("mcd") before it.
    conflicts: bundle -> the cycles that a bank conflict of its accesses adds, 4 places behind it in the line to the memory."""
    ready: list[deque[int]] = [deque() for _ in n]  # (link k: from core k + 1 to core k)
    freed: list[deque[int]] = [deque() for _ in n]
    out: list[list[int]] = [[] for _ in n]
    now, busy = min(start), [s - 1 for s in start]
    line: list[deque[int]] = [deque([0] * 4) for _ in n]
    left, due = len(n), [list(x.get(0, ())) for x in todo]
    while left:
        for k, x in enumerate(out):
            if len(x) == n[k] or start[k] > now:
                continue
            if now > busy[k]:
                busy[k] = now + line[k].popleft()
                line[k].append(0)
            if "mcd" in due[k]:
                while freed[k - 1] and freed[k - 1][0] <= now:
                    freed[k - 1].popleft()
                if len(ready[k - 1]) + len(freed[k - 1]) < linked.Cascade.WORDS:
                    ready[k - 1].append(now + linked.Cascade.READY)
                    due[k].remove("mcd")
            if now < busy[k]:
                continue
            if "scd" in due[k] and "mcd" not in due[k] and ready[k] and ready[k][0] <= now:
                ready[k].popleft()
                freed[k].append(now + linked.Cascade.FREED)
                due[k].remove("scd")
            if not due[k]:
                line[k][-1] = conflicts[k].get(len(x), 0)
                x.append(now)
                left -= len(x) == n[k]
                due[k] = list(todo[k].get(len(x), ()))
        now += 1
    return out


def starts(col: list[Member], column_: list[Core], logs: list[np.ndarray]) -> list[int]:
    """How much later than at 0 each core started, from the counters that the NPU logged: searched with ``clocks``."""
    n = [(c.halt or 0) + 1 for c in column_]
    todo: list[dict[int, list[str]]] = []
    where = []
    for (code, counters, *_), c in zip(col, column_, strict=True):
        d: dict[int, list[str]] = {}
        for t, link in c.moves:
            d.setdefault(t, []).append(link)
        todo.append(d)
        where.append([k for k, (_, _, ins) in enumerate(isa.decode(code)) if any(i is not None and i.name == COUNTER for i in ins)][:len(counters)])
    todo[0] = {t: [x for x in v if x != "mcd"] for t, v in todo[0].items()}
    conflicts = [{b: int(cycles[0]) for b, cycles in c.conflicts} for c in column_]

    @functools.cache
    def late(start: tuple[int, ...]) -> list[int]:
        """By how much each counter that ``clocks`` gets wrong comes later on the NPU."""
        steps = [np.diff(h) - np.diff(np.array(t)[w]) for t, w, h in zip(clocks(n, todo, conflicts, list(start)), where, logs, strict=True)]
        return [int(d) for x in steps for d in x[x != 0]]

    def moved(start: tuple[int, ...], cores_: range, d: int) -> tuple[int, ...]:
        return tuple(x + d * (j in cores_) for j, x in enumerate(start))

    best = tuple(LATER * k for k in range(len(n)))
    parts = [x for k in range(1, len(n)) for x in (range(k, len(n)), range(k, k + 1))]  # (core k and all above it, core k alone)
    for reach in (40, 40, 300, 300, 1000):
        for some in parts:
            if late(best):  # (a core can start much later than usual: the first wait for it says how much, and in which core)
                steps = {*range(-reach, reach + 1), *(x + b for a in late(best)[:4] for x in (a, -a) for b in range(-8, 9))}
                best = min((moved(best, some, d) for d in steps), key=lambda s: (len(late(s)), sum(abs(x - y) for x, y in zip(s, best, strict=True))))
        if late(best):  # (two moves at once, where one alone puts another core wrong)
            best = min((moved(moved(best, x, a), y, -a) for a in {0, *late(best)[:4]} for x in parts for y in parts), key=lambda s: (len(late(s)), s))
    return list(best)


Verdict = tuple[int, int, str]  # cycles that the simulator's cores waited, words that crossed, what differs


def judge_column(job: tuple[tuple[int, int], list[Member], np.ndarray]) -> Verdict:
    """What the NPU left in the data memories of a column (uint8 [cores, DATA]) against the simulator."""
    seed, col, out = job
    codes = [x[0] for x in col]
    logs = [o.view(np.uint32)[x[1]].astype(np.int64) for o, x in zip(out, col, strict=True)]
    start = starts(col, together(codes, memory(seed), [0] * len(col)), logs)
    sim = together(codes, memory(seed), start)
    waited = sum(int(x.waited[0]) for x in sim)
    words = sum(link == "scd" for x in sim[:-1] for _, link in x.moves)
    wrong = []
    for k, (_, counters, stored, vectors) in enumerate(col):
        h, s = out[k].copy(), sim[k].dm[0, :DATA].copy()
        for x in (h, s):
            x.view(np.uint32)[counters] -= x.view(np.uint32)[counters[0]]
            x[4 * stored:VECTORS] = x[VECTORS + 64 * vectors:] = 0
        if (h != s).any():
            wrong.append(f"core {k}, byte {int(np.flatnonzero(h != s)[0]):#x}: {int((h != s).sum())} bytes differ")
    return waited, words, f"column of seed {seed}, {len(col)} cores started at {start}: {'; '.join(wrong)}" if wrong else ""


def _columns(r: Report, n: int, loads: float = 0) -> None:
    seeds = [(r.seed, k) for k in range(n)]
    cols = list(spread(functools.partial(column, loads=loads), seeds))
    idle = isa.program([I("DONE"), 4])
    outs = []
    for first_ in range(0, n, 128):
        with Rig() as rig:
            for some in range(first_, min(first_ + 128, n), 8):  # (8 columns a dispatch)
                programs, dm = [idle] * 32, np.zeros((32, SOURCE + 512), np.uint8)
                for c, col in enumerate(cols[some:some + 8]):
                    programs[4 * c:4 * c + len(col)] = [x[0] for x in col]
                    dm[4 * c:4 * c + len(col)] = memory(seeds[some + c])[:len(col), :SOURCE + 512]
                size = max(map(len, programs))
                o = rig.run([p.ljust(size, b"\0") for p in programs], dm, out_len=DATA, cycles=1 << 12, setup=CASCADE)
                outs += [o[4 * c:4 * c + len(col)].copy() for c, col in enumerate(cols[some:some + 8])]
    verdicts = list(spread(judge_column, list(zip(seeds, cols, outs, strict=True))))
    wrong = [v[2] for v in verdicts if v[2]]
    r.count("columns of two to four cores: data, status and counters", n, len(wrong), wrong[:2])
    r.note(f"{sum(len(c) for c in cols)} cores, {sum(v[1] for v in verdicts)} words crossed, {sum(v[0] for v in verdicts)} cycles waited")


@part
def cascade_programs(r: Report) -> None:
    """Random programs of columns of cores that wait for each other's cascade take the simulator's cycles and leave its data and registers."""
    _columns(r, r.pick(1024, 96))


@part
def cascade_programs_with_conflicts(r: Report) -> None:
    """The same with loads that meet in the banks: a word goes out in the first cycle of a bank conflict that holds the core, and is taken in its last."""
    _columns(r, r.pick(512, 64), loads=0.3)


def loopback_case(seed: tuple[int, int], loads: float = 0) -> tuple[bytes, list[int], int, np.ndarray]:
    """A program of ``loopback_program`` and what the simulator stores (uint32)."""
    for again in range(20):  # (a conflict can give a .nb read the word that a blocking read counts on, and this one waits for ever: another program then)
        code, counters, words = loopback_program(np.random.default_rng([1, *seed, *([again] if again else [])]), loads=loads)
        c = Core(code, np.zeros((1, 1 << 16), np.uint8))
        c.links = dict.fromkeys(("ms", "ss"), linked.Loopback())
        if not linked.run([c], limit=1 << 13):
            return code, counters, words, c.dm[0, :DATA].copy().view(np.uint32)
        assert loads, "waits for ever"
    raise AssertionError("every program waits for ever")


def _loopbacks(r: Report, n: int, loads: float = 0) -> None:
    cases = list(spread(functools.partial(loopback_case, loads=loads), [(r.seed, k) for k in range(n)]))
    size = max(len(c) for c, *_ in cases)
    drain = program([x for _ in range(90) for x in (read_nb("r5"), 3)])
    wrong, texts = 0, []
    with Rig() as rig:
        for first_ in range(0, n, 32):
            some = cases[first_:first_ + 32]
            rig.run([drain] * 32, None, out_len=64, cycles=1 << 10, setup=LOOPBACK)
            o = rig.run([c.ljust(size, b"\0") for c, *_ in some], np.zeros((len(some), SOURCE + 128), np.uint8), out_len=DATA, cycles=1 << 12,
                        setup=LOOPBACK).view(np.uint32)
            for k, (_, counters, words, want) in enumerate(some):
                h, s = o[k, :words].copy(), want[:words].copy()
                h[counters] -= h[counters[0]]
                s[counters] -= s[counters[0]]
                bad = np.flatnonzero(h != s)
                wrong += bad.size > 0
                if bad.size and len(texts) < 2:
                    j = int(bad[0])
                    kind = " (a counter)" if j in counters else ""
                    texts.append(f"program {first_ + k}: word {j} of {words}{kind}: NPU {int(h[j]):#x}, expected {int(s[j]):#x}")
    r.count("programs: data, status and counters", n, wrong, texts)


@part
def loopback_programs(r: Report) -> None:
    """Random programs of one core that reads and writes its own loopback take the simulator's cycles and leave its data and registers."""
    _loopbacks(r, r.pick(4096, 512))


@part
def loopback_programs_with_conflicts(r: Report) -> None:
    """The same with loads that meet in the banks: during a bank conflict a word goes out in the first cycle, and a ``.nb`` read looks for its word in the last."""
    for loads in (0.15, 0.4, 0.7):
        _loopbacks(r, r.pick(1024, 128), loads)
