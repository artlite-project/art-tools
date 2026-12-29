"""The trace unit of a core, mostly its execution trace (trace mode 2): it records only what the program's code does not tell, so that the address of every
bundle that ran can be rebuilt from the trace and the code.

The unit's stream goes through the tile's own switch into S2MM 0 and the tile's data memory, so a program is traced as it is: program counter events start
and stop the trace. The stream is words of 32 bits (big-endian in the packets) and frames of 4, 16 or 32 bits that do not cross a word::

    000t                branch of jz, jnz, jnzd: t = 1 taken
    0010                filler
    10 aaaaaaaaaaaaaa   target of j p, jl p, ret (14 bits)
    01 + 30 bits        a value that lc gets from a register
    1110nnnn            the last word again, n times; 110110nn nnnnnnnn: the same with 10 bits (rest of the word: 0xFE)
    F2 + 24 bits        start: the program counter; DC + 24 bits: stop, the program counter
    FE                  filler; FF: the unit was set up again while a trace ran"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

import numpy as np

from ... import isa
from ...isa import I
from ...npu.rig import CORE_LOCK, DM, Rig, Writes
from ...sim.control_flow import CONDITIONAL, REGISTER_JUMPS, TAKEN_JUMPS, Sequencer
from ..accesses import EMPTY, events
from ..code import BODY, EXIT, NOP, Code, b, movxm
from ..core.loops import generate, simulate
from ..report import Report, part
from ..scope import packets, routes
from ..work import spread

C = events("core")
AT, SIZE = 0xA000, 0x2000  # the trace's memory
END = 0x3000  # where the directed programs stop the trace
CORE_PACKET = 1
STOP_EVENT = C["USER_EVENT_1"]


def capture(rig: Rig, programs: list[bytes], *, ends: list[int] | None = None, data: np.ndarray | None = None, mode: int = 2, slots: tuple[int, ...] = (),
            stop: int = C["PC_0"], start_left_on: bool = False, late: Writes | None = None, cycles: int = 1 << 16) -> list[np.ndarray]:
    """Runs the programs with the trace unit on, from the bundle at address 0 to the one at ``ends``: the bytes of each core's trace. slots: the core
    events of the trace's eight slots; stop: the event that ends the trace."""
    masters = routes(rig)
    n = len(programs)
    d = np.zeros((n, 0x10000), np.uint8)
    if data is not None:
        d[:, :data.shape[1]] = data
    d[:, AT:AT + SIZE].view(np.uint32)[:] = EMPTY
    four = [int.from_bytes(bytes(([*slots, *[0] * 8])[k:k + 4]), "little") for k in (0, 4)]
    on = [(0x3F15C, 0xC0000000), (0x3F370, 1 << 24 | 31 << 16 | 1 << 8), (0x340D0, stop << 24 | C["PC_1"] << 16 | mode), (0x340D4, CORE_PACKET),
          (0x340E0, four[0]), (0x340E4, four[1]), *[(0x1D000 + 32 * 15 + 4 * i, v) for i, v in enumerate([(AT // 4) << 14 | SIZE // 4, 0, 0, 0, 0, 1 << 25])],
          (0x3F004, 0xC0000008), (0x1DE04, 15), (0x32024, 1 << 31)]  # (PC event 1: the bundle at address 0)
    off = [(-1, 0x1DE00, 2), (-1, 0x1DE00, 0), (-1, 0x340D0, 0), *[(k, 0x3F004, masters[k][1]) for k in range(n)], (-1, 0x32020, 0), (-1, 0x32024, 0)]
    setup = [*((-1, a, v) for a, v in on), *((k, 0x32020, 1 << 31 | e) for k, e in enumerate(ends or []))]  # (PC event 0: the end)
    # (the start event is turned off once the cores run: left on, it can start the unit again when the run's end resets the cores)
    quiet = [] if start_left_on else [(-1, 0x32024, 0)]
    o = rig.run(programs, d, setup=[*setup, (-1, CORE_LOCK + 64, 0)], late=[*quiet, *(late or [])], after=off, cycles=cycles)
    return [packets(o[k, AT:AT + SIZE]).get(CORE_PACKET, np.zeros(0, np.uint8)) for k in range(n)]


def words(raw: np.ndarray) -> list[int]:
    """The trace's words up to the trailing filler."""
    out = np.frombuffer(raw.tobytes(), ">u4").tolist()
    while out and out[-1] == 0xFEFEFEFE:
        out.pop()
    return out


Token = tuple[str, int]


def tokens(raw: np.ndarray) -> Iterator[Token]:
    """("start", pc), ("taken", 0 or 1), ("to", address), ("lc", value), ("restart", 0), ("stop", pc); ("bad frame", word) for what is none of them."""
    last: list[Token] = []
    for x in words(raw):
        top = x >> 24
        if x == 0xFEFEFEFE:
            continue
        if top == 0xF2:
            yield "start", x & 0xFFFFFF
        elif top == 0xDC:
            yield "stop", x & 0xFFFFFF
        elif top == 0xFF:
            yield "restart", 0
        elif top >> 4 == 0xE:
            yield from last * (top & 15)
        elif top >> 2 == 0b110110:
            yield from last * (x >> 16 & 0x3FF)
        elif top >> 6 == 1:
            last = [("lc", x & 0x3FFFFFFF)]
            yield from last
        else:
            last, k = [], 28
            while k >= 0:
                f = x >> k & 15
                if f < 2:
                    last.append(("taken", f))
                elif f >> 2 == 2 and k >= 12:
                    k -= 12
                    last.append(("to", x >> k & 0x3FFF))
                elif f != 2:
                    last.append(("bad frame", x))
                k -= 4
            yield from last


def follow(pm: bytes, toks: Iterable[Token], *, until: int | None = None, limit: int = 1 << 16) -> tuple[list[int], str]:
    """(the addresses of the bundles in order, why it ends): the program ``pm`` from address 0 with what its trace says, to the bundle at ``until``."""
    todo = list(toks)
    if not todo or todo[0][0] != "start":
        return [], "no start frame"
    todo = todo[1:]
    if todo and todo[-1][0] == "stop":
        todo.pop()
    seq, path, pointers, at = Sequencer(pm), [], {}, 0

    def take(kind: str) -> int | None:
        nonlocal at
        if at == len(todo) or todo[at][0] != kind:
            return None
        at += 1
        return todo[at - 1][1]

    def stopped(need: str) -> str:
        return f"the trace ends at {need}" if at == len(todo) else f"bundle {len(path)} needs {need}, the trace has {todo[at][0]} {todo[at][1]:#x}"
    while len(path) < limit:
        pc, code = seq.issue()
        if pc == until:
            return path, "complete"
        path.append(pc)
        (_, _, ins), = isa.decode(code, count=1)
        for i in ins:
            if i is None:
                return path, "no instruction"
            dst = str(i.ops.get("dst"))
            if dst in ("lc", "ls", "le", "lr"):
                if "i" in i.ops:
                    seq.write(dst, int(i.ops["i"]))
                elif dst == "lc":
                    if (v := take("lc")) is None:
                        return path, stopped("a value of lc")
                    seq.write(dst, v)
                elif dst != "lr":
                    return path, f"{dst} from a register: the trace does not tell it"
            elif i.name == "MOVXM":
                pointers[dst] = int(i.ops["i"])
            if i.name == "DONE":
                return path, "done"
            if i.name in CONDITIONAL:
                v = take("taken")
                if v is None:
                    return path, stopped("a branch")
                if v:  # (a taken jnzd shows no target: its pointer comes from the code)
                    seq.jump(pointers[str(i.ops["a"])] if i.name == "JNZD" else int(i.ops["i"]))
            elif i.name in TAKEN_JUMPS:
                to = int(i.ops["i"]) if i.name not in (*REGISTER_JUMPS, "RET") else take("to")
                if to is None:
                    return path, stopped("a jump's target")
                seq.jump(to, link=i.name.startswith("JL_"))
        seq.retire()
    return path, "limit"


# --- programs whose trace is known --------------------------------------------------------------------------------------------------


class Body:
    """A program with branches that are known, and the tokens that its trace has to hold."""

    def __init__(self) -> None:
        self.c = Code(0)
        self.c.add(movxm("lc", 0), movxm("le", 0xFFFFF), movxm("ls", 0), movxm("p4", DM), *[NOP] * 8)
        self.want: list[Token] = []

    def _window(self, gap: int = 0x40) -> int:
        return (self.c.pc + gap + 15) & ~15

    def _pad(self, to: int) -> None:
        self.c.add(NOP * ((to - self.c.pc) // 2))

    def jump(self) -> None:
        t = self._window()
        self.c.add(b(I("J_lng", i=t)), *[NOP] * 5)
        self.c.at(t)

    def branch(self, taken: bool, op: str = "JNZ", gap: int = 0x20) -> None:
        self.c.add(movxm("r0", int(taken == (op == "JNZ"))), *[NOP] * 3)
        t = self._window(gap)
        self.c.add(b(I(op, s0="r0", i=t)), *[NOP] * 5)
        if taken:
            self.c.at(t)
        else:
            self._pad(t)
        self.want.append(("taken", int(taken)))

    def indirect(self) -> None:
        t = self._window(0x60)
        self.c.add(movxm("p0", t), *[NOP] * 6, b(I("J_alumv_or", a="p0")), *[NOP] * 5)
        self.c.at(t)
        self.want.append(("to", t))

    def call(self, *, indirect: bool) -> None:
        """jl (or jl p) to a subroutine that returns, then a j over it."""
        t = self._window(0x80)
        self.c.add(movxm("p0", t), *[NOP] * 6, b(I("JL_alumv_or", a="p0") if indirect else I("JL_lng", i=t)), *[NOP] * 5)
        back = self.c.pc
        end = t + 0x40
        self.c.add(*[NOP] * 4, b(I("J_lng", i=end)), *[NOP] * 5)
        self.c.at(t)
        self.c.add(*[NOP] * 3, b(I("RET")), *[NOP] * 5)
        self.c.at(end)
        self.want += [("to", t)] * indirect + [("to", back)]

    def loop(self, n: int, *, windows: int = 8, register: str = "") -> None:
        """A zero-overhead loop of n passes; register: lc gets n from a register, by "mov" or by "add"."""
        s = self._window(80)
        e = s + 16 * windows
        value = [movxm("r8", n), *[NOP] * 2]
        if register:
            value.append(b(I("MOV_alu_mv_mv_mv_scl", dst="lc", src="r8") if register == "mov" else I("ADD_NC_mv_add_ri", dst="lc", s0="r8", imm=0)))
            self.want.append(("lc", n))
        else:
            value = [movxm("lc", n)]
        self.c.add(*value, movxm("ls", s), movxm("le", e), *[NOP] * 2)
        self._pad(s)
        self.c.add(*[NOP] * (8 * windows))
        self.c.at(e)
        self.c.add(b(I("ADD_add_r_ri", d0="r9", s0="r9", imm=0)), *[NOP] * 6, movxm("lc", 0), movxm("le", 0xFFFFF), *[NOP] * 4)

    def jnzd(self, n: int) -> None:
        """A loop of jnzd with n taken branches."""
        head = (self.c.pc + 64 + 15) & ~15
        self.c.add(movxm("r7", n), movxm("p0", head), *[NOP] * 4)
        self._pad(head)
        self.c.add(*[NOP] * 7, b(I("JNZD", d0="r7", s0="r7", a="p0")), *[NOP] * 9)
        self.want += [("taken", 1)] * n + [("taken", 0)]

    def build(self, flush: int = 8) -> bytes:
        """With ``flush`` branches that are not taken (they push the last word out), a jump to END, where the trace stops, and done."""
        for _ in range(flush):
            self.branch(False, gap=0x10)
        self.c.add(b(I("J_lng", i=END)), *[NOP] * 5)
        self.c.at(END)
        self.c.add(*[NOP] * 12, b(I("DONE")), *[NOP] * 8)
        self.c.at((self.c.pc + 15) & ~15)
        self.c.add(b(I("J_lng", i=self.c.pc)), *[NOP] * 5)
        return self.c.build()


def body(*pieces: Callable[[Body], None], flush: int = 8) -> tuple[bytes, list[Token]]:
    """(program, the tokens of its trace without the flushing branches)."""
    x = Body()
    for p in pieces:
        p(x)
    want = list(x.want)
    return x.build(flush), want


def check_tokens(r: Report, rig: Rig, cases: dict[str, tuple[bytes, list[Token]]]) -> dict[str, np.ndarray]:
    """Each program's trace: start at 0, its tokens, at most the flushing branches, stop at the bundle behind the end."""
    names = list(cases)
    raws = []
    for at in range(0, len(names), 32):
        some = [cases[n][0] for n in names[at:at + 32]]
        raws += capture(rig, some, ends=[END] * len(some))
    bad = []
    for name, raw in zip(names, raws, strict=True):
        got, want = list(tokens(raw)), cases[name][1]
        inner = got[1:-1]
        rest = inner[len(want):]
        if got[:1] != [("start", 0)] or got[-1:] != [("stop", END + 2)] or inner[:len(want)] != want or rest != [("taken", 0)] * len(rest) or len(rest) > 8:
            bad.append(f"{name}: trace {got[:12]}{' ...' if len(got) > 12 else ''}, expected the start, {want[:12]}, the flushing branches, the stop")
    r.count("traces: frames", len(names), len(bad), bad)
    return dict(zip(names, raws, strict=True))


@part
def branches(r: Report) -> None:
    """jz, jnz and jnzd leave one frame of 4 bits each, taken or not; j and jl with an immediate leave nothing; a word that repeats is one repeat frame."""
    pattern = [True, False, True, False, False, True, True, True]
    cases = {"one jump": body(Body.jump), "three jumps": body(Body.jump, Body.jump, Body.jump),
             "jl and ret: only the return's target": body(lambda x: x.call(indirect=False)),
             "jnz taken": body(lambda x: x.branch(True)), "jnz not taken": body(lambda x: x.branch(False)),
             "jz taken, jz not taken": body(lambda x: x.branch(True, "JZ"), lambda x: x.branch(False, "JZ")),
             "eight branches, taken and not": body(*[lambda x, t=t: x.branch(t) for t in pattern]),
             "40 taken branches": body(*[lambda x: x.branch(True)] * 40),
             "160 taken branches": body(*[lambda x: x.branch(True, gap=0x10)] * 160),
             "jnzd, 1 taken": body(lambda x: x.jnzd(1)), "jnzd, 2 taken": body(lambda x: x.jnzd(2)), "jnzd, 5 taken": body(lambda x: x.jnzd(5))}
    with Rig() as rig:
        raws = check_tokens(r, rig, cases)
    for name, most in (("40 taken branches", 4), ("160 taken branches", 5)):
        x = words(raws[name])
        repeats = [w for w in x if w >> 28 == 0xE or w >> 26 == 0b110110]
        r.equal(f"{name}: a repeat frame stands for the words that repeat", (len(repeats) > 0, len(x) <= most + 2), (True, True))
    r.equal("40 taken branches: the word, the repeat frame with 4 bits", words(raws["40 taken branches"])[1:3], [0x11111111, 0xE4FEFEFE])
    r.equal("160 taken branches: the word, the repeat frame with 10 bits", words(raws["160 taken branches"])[1:3], [0x11111111, 0xD813FEFE])


@part
def targets(r: Report) -> None:
    """j p, jl p and ret leave their target (14 bits); a frame that does not fit into the rest of the word goes into the next, filler frames before it."""
    taken = lambda x: x.branch(True)
    not_taken = lambda x: x.branch(False)
    cases = {"j p": body(Body.indirect), "three j p": body(Body.indirect, Body.indirect, Body.indirect), "jl, ret": body(lambda x: x.call(indirect=False)),
             "jl p, ret": body(lambda x: x.call(indirect=True)), "branches and j p": body(taken, Body.indirect, not_taken, Body.indirect),
             "3 taken, jl, ret": body(taken, taken, taken, lambda x: x.call(indirect=False)),
             "5 taken, jl p, ret": body(*[taken] * 5, lambda x: x.call(indirect=True)), "7 taken, j p": body(*[taken] * 7, Body.indirect)}
    with Rig() as rig:
        raws = check_tokens(r, rig, cases)
    r.equal("7 taken branches before a target: seven frames and one of filler (0010)", words(raws["7 taken, j p"])[1], 0x11111112)


@part
def loop_counts(r: Report) -> None:
    """A zero-overhead loop leaves nothing, except the value that lc gets from a register: a frame of 32 bits."""
    taken = lambda x: x.branch(True)
    cases = {f"lc {n} from an immediate": body(lambda x, n=n: x.loop(n)) for n in (1, 2, 3, 10)}
    cases |= {f"lc {n} from an immediate, one window": body(lambda x, n=n: x.loop(n, windows=1)) for n in (100, 1000)}
    cases |= {f"lc {n} from a register": body(lambda x, n=n: x.loop(n, windows=1, register="mov")) for n in (1, 2, 5, 10, 100, 0x123)}
    cases |= {"lc from an add": body(lambda x: x.loop(9, windows=1, register="add")),
              "two loops": body(lambda x: x.loop(5), lambda x: x.loop(7)),
              "two loops from registers": body(lambda x: x.loop(5, register="mov"), lambda x: x.loop(7, register="mov")),
              "a loop between branches": body(taken, lambda x: x.loop(5), taken),
              "a loop from a register between branches": body(taken, lambda x: x.loop(5, register="mov"), taken)}
    with Rig() as rig:
        check_tokens(r, rig, cases)


@part
def last_word(r: Report) -> None:
    """A word goes out when it is full: at a stop the frames of the last, partial word are lost, and eight branches before it push it out."""
    taken = lambda x: x.branch(True)
    cases = {"3 branches": body(*[taken] * 3, flush=0), "8 branches": body(*[taken] * 8, flush=0),
             "a target and 3 branches": body(Body.indirect, *[taken] * 3, flush=0),
             "3 branches and 5 behind them": body(*[taken] * 3, flush=5)}
    with Rig() as rig:
        out = capture(rig, [p for p, _ in cases.values()], ends=[END] * len(cases))
    got = {name: list(tokens(raw))[1:-1] for name, raw in zip(cases, out, strict=True)}
    r.equal("3 branches", got["3 branches"], [])
    r.equal("8 branches", got["8 branches"], [("taken", 1)] * 8)
    r.equal("a target and 3 branches", got["a target and 3 branches"], [])
    r.equal("3 branches and 5 behind them", got["3 branches and 5 behind them"], [("taken", 1)] * 3 + [("taken", 0)] * 5)


@part
def unstopped(r: Report) -> None:
    """A trace whose stop event never comes keeps its last packet in the unit: the next run's trace begins with it."""
    never, _ = body(*[lambda x: x.branch(True)] * 11, flush=0)
    after, _ = body(*[lambda x: x.branch(False)] * 9, flush=0)
    old, own = [("start", 0), *[("taken", 1)] * 8], [*[("taken", 0)] * 8, ("stop", END + 2)]
    with Rig() as rig:
        # (a frame FF goes in front of the new words if the run before the unstopped one left its start event on through its reset; without that it is rare)
        for what, left_on in (("after a clean run", False), ("after a run whose start event stayed on", True)):
            capture(rig, [after], ends=[END], start_left_on=left_on)
            first = capture(rig, [never], ends=[0x3FF0])[0]  # (a PC event that no bundle raises)
            second = capture(rig, [after], ends=[END])[0]
            third = capture(rig, [after], ends=[END])[0]
            r.equal(f"{what}: the run without a stop event: trace words written", len(words(first)), 0)
            got = [t for t in tokens(second) if left_on or t[0] != "restart"]
            r.equal(f"{what}: the next run: the old start and word, then its own", got, [*old, *[("restart", 0)] * left_on, *own])
            r.equal(f"{what}: the run after that", list(tokens(third)), [("start", 0), *own])


@part
def size(r: Report) -> None:
    """Straight code of 800 bundles leaves a start and a stop frame; a packet is 32 bytes for 7 words, and a branch that is its own word costs 4 bits."""
    x = Body()
    x.c.add(*[NOP] * 800)
    straight = x.build(flush=0)
    pattern = r.rng("pattern").integers(0, 2, 96).astype(bool)
    while len({tuple(pattern[k:k + 8]) for k in range(0, 96, 8)}) < 12:  # (no word repeats)
        pattern = r.rng("pattern", int(pattern.sum())).integers(0, 2, 96).astype(bool)
    many, want = body(*[lambda x, t=bool(t): x.branch(t, gap=0x10) for t in pattern], flush=0)
    with Rig() as rig:
        out = capture(rig, [straight, many], ends=[END, END])
    r.equal("800 bundles: the words", words(out[0]), [0xF2000000, 0xDC000000 | END + 2])
    r.equal("800 bundles: one packet of 7 words", len(out[0]), 28)
    r.equal("96 branches: tokens", list(tokens(out[1]))[1:-1], want)
    r.equal("96 branches: words (start, 12 of branches, stop) in two packets", (len(words(out[1])), len(out[1])), (14, 56))


# --- paths of random programs ------------------------------------------------------------------------------------------------------


def make_programs(job: tuple[int, int, int]) -> list[tuple[bytes, list[int]]]:
    """(seed, batch, number) -> random programs of jumps and loops with the addresses of their bundles in order, as the simulator runs them."""
    seed, k, n = job
    rng = np.random.default_rng([seed, k])
    out = []
    while len(out) < n:
        code = generate(rng, compiled=bool(len(out) % 2), traced=True)
        if (sim := simulate(code)) is not None:
            out.append((code, sim["path"]))
    return out


@part
def paths(r: Report) -> None:
    """The address of every bundle that ran, delay slots and hardware loops included, is rebuilt from the execution trace and the code."""
    total = r.pick(960, 64)
    made = [x for batch in spread(make_programs, [(r.seed, k, total // 16) for k in range(16)]) for x in batch]
    out = []
    with Rig() as rig:
        for at in range(0, total, 32):
            out += capture(rig, [p for p, _ in made[at:at + 32]], ends=[EXIT] * len(made[at:at + 32]))
    bad, bundles, taken = [], 0, 0
    for k, ((code, path), raw) in enumerate(zip(made, out, strict=True)):
        got, why = follow(code, tokens(raw), until=EXIT)
        need = len(path) - 9 * 6  # (the eight branches in front of the end and the jump behind them: all before those has to be there)
        bundles += len(got)
        taken += sum(t[0] == "to" for t in tokens(raw))
        if got != path[:len(got)] or len(got) < need:
            j = next((j for j, (a, c) in enumerate(zip(got, path, strict=False)) if a != c), min(len(got), len(path)))
            bad.append(f"program {k}: {len(got)} of {len(path)} bundles ({why}); they differ from bundle {j}: {[hex(a) for a in got[j:j + 3]]}, "
                       f"expected {[hex(a) for a in path[j:j + 3]]}")
    r.count("programs: the path of the trace is the simulator's", total, len(bad), bad)
    r.note(f"{bundles} bundles rebuilt, {taken} indirect targets, program body from {BODY:#x}")


# --- modes 1 and 3 ----------------------------------------------------------------------------------------------------------------


@part
def program_counter_modes(r: Report) -> None:
    """Trace mode 1 gives a program counter with each event (that of the bundle 4 cycles later); mode 3 adds the start and stop frames of mode 2."""
    store = b(I("ST_dms_sts_idx_imm", src="r1", ptr="p4", imm=0))
    load = b(I("LDA_dms_lda_idx_imm", dst="r2", ptr="p4", imm=0))
    pieces = [NOP] * 20 + [store] * 4 + [NOP] * 3 + [load] * 2 + [NOP] * 30
    x = Body()
    starts = []
    for p in pieces:
        starts.append(x.c.pc)
        x.c.add(p)
    program = x.build(flush=0)
    slots = (C["INSTR_STORE"], C["INSTR_LOAD"])
    want = [(1 << (p is load), starts[k + 4]) for k, p in enumerate(pieces) if p is store or p is load]
    for mode, start, stop in ((1, 0xF1, 0x17), (3, 0xF2, END + 2)):
        with Rig() as rig:
            raw = capture(rig, [program], ends=[END], mode=mode, slots=slots)[0]
        x_ = words(raw)
        frames = [(w >> 18 & 0xFF, w & 0xFFFF) for w in x_ if w >> 24 == 0xC4]
        r.equal(f"mode {mode}: (slots, program counter) of the events", frames, want)
        r.equal(f"mode {mode}: the first byte (F1: a timer, F2: a program counter)", x_[0] >> 24, start)
        if mode == 3:
            r.equal("mode 3: the start and stop words", (x_[0], x_[-1]), (0xF2000000, 0xDC000000 | stop))
        else:
            r.equal("mode 1: a stop frame ends it", x_[-1] >> 24, 0xDC)


# --- a core that hangs -------------------------------------------------------------------------------------------------------------

AHEAD = 6  # the program counter of a core that waits at an acq is that of the sixth bundle after it


def victim() -> tuple[bytes, int, int]:
    """A loop over the words at DM that goes to an acq of a lock that nobody releases when it reads a 7.

    Returns the program, the loop's head and the program counter of a core that hangs at the acq."""
    c = Code(0)
    c.add(movxm("lc", 0), movxm("le", 0xFFFFF), movxm("ls", 0), movxm("p1", DM), movxm("r5", 7), *[NOP] * 8)
    c.at((c.pc + 15) & ~15)
    head = c.pc
    lock = head + 16 * 12  # (the wait, far behind the loop)
    c.add(b(I("LDA_dms_lda_pstm_nrm_imm", dst="r1", ptr="p1", imm=4)), *[NOP] * 8, b(I("EQ", d0="r2", s0="r1", s1="r5")), *[NOP] * 2)
    c.add(b(I("JNZ", s0="r2", i=lock)), *[NOP] * 5, NOP)
    c.add(b(I("JNZ", s0="r1", i=head)), *[NOP] * 5, b(I("J_lng", i=head)), *[NOP] * 5)
    c.at(lock)
    c.add(movxm("r11", -1), *[NOP] * 3)
    after = [b(I("ACQ_mLockId_imm", id=52, s1="r11")), movxm("r9", 0x600D), NOP, b(I("ST_dms_sts_pstm_nrm_imm", src="r9", ptr="p1", imm=4)), *[NOP] * 8]
    at = [c.add(x) for x in after]
    c.add(*[NOP] * 2000, b(I("DONE")))
    return c.build(), head, at[AHEAD]


@part
def hung_core(r: Report) -> None:
    """One register write ends the trace of a core that hangs at a lock: the path up to the wait (but the last partial word), and the program counter."""
    # (the core has run three bundles behind the acq, its program counter is that of the sixth)
    program, head, stands = victim()
    n = r.pick(32, 8)
    rng = r.rng("data")
    where = rng.integers(1, 40, n)
    data = np.zeros((n, 240), np.uint8)
    values = []
    for k in range(n):
        x = rng.integers(0, 3, 60).astype(np.uint32)
        x[where[k]] = 7
        data[k].view(np.uint32)[:] = x
        values.append(x[:where[k] + 1])
    with Rig() as rig:
        out = capture(rig, [program] * n, data=data, stop=STOP_EVENT, late=[(-1, 0x34008, STOP_EVENT)], cycles=1 << 14)
        rig.run([(b(I("DONE")) + NOP * 14)[:32]] * n, None, out_len=64, setup=[(-1, CORE_LOCK + 64, 63)])  # (the waiting requests are served)
    stops, bad_branches, bad_paths = [], [], []
    for k, raw in enumerate(out):
        got = list(tokens(raw))
        stops.append(next((v for t, v in got if t == "stop"), -1))
        taken = [v for t, v in got if t == "taken"]
        want = [int(v) for y in values[k] for v in ([1] if y == 7 else [0, y != 0])]
        if taken != want[:len(want) // 8 * 8]:  # (whole words of eight)
            bad_branches.append(f"core {k}: {len(taken)} branches {taken[-10:]}, the data says {len(want)}: {want[-10:]}")
        path, why = follow(program, iter(got))
        if "the trace ends at" not in why or path.count(head) != len(taken) // 2 + 1:  # (two branches a pass)
            bad_paths.append(f"core {k}: {len(path)} bundles with {path.count(head)} passes ({why}), {len(taken)} branches in the trace")
    r.arrays("the program counter of the stop frame: the sixth bundle after the acq", np.array(stops), np.full(n, stands))
    r.count("branches in the trace are those that the data says, all but those of the last, partial word", n, len(bad_branches), bad_branches)
    r.count("the path up to the last branch follows from the trace", n, len(bad_paths), bad_paths)
