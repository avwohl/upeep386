# upeep386 — i386 NASM optimizer toolkit

Language-agnostic NASM-text optimizer for compilers targeting the
**Intel 386 (x86-32) processor**. Three composable passes:

* **peephole** — pattern-based instruction rewriting for 32-bit NASM
  (binop_collapse, setcc_jcc_collapse, mov_zero_to_xor, …).
* **asm_dce** — call/reference-graph dead-code elimination,
  walking reachability from `_start` / `_main` over the call
  graph of top-level functions and data labels.
* **libc_split** — parser for a monolithic libc.asm with per-
  function dep tracking, so a host compiler can include only the
  transitive closure of routines the user code references.

Sibling to [upeepz80](https://github.com/avwohl/upeepz80) (Z80
peephole) and [upeep80](https://github.com/avwohl/upeep80) (8080
peephole); same split pattern — once the optimizer's pattern set
crystallized inside a host compiler, it became a standalone package
shared across compilers for the same target.

## Origin

Extracted from [uc386](https://github.com/avwohl/uc386) (the C23 →
i386/DOS compiler) for shared use by
[ucpp386](https://github.com/avwohl/ucpp386) (the C++ sibling).
Both compilers use the same NASM conventions.

## Install

Use Python 3.10 or later for upeep386. Use Python 3.11 or later
when working with uc386.

```sh
python -m pip install upeep386
```

To test the current checkout, run these commands from its root.

```sh
python -m pip install -e ".[dev]"
python -m pytest tests
```

## Quick start

	from upeep386 import optimize, dce, parse_libc

	asm = compiler.emit(...)
	asm = optimize(asm)          # apply peephole patterns
	asm = dce(asm)               # drop unreachable functions / labels
	# parse_libc(libc_asm) lets the host include only the libc
	# routines the user actually references.

## Selected patterns

`optimize` runs at most ten passes. It stops after a pass leaves the
line count unchanged.

- When folding address calculations into loads, stores and pushes,
  the optimizer wraps the displacement to 32 bits and writes a signed
  offset. For example, adding `0xfffffffc` to `ebx` gives `[ebx - 4]`.
  This keeps the 386 address and avoids NASM overflow warnings.
- `dead_after_terminator` — drop instructions between unconditional
  `jmp`/`ret` and the next label/directive.
- `jmp_to_next_label` — drop `jmp X` immediately followed by `X:`.
- `binop_collapse` — replace 4-line stack-machine right-operand
  transfer with a single `mov ecx, src`.
- `store_collapse` — drop push/pop pair around a store when src is
  a single-instruction load.
- `leave_collapse` — `mov esp, ebp; pop ebp` → `leave`.
- `imm_store_collapse` — `mov eax, IMM; mov [addr], eax; mov eax, X`
  → `mov dword [addr], IMM; mov eax, X`.
- `setcc_jcc_collapse` — drop the `setCC al; movzx eax, al; test
  eax, eax; jz/jnz` boolean-then-branch sequence into a single
  conditional jump.
- `push_immediate` — `mov eax, IMM; push eax` → `push IMM` when the
  next instruction overwrites EAX.
- `ecx_binop_collapse` — `mov ecx, src; OP eax, ecx` → `OP eax, src`.
- `mov_zero_to_xor` — `mov reg, 0` → `xor reg, reg` (when flag-safe).
- `store_load_collapse` — drop the redundant load after a store of
  the same register to the same address.

See [the optimizer](https://github.com/avwohl/upeep386/blob/main/upeep386/peephole.py)
for the pass order and the conditions for each rewrite.

## Input contract

Input is exactly what uc386 / ucpp386 emit. The optimizer assumes:

- Section directives at column 0: `section .text` / `section .data`
  / `section .bss`.
- Top-level labels at column 0: `_name:` (multi-underscore prefixes
  allowed for `__start`, `___builtin_*`).
- Local labels inside functions: `.local:`.
- The cdecl calling convention with `EBP` as the frame pointer.
  Integer results use `EAX` or `EDX:EAX` for 64-bit values.
- No macro expansion required at this layer — input is post-
  preprocessor literal NASM.

## License

GPL-3.0-or-later. See [LICENSE](https://github.com/avwohl/upeep386/blob/main/LICENSE).
