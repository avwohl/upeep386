"""Check local rewrites in assembly that contains many functions."""

import pytest

from upeep386.peephole import PeepholeOptimizer, _classify


def parse(text):
    return [_classify(line) for line in text.splitlines()]


def render(lines):
    return "\n".join(line.raw for line in lines)


PAIR = """    push    dword [eax + ecx*4]
    mov     eax, [ebp + 12]
    mov     eax, [eax + ecx*4]
    pop     ecx
    imul    eax, ecx
"""


def test_one_register_scan_per_independent_function(monkeypatch):
    """Count register checks so this test works on hosts of different speeds."""
    count = 64
    text = "".join(f"_f{i}:\n{PAIR}    ret\n" for i in range(count))
    lines = parse(text)
    opt = PeepholeOptimizer()
    referenced = opt._families_referenced
    calls = 0

    def track(operands):
        nonlocal calls
        calls += 1
        return referenced(operands)

    monkeypatch.setattr(PeepholeOptimizer, "_families_referenced", staticmethod(track))
    result = opt._pass_push_pop_to_free_reg(lines)
    assert render(result).count("imul    eax, edx") == count
    assert calls <= len(lines)
    assert render(lines) == text.rstrip()


def test_recheck_registers_after_a_rewrite():
    """Keep local labels in scope and account for the new use of EDX."""
    text = f"_f:\n{PAIR}    mov     ecx, 2\n.again:\n{PAIR}    ret\n"
    opt = PeepholeOptimizer()
    result = render(opt._pass_push_pop_to_free_reg(parse(text)))
    assert "imul    eax, edx" in result
    assert "imul    eax, esi" in result
    assert ".again:" in result


def test_jump_to_another_global_label_keeps_a_live_register():
    text = f"_f:\n{PAIR}    jmp     _next\n_next:\n    add     eax, ecx\n    ret"
    opt = PeepholeOptimizer()
    assert render(opt._pass_push_pop_to_free_reg(parse(text))) == text


def test_only_remove_blanks_and_comments_between_pop_and_consumer():
    pair = PAIR.replace("    imul", "\n    ; drop\n    imul")
    text = f"_f:\n\n    ; keep\n{pair}\n    ret"
    opt = PeepholeOptimizer()
    result = render(opt._pass_push_pop_to_free_reg(parse(text)))
    assert result.startswith("_f:\n\n    ; keep\n")
    assert "drop" not in result
    assert "imul    eax, edx\n\n    ret" in result


def test_keep_the_address_information_for_the_next_function(monkeypatch):
    """A removed MOV must not move an address check to another function."""
    loads = """    mov     ecx, [ebp + 8]
    mov     ecx, [ecx]
    mov     [edx], ecx
    mov     eax, [ebp + 8]
    mov     eax, [eax + 4]
    ret
"""
    last = f"_last:\n    lea     edx, [ebp + 8]\n{loads}"
    text = "".join(f"_f{i}:\n{loads}" for i in range(8)) + last
    opt = PeepholeOptimizer()
    addresses = opt._compute_addr_taken_per_line
    scans = []

    def track(lines):
        scans.append(len(lines))
        return addresses(lines)

    monkeypatch.setattr(opt, "_compute_addr_taken_per_line", track)
    lines = parse(text)
    result = render(opt._pass_dup_load_with_intermediate(lines))
    assert opt.stats["dup_load_with_intermediate"] == 8
    assert result.endswith(last.rstrip())
    assert scans == [len(lines)]


@pytest.mark.parametrize("reverse", [False, True])
def test_skip_labels_are_unique_across_functions(reverse):
    first, second, branch = "xor     eax, eax", "mov     eax, 1", "jz"
    opt = PeepholeOptimizer()
    combine = opt._pass_bool_materialize_collapse
    if reverse:
        first, second, branch = second, first, "jnz"
        combine = opt._pass_bool_materialize_collapse_form_b
    body = f"""    cmp     eax, 1
    jne     .other
    {first}
    jmp     .end
.other:
    {second}
.end:
    test    eax, eax
    {branch}      .target
    xor     eax, eax
    ret
.target:
    ret
"""
    text = f"_a:\n{body}_b:\n{body}_c:\n.bm_skip_0:\n    jmp     .bm_skip_1\n"
    result = render(combine(parse(text)))
    assert opt.stats["bool_materialize_collapse"] == 2
    assert result.count(".bm_skip_2:") == result.count(".bm_skip_3:") == 1
    assert result.count("jne     .bm_skip_2") == result.count("jne     .bm_skip_3") == 1
