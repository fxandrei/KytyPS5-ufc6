# UFC 6 PPSA23566 01.005.000: gameplay step = real elapsed time, at any frame rate.
#
# The frame sync (0x900035100, mode 2) writes timing[0] = nominal frame budget * time scale, where the
# nominal budget timing[8] is 1/60 s. The gameplay layer advances by timing[0] per rendered frame, so the
# game runs at (frames per second / 60) of real speed: too slow below 60 FPS and too fast above it.
# This cave replaces timing[0] by timing[0] * elapsed / timing[8], with elapsed = timing[0x10] (time since
# the previous sync completed) capped at 100 ms. It applies in both directions: frames longer than the
# budget advance more, frames shorter than the budget advance less. A pause or slow-motion factor that is
# already in timing[0] is kept, because timing[0] is multiplied and not replaced.
# Unchanged cases: budget <= 0 or elapsed <= 0.
#
# The first two displaced instructions remain at the hook. Clobbers only caller-saved RAX, RCX, RDX and
# flags, all dead before the original epilogue at return_to_game. R14 = output timing pointer; RBX / R15 =
# the frame-sync object and the current timestamp.
.intel_syntax noprefix

.section .hook,"ax",@progbits
.global ufc6_timing_hook
ufc6_timing_hook:
    mov rax, r15
    sub rax, r12
    jmp ufc6_timing_cave
    nop
    nop
    nop

.section .cave,"ax",@progbits
.global ufc6_timing_cave
ufc6_timing_cave:
    mov qword ptr [r14 + 0x18], rax
    mov qword ptr [rbx + 0x38], r15

    mov rax, qword ptr [r14 + 0x10]
    test rax, rax
    jle timing_done
    cmp rax, 100000000
    jle elapsed_capped
    mov eax, 100000000
elapsed_capped:
    mov rcx, qword ptr [r14 + 0x08]
    test rcx, rcx
    jle timing_done

    # Signed 128-bit product, then signed divide: no 64-bit overflow, and the sign of a negative or zero
    # timing[0] is kept.
    imul qword ptr [r14]
    idiv rcx
    mov qword ptr [r14], rax
timing_done:
    jmp return_to_game

.section .note.GNU-stack,"",@progbits
