// KYTY_GUEST_READ_EXACT: the load decoder of the exact guest read (loader/guestLoadDecoder.h).
//
// Part 1 decodes real encodings: the faulting instructions of the UFC 6 evidence table
// (handoff 2026-12-23, impl-exact-read/EVIDENCE.txt) and adversarial ones that must be refused.
// Part 2 (Windows) runs every accepted form twice on the processor, once on readable memory and
// once on a no-access page where a vectored handler completes the load through the decoder and
// the saved context, and compares every general and vector register afterwards, with dirty and
// with clean upper vector halves.
#include "loader/guestLoadDecoder.h"

#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace {

using namespace Loader::GuestLoad;

int g_failures = 0;
int g_checks   = 0;

void Check(bool ok, const std::string& name, const char* what) {
	g_checks++;
	if (!ok) {
		g_failures++;
		std::printf("FAIL %-44s %s\n", name.c_str(), what);
	}
}

enum : uint8_t { RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15 };

// Distinct register values, each a multiple of 1 MiB (so every aligned form is aligned).
constexpr uint64_t G(uint8_t index) {
	return 0x0000'7000'0000'0000ull + (uint64_t {index} + 1) * 0x10'0000ull;
}

constexpr uint64_t RIP = 0x9'2005'2864ull;

struct DecodeCase {
	const char*          name;
	std::vector<uint8_t> code;
	Refusal              refusal;
	// Expected when accepted.
	Target   target    = Target::Gpr;
	uint8_t  reg       = 0;
	uint8_t  width     = 0;
	uint8_t  dest_bits = 0;
	bool     sign      = false;
	uint64_t address   = 0;
	// Target::Flags (CMP, TEST).
	bool     memory_first      = false;
	bool     logical           = false;
	bool     immediate_operand = false;
	uint64_t immediate         = 0; // In the low `width` bytes.
};

DecodeCase Gpr(const char* name, std::vector<uint8_t> code, uint8_t reg, uint8_t width,
               uint8_t dest_bits, uint64_t address, bool sign = false) {
	return {name, std::move(code), Refusal::None, Target::Gpr, reg, width, dest_bits, sign, address};
}

DecodeCase Vec(const char* name, std::vector<uint8_t> code, Target target, uint8_t reg,
               uint8_t width, uint64_t address) {
	return {name, std::move(code), Refusal::None, target, reg, width, 0, false, address};
}

DecodeCase No(const char* name, std::vector<uint8_t> code, Refusal refusal) {
	return {name, std::move(code), refusal};
}

// CMP or TEST of memory with a register.
DecodeCase FlagsReg(const char* name, std::vector<uint8_t> code, uint8_t reg, uint8_t width,
                    uint64_t address, bool memory_first, bool logical = false) {
	return {name,  std::move(code), Refusal::None, Target::Flags, reg,   width,
	        0,     false,           address,       memory_first,  logical, false, 0};
}

// CMP or TEST of memory with an immediate.
DecodeCase FlagsImm(const char* name, std::vector<uint8_t> code, uint8_t width, uint64_t address,
                    uint64_t immediate, bool logical = false) {
	return {name, std::move(code), Refusal::None, Target::Flags, 0,       width,
	        0,    false,           address,       true,          logical, true, immediate};
}

std::vector<DecodeCase> DecodeCases() {
	std::vector<DecodeCase> c;
	// --- The evidence table: guest reads by faulting instruction (rest of the match, prefight).
	c.push_back(Gpr("ev 920052864 mov rsi,[r15+10h]", {0x49, 0x8b, 0x77, 0x10}, RSI, 8, 64, G(R15) + 0x10));
	c.push_back(Gpr("ev 903de3cfa mov r15,[rax+rcx*8]", {0x4c, 0x8b, 0x3c, 0xc8}, R15, 8, 64, G(RAX) + G(RCX) * 8));
	c.push_back(Vec("ev 920087e74 vmovntdqa xmm0,[rbx]", {0xc4, 0xe2, 0x79, 0x2a, 0x03}, Target::XmmVex, 0, 16, G(RBX)));
	c.push_back(Gpr("ev 9200ad706 mov ecx,[rax+0ch]", {0x8b, 0x48, 0x0c}, RCX, 4, 32, G(RAX) + 0x0c));
	c.push_back(Gpr("ev 9200526ad mov rcx,[rcx+10h]", {0x48, 0x8b, 0x49, 0x10}, RCX, 8, 64, G(RCX) + 0x10));
	c.push_back(Vec("ev 9100044a5 vmovdqu xmm0,[rsi]", {0xc5, 0xfa, 0x6f, 0x06}, Target::XmmVex, 0, 16, G(RSI)));
	c.push_back(Vec("ev 903f06da0 vmovq xmm0,[rsi+8]", {0xc5, 0xfa, 0x7e, 0x46, 0x08}, Target::XmmVex, 0, 8, G(RSI) + 8));
	c.push_back(FlagsImm("ev 9021e884e cmp dword [r14],0", {0x41, 0x83, 0x3e, 0x00}, 4, G(R14), 0));
	c.push_back(Gpr("ev 92008e95b mov ecx,[rax+10h]", {0x8b, 0x48, 0x10}, RCX, 4, 32, G(RAX) + 0x10));
	c.push_back(Gpr("ev 903bd5b70 mov ecx,[rax+8]", {0x8b, 0x48, 0x08}, RCX, 4, 32, G(RAX) + 8));
	c.push_back(Gpr("ev 903f07d2c mov eax,[rcx+8]", {0x8b, 0x41, 0x08}, RAX, 4, 32, G(RCX) + 8));
	c.push_back(Gpr("ev 903f078dd mov r15d,[rax+8]", {0x44, 0x8b, 0x78, 0x08}, R15, 4, 32, G(RAX) + 8));
	c.push_back(Gpr("ev 1404247ad mov eax,[r15+4]", {0x41, 0x8b, 0x47, 0x04}, RAX, 4, 32, G(R15) + 4));
	c.push_back(Gpr("ev 92005ab93 mov rdx,[rdx+10h]", {0x48, 0x8b, 0x52, 0x10}, RDX, 8, 64, G(RDX) + 0x10));
	c.push_back(Gpr("ev 9200ad7eb mov eax,[r14+0ch]", {0x41, 0x8b, 0x46, 0x0c}, RAX, 4, 32, G(R14) + 0x0c));
	// --- The command processor's own faulting loads (host code).
	c.push_back(Gpr("cp 1400f291f mov eax,[r14]", {0x41, 0x8b, 0x06}, RAX, 4, 32, G(R14)));
	c.push_back(Gpr("cp 1400f3c3c mov eax,[rbx]", {0x8b, 0x03}, RAX, 4, 32, G(RBX)));
	c.push_back(Gpr("cp 1400f569c mov r14d,[rdi+4]", {0x44, 0x8b, 0x77, 0x04}, R14, 4, 32, G(RDI) + 4));
	c.push_back(Gpr("cp 1400fd334 mov edx,[rsi+r14*4]", {0x42, 0x8b, 0x14, 0xb6}, RDX, 4, 32, G(RSI) + G(R14) * 4));
	c.push_back(No("cp 1400ee1c4 and eax,[rbx+18h]", {0x23, 0x43, 0x18}, Refusal::Mnemonic));
	// --- General-purpose forms.
	c.push_back(Gpr("mov al,[rbx]", {0x8a, 0x03}, RAX, 1, 8, G(RBX)));
	c.push_back(Gpr("mov sil,[rbx]", {0x40, 0x8a, 0x33}, RSI, 1, 8, G(RBX)));
	c.push_back(Gpr("mov r9b,[rbx]", {0x44, 0x8a, 0x0b}, R9, 1, 8, G(RBX)));
	c.push_back(No("mov ah,[rbx]", {0x8a, 0x23}, Refusal::Register));
	c.push_back(No("mov bh,[rbx]", {0x8a, 0x3b}, Refusal::Register));
	c.push_back(No("mov ch,[rbx]", {0x8a, 0x2b}, Refusal::Register));
	c.push_back(No("mov dh,[rbx]", {0x8a, 0x33}, Refusal::Register));
	c.push_back(Gpr("mov ax,[rbx]", {0x66, 0x8b, 0x03}, RAX, 2, 16, G(RBX)));
	c.push_back(Gpr("mov r10w,[rbx]", {0x66, 0x44, 0x8b, 0x13}, R10, 2, 16, G(RBX)));
	c.push_back(Gpr("mov rax,[rsp]", {0x48, 0x8b, 0x04, 0x24}, RAX, 8, 64, G(RSP)));
	c.push_back(Gpr("mov rax,[rbp+0]", {0x48, 0x8b, 0x45, 0x00}, RAX, 8, 64, G(RBP)));
	c.push_back(Gpr("mov rax,[r13+0]", {0x49, 0x8b, 0x45, 0x00}, RAX, 8, 64, G(R13)));
	c.push_back(Gpr("mov rax,[r12]", {0x49, 0x8b, 0x04, 0x24}, RAX, 8, 64, G(R12)));
	c.push_back(Gpr("movzx eax,byte [rbx]", {0x0f, 0xb6, 0x03}, RAX, 1, 32, G(RBX)));
	c.push_back(Gpr("movzx eax,word [rbx]", {0x0f, 0xb7, 0x03}, RAX, 2, 32, G(RBX)));
	c.push_back(Gpr("movzx rax,byte [rbx]", {0x48, 0x0f, 0xb6, 0x03}, RAX, 1, 64, G(RBX)));
	c.push_back(Gpr("movzx rax,word [rbx]", {0x48, 0x0f, 0xb7, 0x03}, RAX, 2, 64, G(RBX)));
	c.push_back(Gpr("movzx ax,byte [rbx]", {0x66, 0x0f, 0xb6, 0x03}, RAX, 1, 16, G(RBX)));
	c.push_back(Gpr("movzx r11d,byte [r12+rax]", {0x45, 0x0f, 0xb6, 0x1c, 0x04}, R11, 1, 32, G(R12) + G(RAX)));
	c.push_back(Gpr("movsx eax,byte [rbx]", {0x0f, 0xbe, 0x03}, RAX, 1, 32, G(RBX), true));
	c.push_back(Gpr("movsx eax,word [rbx]", {0x0f, 0xbf, 0x03}, RAX, 2, 32, G(RBX), true));
	c.push_back(Gpr("movsx rax,byte [rbx]", {0x48, 0x0f, 0xbe, 0x03}, RAX, 1, 64, G(RBX), true));
	c.push_back(Gpr("movsx rax,word [rbx]", {0x48, 0x0f, 0xbf, 0x03}, RAX, 2, 64, G(RBX), true));
	c.push_back(Gpr("movsx ax,byte [rbx]", {0x66, 0x0f, 0xbe, 0x03}, RAX, 1, 16, G(RBX), true));
	c.push_back(Gpr("movsxd rax,dword [rbx]", {0x48, 0x63, 0x03}, RAX, 4, 64, G(RBX), true));
	c.push_back(Gpr("movsxd eax,dword [rbx]", {0x63, 0x03}, RAX, 4, 32, G(RBX), true));
	// Addressing: scaled index, index without base, 32-bit and negative displacements.
	c.push_back(Gpr("mov eax,[rbx+rcx*4]", {0x8b, 0x04, 0x8b}, RAX, 4, 32, G(RBX) + G(RCX) * 4));
	c.push_back(Gpr("mov eax,[rbx+rcx*2+7fh]", {0x8b, 0x44, 0x4b, 0x7f}, RAX, 4, 32, G(RBX) + G(RCX) * 2 + 0x7f));
	c.push_back(Gpr("mov eax,[rcx*4+10h]", {0x8b, 0x04, 0x8d, 0x10, 0x00, 0x00, 0x00}, RAX, 4, 32, G(RCX) * 4 + 0x10));
	c.push_back(Gpr("mov eax,[r13+r15*8+100h]", {0x43, 0x8b, 0x84, 0xfd, 0x00, 0x01, 0x00, 0x00}, RAX, 4, 32, G(R13) + G(R15) * 8 + 0x100));
	c.push_back(Gpr("mov eax,[rbx+100h]", {0x8b, 0x83, 0x00, 0x01, 0x00, 0x00}, RAX, 4, 32, G(RBX) + 0x100));
	c.push_back(Gpr("mov eax,[rbx-8]", {0x8b, 0x43, 0xf8}, RAX, 4, 32, G(RBX) - 8));
	c.push_back(Gpr("mov eax,[rbx-12345678h]", {0x8b, 0x83, 0x88, 0xa9, 0xcb, 0xed}, RAX, 4, 32, G(RBX) - 0x12345678));
	c.push_back(Gpr("mov eax,[abs 12345678h]", {0x8b, 0x04, 0x25, 0x78, 0x56, 0x34, 0x12}, RAX, 4, 32, 0x12345678));
	// RIP-relative: from the end of the instruction.
	c.push_back(Gpr("mov eax,[rip+10h]", {0x8b, 0x05, 0x10, 0x00, 0x00, 0x00}, RAX, 4, 32, RIP + 6 + 0x10));
	c.push_back(Gpr("mov rax,[rip-7]", {0x48, 0x8b, 0x05, 0xf9, 0xff, 0xff, 0xff}, RAX, 8, 64, RIP + 7 - 7));
	c.push_back(Vec("vmovdqu xmm1,[rip+100h]", {0xc5, 0xfa, 0x6f, 0x0d, 0x00, 0x01, 0x00, 0x00}, Target::XmmVex, 1, 16, RIP + 8 + 0x100));
	// --- Vector forms, legacy SSE.
	c.push_back(Vec("movdqu xmm0,[rsi]", {0xf3, 0x0f, 0x6f, 0x06}, Target::Xmm, 0, 16, G(RSI)));
	c.push_back(Vec("movdqa xmm0,[rsi]", {0x66, 0x0f, 0x6f, 0x06}, Target::Xmm, 0, 16, G(RSI)));
	c.push_back(Vec("movups xmm0,[rsi]", {0x0f, 0x10, 0x06}, Target::Xmm, 0, 16, G(RSI)));
	c.push_back(Vec("movaps xmm0,[rsi]", {0x0f, 0x28, 0x06}, Target::Xmm, 0, 16, G(RSI)));
	c.push_back(Vec("movupd xmm0,[rsi]", {0x66, 0x0f, 0x10, 0x06}, Target::Xmm, 0, 16, G(RSI)));
	c.push_back(Vec("movapd xmm0,[rsi]", {0x66, 0x0f, 0x28, 0x06}, Target::Xmm, 0, 16, G(RSI)));
	c.push_back(Vec("lddqu xmm0,[rsi]", {0xf2, 0x0f, 0xf0, 0x06}, Target::Xmm, 0, 16, G(RSI)));
	c.push_back(Vec("movntdqa xmm0,[rbx]", {0x66, 0x0f, 0x38, 0x2a, 0x03}, Target::Xmm, 0, 16, G(RBX)));
	c.push_back(Vec("movq xmm0,[rsi+8]", {0xf3, 0x0f, 0x7e, 0x46, 0x08}, Target::Xmm, 0, 8, G(RSI) + 8));
	c.push_back(Vec("movq xmm0,qword [rsi] (66 REX.W 6E)", {0x66, 0x48, 0x0f, 0x6e, 0x06}, Target::Xmm, 0, 8, G(RSI)));
	c.push_back(Vec("movd xmm0,dword [rsi]", {0x66, 0x0f, 0x6e, 0x06}, Target::Xmm, 0, 4, G(RSI)));
	c.push_back(Vec("movss xmm0,[rsi]", {0xf3, 0x0f, 0x10, 0x06}, Target::Xmm, 0, 4, G(RSI)));
	c.push_back(Vec("movsd xmm0,[rsi]", {0xf2, 0x0f, 0x10, 0x06}, Target::Xmm, 0, 8, G(RSI)));
	c.push_back(Vec("movdqu xmm15,[r15+rax*2]", {0xf3, 0x45, 0x0f, 0x6f, 0x3c, 0x47}, Target::Xmm, 15, 16, G(R15) + G(RAX) * 2));
	// --- Vector forms, VEX.128.
	c.push_back(Vec("vmovdqa xmm0,[rsi]", {0xc5, 0xf9, 0x6f, 0x06}, Target::XmmVex, 0, 16, G(RSI)));
	c.push_back(Vec("vmovups xmm0,[rsi]", {0xc5, 0xf8, 0x10, 0x06}, Target::XmmVex, 0, 16, G(RSI)));
	c.push_back(Vec("vmovaps xmm0,[rsi]", {0xc5, 0xf8, 0x28, 0x06}, Target::XmmVex, 0, 16, G(RSI)));
	c.push_back(Vec("vmovupd xmm0,[rsi]", {0xc5, 0xf9, 0x10, 0x06}, Target::XmmVex, 0, 16, G(RSI)));
	c.push_back(Vec("vlddqu xmm0,[rsi]", {0xc5, 0xfb, 0xf0, 0x06}, Target::XmmVex, 0, 16, G(RSI)));
	c.push_back(Vec("vmovd xmm0,dword [rsi]", {0xc5, 0xf9, 0x6e, 0x06}, Target::XmmVex, 0, 4, G(RSI)));
	c.push_back(Vec("vmovq xmm0,qword [rsi] (W1 6E)", {0xc4, 0xe1, 0xf9, 0x6e, 0x06}, Target::XmmVex, 0, 8, G(RSI)));
	c.push_back(Vec("vmovss xmm0,[rsi]", {0xc5, 0xfa, 0x10, 0x06}, Target::XmmVex, 0, 4, G(RSI)));
	c.push_back(Vec("vmovsd xmm0,[rsi]", {0xc5, 0xfb, 0x10, 0x06}, Target::XmmVex, 0, 8, G(RSI)));
	c.push_back(Vec("vmovdqu xmm8,[rsi]", {0xc5, 0x7a, 0x6f, 0x06}, Target::XmmVex, 8, 16, G(RSI)));
	c.push_back(Vec("vmovdqu xmm0,[r15]", {0xc4, 0xc1, 0x7a, 0x6f, 0x07}, Target::XmmVex, 0, 16, G(R15)));
	c.push_back(Vec("vmovdqu xmm13,[r12+r9*8+40h]", {0xc4, 0x01, 0x7a, 0x6f, 0x6c, 0xcc, 0x40}, Target::XmmVex, 13, 16, G(R12) + G(R9) * 8 + 0x40));
	// --- Vector forms, VEX.256 (VEX.L = 1).
	c.push_back(Vec("vmovdqu ymm0,[rsi]", {0xc5, 0xfe, 0x6f, 0x06}, Target::YmmVex, 0, 32, G(RSI)));
	c.push_back(Vec("vmovdqa ymm0,[rsi]", {0xc5, 0xfd, 0x6f, 0x06}, Target::YmmVex, 0, 32, G(RSI)));
	c.push_back(Vec("vmovups ymm0,[rsi]", {0xc5, 0xfc, 0x10, 0x06}, Target::YmmVex, 0, 32, G(RSI)));
	c.push_back(Vec("vmovaps ymm9,[rsi]", {0xc5, 0x7c, 0x28, 0x0e}, Target::YmmVex, 9, 32, G(RSI)));
	c.push_back(Vec("vmovntdqa ymm0,[rbx]", {0xc4, 0xe2, 0x7d, 0x2a, 0x03}, Target::YmmVex, 0, 32, G(RBX)));
	// --- Refused: prefixes and segments.
	c.push_back(No("lock mov eax,[rbx]", {0xf0, 0x8b, 0x03}, Refusal::Count)); // Any refusal.
	c.push_back(No("rep mov eax,[rbx]", {0xf3, 0x8b, 0x03}, Refusal::Prefix));
	c.push_back(No("repne mov eax,[rbx]", {0xf2, 0x8b, 0x03}, Refusal::Prefix));
	c.push_back(No("mov eax,fs:[rbx]", {0x64, 0x8b, 0x03}, Refusal::Segment));
	c.push_back(No("mov rax,gs:[30h]", {0x65, 0x48, 0x8b, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00}, Refusal::Segment));
	c.push_back(No("vmovdqu xmm0,fs:[rsi]", {0x64, 0xc5, 0xfa, 0x6f, 0x06}, Refusal::Segment));
	c.push_back(No("mov eax,[ebx] (67h)", {0x67, 0x8b, 0x03}, Refusal::Prefix));
	// EVEX: refused for its hidden mask operand, before its encoding is looked at.
	c.push_back(No("vmovups xmm0,[rsi] (EVEX)", {0x62, 0xf1, 0x7c, 0x08, 0x10, 0x06}, Refusal::Shape));
	c.push_back(No("vmovdqu32 xmm0,[rsi] (EVEX)", {0x62, 0xf1, 0x7e, 0x08, 0x6f, 0x06}, Refusal::Mnemonic));
	c.push_back(No("vmovdqu64 zmm0,[rsi] (EVEX)", {0x62, 0xf1, 0xfe, 0x48, 0x6f, 0x06}, Refusal::Mnemonic));
	// --- Refused: not a pure "register <- memory" load.
	c.push_back(No("mov [rbx],eax", {0x89, 0x03}, Refusal::Shape));
	c.push_back(No("mov eax,ebx", {0x8b, 0xc3}, Refusal::Shape));
	c.push_back(No("mov dword [rbx],1", {0xc7, 0x03, 0x01, 0x00, 0x00, 0x00}, Refusal::Shape));
	c.push_back(No("movzx eax,bl", {0x0f, 0xb6, 0xc3}, Refusal::Shape));
	c.push_back(No("vmovdqu [rsi],xmm0", {0xc5, 0xfa, 0x7f, 0x06}, Refusal::Shape));
	c.push_back(No("movdqu xmm0,xmm1", {0xf3, 0x0f, 0x6f, 0xc1}, Refusal::Shape));
	c.push_back(No("vmovsd xmm0,xmm0,xmm1", {0xc5, 0xfb, 0x10, 0xc1}, Refusal::Shape));
	c.push_back(No("movsd (string)", {0xa5}, Refusal::Shape));
	c.push_back(No("rep movsd (string)", {0xf3, 0xa5}, Refusal::Count));
	c.push_back(No("movq mm0,[rsi]", {0x0f, 0x6f, 0x06}, Refusal::Register));
	c.push_back(No("movd mm0,dword [rsi]", {0x0f, 0x6e, 0x06}, Refusal::Register));
	c.push_back(No("mov es,[rbx]", {0x8e, 0x03}, Refusal::Register));
	c.push_back(No("add eax,[rbx]", {0x03, 0x03}, Refusal::Mnemonic));
	// --- CMP and TEST with a memory operand: the flags are the only effect.
	c.push_back(FlagsReg("cmp eax,[rbx]", {0x3b, 0x03}, RAX, 4, G(RBX), false));
	c.push_back(FlagsReg("cmp [rbx],eax", {0x39, 0x03}, RAX, 4, G(RBX), true));
	c.push_back(FlagsReg("cmp [rbx],r9b", {0x44, 0x38, 0x0b}, R9, 1, G(RBX), true));
	c.push_back(FlagsReg("cmp sil,[rbx]", {0x40, 0x3a, 0x33}, RSI, 1, G(RBX), false));
	c.push_back(FlagsReg("cmp [rbx],dx", {0x66, 0x39, 0x13}, RDX, 2, G(RBX), true));
	c.push_back(FlagsReg("cmp r10,[rbx+8]", {0x4c, 0x3b, 0x53, 0x08}, R10, 8, G(RBX) + 8, false));
	c.push_back(FlagsReg("cmp [rax+rcx*4],r15", {0x4c, 0x39, 0x3c, 0x88}, R15, 8, G(RAX) + G(RCX) * 4, true));
	c.push_back(FlagsImm("cmp byte [rbx],7fh", {0x80, 0x3b, 0x7f}, 1, G(RBX), 0x7f));
	c.push_back(FlagsImm("cmp byte [rbx],80h", {0x80, 0x3b, 0x80}, 1, G(RBX), 0x80));
	c.push_back(FlagsImm("cmp word [rbx],1234h", {0x66, 0x81, 0x3b, 0x34, 0x12}, 2, G(RBX), 0x1234));
	c.push_back(FlagsImm("cmp word [rbx],-2 (imm8)", {0x66, 0x83, 0x3b, 0xfe}, 2, G(RBX), 0xfffe));
	c.push_back(FlagsImm("cmp dword [rbx],12345678h", {0x81, 0x3b, 0x78, 0x56, 0x34, 0x12}, 4, G(RBX), 0x12345678));
	c.push_back(FlagsImm("cmp dword [rbx],-1 (imm8)", {0x83, 0x3b, 0xff}, 4, G(RBX), 0xffffffffull));
	c.push_back(FlagsImm("cmp qword [rbx],-2 (imm8)", {0x48, 0x83, 0x3b, 0xfe}, 8, G(RBX), 0xffff'ffff'ffff'fffeull));
	c.push_back(FlagsImm("cmp qword [rbx],-80000000h (imm32)", {0x48, 0x81, 0x3b, 0x00, 0x00, 0x00, 0x80}, 8, G(RBX),
	                     0xffff'ffff'8000'0000ull));
	c.push_back(FlagsImm("cmp dword [rip+10h],1", {0x83, 0x3d, 0x10, 0x00, 0x00, 0x00, 0x01}, 4, RIP + 7 + 0x10, 1));
	c.push_back(FlagsReg("test [rbx],eax", {0x85, 0x03}, RAX, 4, G(RBX), true, true));
	c.push_back(FlagsReg("test [rbx],cl", {0x84, 0x0b}, RCX, 1, G(RBX), true, true));
	c.push_back(FlagsReg("test [rbx],r11", {0x4c, 0x85, 0x1b}, R11, 8, G(RBX), true, true));
	c.push_back(FlagsImm("test byte [rbx],1", {0xf6, 0x03, 0x01}, 1, G(RBX), 1, true));
	c.push_back(FlagsImm("test word [rbx],8000h", {0x66, 0xf7, 0x03, 0x00, 0x80}, 2, G(RBX), 0x8000, true));
	c.push_back(FlagsImm("test dword [rbx],80000000h", {0xf7, 0x03, 0x00, 0x00, 0x00, 0x80}, 4, G(RBX), 0x80000000ull, true));
	c.push_back(FlagsImm("test qword [rbx],-1 (imm32)", {0x48, 0xf7, 0x03, 0xff, 0xff, 0xff, 0xff}, 8, G(RBX),
	                     0xffff'ffff'ffff'ffffull, true));
	c.push_back(No("cmp [rbx],ah", {0x38, 0x23}, Refusal::Register));
	c.push_back(No("cmp ah,[rbx]", {0x3a, 0x23}, Refusal::Register));
	c.push_back(No("test [rbx],bh", {0x84, 0x3b}, Refusal::Register));
	c.push_back(No("cmp dword fs:[rbx],0", {0x64, 0x83, 0x3b, 0x00}, Refusal::Segment));
	c.push_back(No("cmp dword [ebx],0", {0x67, 0x83, 0x3b, 0x00}, Refusal::Prefix));
	c.push_back(No("cmp eax,ebx", {0x39, 0xd8}, Refusal::Shape));
	c.push_back(No("test eax,ebx", {0x85, 0xd8}, Refusal::Shape));
	c.push_back(No("cmp eax,12345678h", {0x3d, 0x78, 0x56, 0x34, 0x12}, Refusal::Shape));
	c.push_back(No("cmpxchg [rbx],ecx", {0x0f, 0xb1, 0x0b}, Refusal::Mnemonic));
	c.push_back(No("cmpsb", {0xa6}, Refusal::Mnemonic));
	c.push_back(No("sub eax,[rbx]", {0x2b, 0x03}, Refusal::Mnemonic));
	c.push_back(No("and eax,[rbx]", {0x23, 0x03}, Refusal::Mnemonic));
	c.push_back(No("bt dword [rbx],3", {0x0f, 0xba, 0x23, 0x03}, Refusal::Mnemonic));
	c.push_back(No("cmovz eax,[rbx]", {0x0f, 0x44, 0x03}, Refusal::Mnemonic));
	c.push_back(No("xchg eax,[rbx]", {0x87, 0x03}, Refusal::Mnemonic));
	c.push_back(No("lea eax,[rbx]", {0x8d, 0x03}, Refusal::Mnemonic));
	c.push_back(No("movbe eax,[rbx]", {0x0f, 0x38, 0xf0, 0x03}, Refusal::Mnemonic));
	c.push_back(No("pop rax", {0x58}, Refusal::Mnemonic));
	c.push_back(No("push qword [rbx]", {0xff, 0x33}, Refusal::Mnemonic));
	c.push_back(No("lodsd", {0xad}, Refusal::Mnemonic));
	c.push_back(No("vpaddd xmm0,xmm0,[rsi]", {0xc5, 0xf9, 0xfe, 0x06}, Refusal::Mnemonic));
	c.push_back(No("vbroadcastss xmm0,[rsi]", {0xc4, 0xe2, 0x79, 0x18, 0x06}, Refusal::Mnemonic));
	c.push_back(No("pmovzxbw xmm0,[rsi]", {0x66, 0x0f, 0x38, 0x30, 0x06}, Refusal::Mnemonic));
	c.push_back(No("movhps xmm0,[rsi]", {0x0f, 0x16, 0x06}, Refusal::Mnemonic));
	c.push_back(No("movlps xmm0,[rsi]", {0x0f, 0x12, 0x06}, Refusal::Mnemonic));
	c.push_back(No("prefetcht0 [rbx]", {0x0f, 0x18, 0x0b}, Refusal::Mnemonic));
	c.push_back(No("ud2", {0x0f, 0x0b}, Refusal::Mnemonic));
	return c;
}

uint64_t g_regs[16];

void RunDecodeCases() {
	for (uint8_t i = 0; i < 16; i++) {
		g_regs[i] = G(i);
	}
	for (const auto& test: DecodeCases()) {
		Load       load;
		uint8_t    code[16] {};
		std::memcpy(code, test.code.data(), test.code.size());
		// The bytes behind the instruction are another instruction's: fill them with int3.
		std::memset(code + test.code.size(), 0xcc, sizeof(code) - test.code.size());
		const auto refusal = Decode(code, 15, RIP, g_regs, load);
		if (test.refusal == Refusal::Count) {
			Check(refusal != Refusal::None, test.name, "must be refused");
			continue;
		}
		if (refusal != test.refusal) {
			g_failures++;
			g_checks++;
			std::printf("FAIL %-44s refusal %s, expected %s\n", test.name, RefusalName(refusal),
			            RefusalName(test.refusal));
			continue;
		}
		g_checks++;
		if (test.refusal != Refusal::None) {
			continue;
		}
		Check(load.target == test.target, test.name, "target");
		Check(load.reg == test.reg, test.name, "register");
		Check(load.width == test.width, test.name, "width");
		Check(load.length == test.code.size(), test.name, "length");
		Check(load.target != Target::Gpr || load.dest_bits == test.dest_bits, test.name, "dest bits");
		Check(load.sign == test.sign, test.name, "sign");
		if (test.target == Target::Flags) {
			const uint64_t mask = test.width >= 8 ? ~uint64_t {0} : (uint64_t {1} << (test.width * 8u)) - 1u;
			Check(load.memory_first == test.memory_first, test.name, "operand order");
			Check(load.logical == test.logical, test.name, "cmp or test");
			Check(load.immediate_operand == test.immediate_operand, test.name, "immediate operand");
			Check(!test.immediate_operand || (load.immediate & mask) == test.immediate, test.name,
			      "immediate");
		}
		if (load.address != test.address) {
			g_failures++;
			std::printf("FAIL %-44s address 0x%" PRIx64 ", expected 0x%" PRIx64 "\n", test.name,
			            load.address, test.address);
		}
		// With exactly its own bytes the instruction still decodes; one byte fewer does not.
		Load       again;
		Check(Decode(code, test.code.size(), RIP, g_regs, again) == Refusal::None, test.name,
		      "decodes with its exact length");
		if (test.code.size() > 1) {
			Check(Decode(code, test.code.size() - 1, RIP, g_regs, again) != Refusal::None, test.name,
			      "refused when truncated");
		}
	}

	// Aligned forms at an address where the instruction itself raises #GP.
	uint64_t odd[16];
	std::memcpy(odd, g_regs, sizeof(odd));
	odd[RBX] += 8;
	odd[RSI] += 16;
	Load load;
	const uint8_t vmovntdqa[] = {0xc4, 0xe2, 0x79, 0x2a, 0x03};
	const uint8_t movdqa[]    = {0x66, 0x0f, 0x6f, 0x06};
	const uint8_t vmovdqa_y[] = {0xc5, 0xfd, 0x6f, 0x06};
	const uint8_t vmovdqu_y[] = {0xc5, 0xfe, 0x6f, 0x06};
	const uint8_t movaps_b[]  = {0x0f, 0x28, 0x03};
	const uint8_t movups_b[]  = {0x0f, 0x10, 0x03};
	Check(Decode(vmovntdqa, sizeof(vmovntdqa), RIP, odd, load) == Refusal::Alignment,
	      "vmovntdqa xmm0,[rbx] rbx%16=8", "alignment");
	Check(Decode(movaps_b, sizeof(movaps_b), RIP, odd, load) == Refusal::Alignment,
	      "movaps xmm0,[rbx] rbx%16=8", "alignment");
	Check(Decode(movups_b, sizeof(movups_b), RIP, odd, load) == Refusal::None,
	      "movups xmm0,[rbx] rbx%16=8", "unaligned form accepted");
	Check(Decode(movdqa, sizeof(movdqa), RIP, odd, load) == Refusal::None,
	      "movdqa xmm0,[rsi] rsi%32=16", "16-byte aligned accepted");
	Check(Decode(vmovdqa_y, sizeof(vmovdqa_y), RIP, odd, load) == Refusal::Alignment,
	      "vmovdqa ymm0,[rsi] rsi%32=16", "alignment");
	Check(Decode(vmovdqu_y, sizeof(vmovdqu_y), RIP, odd, load) == Refusal::None,
	      "vmovdqu ymm0,[rsi] rsi%32=16", "unaligned form accepted");

	// Nothing to decode.
	Check(Decode(nullptr, 15, RIP, g_regs, load) == Refusal::Undecodable, "null code", "refused");
	Check(Decode(vmovntdqa, 0, RIP, g_regs, load) == Refusal::Undecodable, "no bytes", "refused");
	Check(Decode(vmovntdqa, 5, RIP, nullptr, load) == Refusal::Undecodable, "no registers", "refused");

	// The fault must name the first byte of the load, and the load must stay inside its page.
	const auto at = [](uint64_t address, uint8_t width) {
		Load l;
		l.address = address;
		l.width   = width;
		return l;
	};
	Check(ServeableAt(at(0x1000, 8), 0x1000), "serveable", "first byte of a page");
	Check(ServeableAt(at(0x1ff8, 8), 0x1ff8), "serveable", "last qword of a page");
	Check(ServeableAt(at(0x1fff, 1), 0x1fff), "serveable", "last byte of a page");
	Check(ServeableAt(at(0x1fe0, 32), 0x1fe0), "serveable", "last 32 bytes of a page");
	Check(!ServeableAt(at(0x1ffc, 8), 0x1ffc), "straddle", "qword over the end of its page");
	Check(!ServeableAt(at(0x1ffc, 8), 0x2000), "straddle", "fault on the second page of the load");
	Check(!ServeableAt(at(0x1fff, 2), 0x1fff), "straddle", "word over the end of its page");
	Check(!ServeableAt(at(0x1ff1, 16), 0x1ff1), "straddle", "xmm over the end of its page");
	Check(!ServeableAt(at(0x1fe1, 32), 0x1fe1), "straddle", "ymm over the end of its page");
	Check(!ServeableAt(at(0x1000, 4), 0x1002), "address", "fault inside the load, not at its start");
	Check(!ServeableAt(at(0x1000, 4), 0x0ffc), "address", "fault before the load");

	// Results: what the destination holds afterwards.
	const uint8_t  bytes[32] = {0x80, 0x91, 0xa2, 0xb3, 0xc4, 0xd5, 0xe6, 0xf7, 0x08, 0x19, 0x2a,
	                            0x3b, 0x4c, 0x5d, 0x6e, 0x7f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15,
	                            0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f};
	const uint64_t before    = 0x1122'3344'5566'7788ull;
	const auto     gpr       = [&](uint8_t width, uint8_t dest_bits, bool sign) {
        Load l;
        l.width     = width;
        l.dest_bits = dest_bits;
        l.sign      = sign;
        return GprResult(l, before, bytes);
	};
	Check(gpr(8, 64, false) == 0xf7e6'd5c4'b3a2'9180ull, "result", "mov r64");
	Check(gpr(4, 32, false) == 0x0000'0000'b3a2'9180ull, "result", "mov r32 zeroes bits 63:32");
	Check(gpr(2, 16, false) == 0x1122'3344'5566'9180ull, "result", "mov r16 keeps bits 63:16");
	Check(gpr(1, 8, false) == 0x1122'3344'5566'7780ull, "result", "mov r8 keeps bits 63:8");
	Check(gpr(1, 32, false) == 0x80ull, "result", "movzx r32,m8");
	Check(gpr(2, 32, false) == 0x9180ull, "result", "movzx r32,m16");
	Check(gpr(1, 64, false) == 0x80ull, "result", "movzx r64,m8");
	Check(gpr(1, 16, false) == 0x1122'3344'5566'0080ull, "result", "movzx r16,m8");
	Check(gpr(1, 32, true) == 0x0000'0000'ffff'ff80ull, "result", "movsx r32,m8");
	Check(gpr(2, 32, true) == 0x0000'0000'ffff'9180ull, "result", "movsx r32,m16");
	Check(gpr(1, 64, true) == 0xffff'ffff'ffff'ff80ull, "result", "movsx r64,m8");
	Check(gpr(2, 64, true) == 0xffff'ffff'ffff'9180ull, "result", "movsx r64,m16");
	Check(gpr(1, 16, true) == 0x1122'3344'5566'ff80ull, "result", "movsx r16,m8");
	Check(gpr(4, 64, true) == 0xffff'ffff'b3a2'9180ull, "result", "movsxd r64,m32");
	Check(gpr(4, 32, true) == 0x0000'0000'b3a2'9180ull, "result", "movsxd r32,m32");
	const uint8_t positive[8] = {0x7f, 0x7f, 0x7f, 0x7f, 0, 0, 0, 0};
	Load          sx;
	sx.width     = 1;
	sx.dest_bits = 64;
	sx.sign      = true;
	Check(GprResult(sx, before, positive) == 0x7f, "result", "movsx of a positive byte");

	const auto vec = [&](uint8_t width, uint8_t kept) {
		Load l;
		l.target = Target::XmmVex;
		l.width  = width;
		uint8_t out[32];
		std::memset(out, 0xee, sizeof(out));
		VectorResult(l, bytes, out);
		for (uint8_t i = 0; i < 32; i++) {
			if (out[i] != (i < kept ? bytes[i] : 0)) {
				return false;
			}
		}
		return true;
	};
	// Flags: what CMP and TEST leave in CF PF AF ZF SF OF (0x001 0x004 0x010 0x040 0x080 0x800).
	const auto flags = [](uint8_t width, uint64_t memory, uint64_t other, bool memory_first,
	                      bool logical, bool immediate = false) {
		Load l;
		l.target            = Target::Flags;
		l.width             = width;
		l.memory_first      = memory_first;
		l.logical           = logical;
		l.immediate_operand = immediate;
		l.immediate         = immediate ? other : 0;
		uint8_t raw[8];
		std::memcpy(raw, &memory, 8);
		return FlagsResult(l, immediate ? 0x5555'5555'5555'5555ull : other, raw);
	};
	Check(flags(4, 0, 0, true, false, true) == 0x044, "flags", "cmp 0,0: ZF PF");
	Check(flags(4, 0, 1, true, false) == 0x095, "flags", "cmp 0,1: CF PF AF SF");
	Check(flags(4, 0x8000'0000u, 1, true, false) == 0x814, "flags", "cmp 80000000h,1: PF AF OF");
	Check(flags(4, 1, 0x8000'0000u, true, false) == 0x881, "flags", "cmp 1,80000000h: CF SF OF");
	Check(flags(4, 1, 0x8000'0000u, false, false) == 0x814, "flags", "cmp reg 80000000h,mem 1: PF AF OF");
	Check(flags(1, 0x1234'5600u, 0xffff'ff00u, true, false) == 0x044, "flags", "cmp byte: only 8 bits count");
	Check(flags(1, 0x80, 0xffff'ffff'ffff'ff80ull, true, false, true) == 0x044, "flags", "cmp byte,80h equal");
	Check(flags(8, 5, 7, true, false) == 0x091, "flags", "cmp qword 5,7: CF AF SF");
	Check(flags(8, 0x8000'0000'0000'0000ull, 1, true, false) == 0x814, "flags", "cmp qword min,1: PF AF OF");
	Check(flags(2, 0x10, 0x01, true, false) == 0x014, "flags", "cmp word 10h,1: PF AF");
	Check(flags(4, 0xf0, 0x0f, true, true) == 0x044, "flags", "test disjoint: ZF PF");
	Check(flags(4, 0x8000'0001u, 0x8000'0001u, true, true) == 0x080, "flags", "test: SF, odd parity");
	Check(flags(1, 0x1ff, 0x3, true, true) == 0x004, "flags", "test byte: PF of 3");
	Check(flags(8, ~uint64_t {0}, 0x8000'0000'0000'0000ull, true, true) == 0x084, "flags", "test qword: SF PF");

	Check(vec(4, 4), "result", "scalar dword zero-extends");
	Check(vec(8, 8), "result", "scalar qword zero-extends");
	Check(vec(16, 16), "result", "xmm load");
	Check(vec(32, 32), "result", "ymm load");
}

// ---------------------------------------------------------------------------------------------
// Stores: "memory <- register or immediate".

struct StoreCase {
	const char*          name;
	std::vector<uint8_t> code;
	Refusal              refusal;
	StoreSource          source    = StoreSource::Gpr;
	uint8_t              reg       = 0;
	uint8_t              width     = 0;
	uint64_t             address   = 0;
	uint64_t             immediate = 0; // In the low `width` bytes.
};

StoreCase St(const char* name, std::vector<uint8_t> code, StoreSource source, uint8_t reg,
             uint8_t width, uint64_t address, uint64_t immediate = 0) {
	return {name, std::move(code), Refusal::None, source, reg, width, address, immediate};
}

StoreCase NoSt(const char* name, std::vector<uint8_t> code, Refusal refusal) {
	return {name, std::move(code), refusal};
}

std::vector<StoreCase> StoreCases() {
	using S = StoreSource;
	std::vector<StoreCase> c;
	c.push_back(St("mov [rbx],eax", {0x89, 0x03}, S::Gpr, RAX, 4, G(RBX)));
	c.push_back(St("mov [rbx+8],rax", {0x48, 0x89, 0x43, 0x08}, S::Gpr, RAX, 8, G(RBX) + 8));
	c.push_back(St("mov [rbx],r9b", {0x44, 0x88, 0x0b}, S::Gpr, R9, 1, G(RBX)));
	c.push_back(St("mov [rbx],sil", {0x40, 0x88, 0x33}, S::Gpr, RSI, 1, G(RBX)));
	c.push_back(St("mov [rbx],dx", {0x66, 0x89, 0x13}, S::Gpr, RDX, 2, G(RBX)));
	c.push_back(St("mov [rax+rcx*8],r15", {0x4c, 0x89, 0x3c, 0xc8}, S::Gpr, R15, 8, G(RAX) + G(RCX) * 8));
	c.push_back(St("mov [r14+rdi*4+508h],r10d", {0x45, 0x89, 0x94, 0xbe, 0x08, 0x05, 0x00, 0x00}, S::Gpr, R10, 4,
	               G(R14) + G(RDI) * 4 + 0x508));
	c.push_back(St("mov [rip+10h],eax", {0x89, 0x05, 0x10, 0x00, 0x00, 0x00}, S::Gpr, RAX, 4, RIP + 6 + 0x10));
	c.push_back(St("mov [1234h],eax (moffs)", {0xa3, 0x34, 0x12, 0, 0, 0, 0, 0, 0}, S::Gpr, RAX, 4, 0x1234));
	c.push_back(St("mov byte [rbx],7fh", {0xc6, 0x03, 0x7f}, S::Immediate, 0, 1, G(RBX), 0x7f));
	c.push_back(St("mov word [rbx],1234h", {0x66, 0xc7, 0x03, 0x34, 0x12}, S::Immediate, 0, 2, G(RBX), 0x1234));
	c.push_back(St("mov dword [rbx],12345678h", {0xc7, 0x03, 0x78, 0x56, 0x34, 0x12}, S::Immediate, 0, 4, G(RBX),
	               0x12345678));
	c.push_back(St("mov qword [rbx],-2 (imm32)", {0x48, 0xc7, 0x03, 0xfe, 0xff, 0xff, 0xff}, S::Immediate, 0, 8,
	               G(RBX), 0xffff'ffff'ffff'fffeull));
	c.push_back(St("mov qword [rbx],7fffffffh", {0x48, 0xc7, 0x03, 0xff, 0xff, 0xff, 0x7f}, S::Immediate, 0, 8,
	               G(RBX), 0x7fffffffull));
	c.push_back(St("movnti [rbx],eax", {0x0f, 0xc3, 0x03}, S::Gpr, RAX, 4, G(RBX)));
	c.push_back(St("movnti [rbx],r8", {0x4c, 0x0f, 0xc3, 0x03}, S::Gpr, R8, 8, G(RBX)));
	// Vector stores.
	c.push_back(St("movdqu [rsi],xmm9", {0xf3, 0x44, 0x0f, 0x7f, 0x0e}, S::Xmm, 9, 16, G(RSI)));
	c.push_back(St("movdqa [rsi],xmm1", {0x66, 0x0f, 0x7f, 0x0e}, S::Xmm, 1, 16, G(RSI)));
	c.push_back(St("movups [rsi],xmm12", {0x44, 0x0f, 0x11, 0x26}, S::Xmm, 12, 16, G(RSI)));
	c.push_back(St("movaps [rsi],xmm1", {0x0f, 0x29, 0x0e}, S::Xmm, 1, 16, G(RSI)));
	c.push_back(St("movupd [rsi],xmm1", {0x66, 0x0f, 0x11, 0x0e}, S::Xmm, 1, 16, G(RSI)));
	c.push_back(St("movapd [rsi],xmm1", {0x66, 0x0f, 0x29, 0x0e}, S::Xmm, 1, 16, G(RSI)));
	c.push_back(St("movntdq [rsi],xmm2", {0x66, 0x0f, 0xe7, 0x16}, S::Xmm, 2, 16, G(RSI)));
	c.push_back(St("movntps [rsi],xmm2", {0x0f, 0x2b, 0x16}, S::Xmm, 2, 16, G(RSI)));
	c.push_back(St("movntpd [rsi],xmm2", {0x66, 0x0f, 0x2b, 0x16}, S::Xmm, 2, 16, G(RSI)));
	c.push_back(St("vmovdqu [rsi],xmm3", {0xc5, 0xfa, 0x7f, 0x1e}, S::Xmm, 3, 16, G(RSI)));
	c.push_back(St("vmovdqu [rsi],ymm3", {0xc5, 0xfe, 0x7f, 0x1e}, S::Ymm, 3, 32, G(RSI)));
	c.push_back(St("vmovdqa [rsi],ymm3", {0xc5, 0xfd, 0x7f, 0x1e}, S::Ymm, 3, 32, G(RSI)));
	c.push_back(St("vmovaps [rsi],ymm9", {0xc5, 0x7c, 0x29, 0x0e}, S::Ymm, 9, 32, G(RSI)));
	c.push_back(St("vmovups [rsi],ymm0", {0xc5, 0xfc, 0x11, 0x06}, S::Ymm, 0, 32, G(RSI)));
	c.push_back(St("vmovupd [rsi],ymm12", {0xc5, 0x7d, 0x11, 0x26}, S::Ymm, 12, 32, G(RSI)));
	c.push_back(St("vmovntdq [rsi],ymm2", {0xc5, 0xfd, 0xe7, 0x16}, S::Ymm, 2, 32, G(RSI)));
	c.push_back(St("vmovntps [rsi],xmm2", {0xc5, 0xf8, 0x2b, 0x16}, S::Xmm, 2, 16, G(RSI)));
	c.push_back(St("movd [rsi],xmm5", {0x66, 0x0f, 0x7e, 0x2e}, S::Xmm, 5, 4, G(RSI)));
	c.push_back(St("movq [rsi],xmm5", {0x66, 0x0f, 0xd6, 0x2e}, S::Xmm, 5, 8, G(RSI)));
	c.push_back(St("movq [rsi],xmm5 (REX.W 7E)", {0x66, 0x48, 0x0f, 0x7e, 0x2e}, S::Xmm, 5, 8, G(RSI)));
	c.push_back(St("vmovd [rsi],xmm5", {0xc5, 0xf9, 0x7e, 0x2e}, S::Xmm, 5, 4, G(RSI)));
	c.push_back(St("vmovq [rsi],xmm5", {0xc5, 0xf9, 0xd6, 0x2e}, S::Xmm, 5, 8, G(RSI)));
	c.push_back(St("movss [rsi],xmm5", {0xf3, 0x0f, 0x11, 0x2e}, S::Xmm, 5, 4, G(RSI)));
	c.push_back(St("movsd [rsi],xmm5", {0xf2, 0x0f, 0x11, 0x2e}, S::Xmm, 5, 8, G(RSI)));
	c.push_back(St("vmovss [rsi],xmm13", {0xc5, 0x7a, 0x11, 0x2e}, S::Xmm, 13, 4, G(RSI)));
	c.push_back(St("vmovsd [rsi],xmm5", {0xc5, 0xfb, 0x11, 0x2e}, S::Xmm, 5, 8, G(RSI)));
	// Not stores, or stores with something this decoder does not carry out.
	c.push_back(NoSt("add [rbx],eax", {0x01, 0x03}, Refusal::Mnemonic));
	c.push_back(NoSt("and dword [rbx],0fh", {0x83, 0x23, 0x0f}, Refusal::Mnemonic));
	c.push_back(NoSt("inc dword [rbx]", {0xff, 0x03}, Refusal::Mnemonic));
	c.push_back(NoSt("xchg [rbx],eax", {0x87, 0x03}, Refusal::Mnemonic));
	c.push_back(NoSt("cmpxchg [rbx],ecx", {0x0f, 0xb1, 0x0b}, Refusal::Mnemonic));
	c.push_back(NoSt("xadd [rbx],ecx", {0x0f, 0xc1, 0x0b}, Refusal::Mnemonic));
	c.push_back(NoSt("setz byte [rbx]", {0x0f, 0x94, 0x03}, Refusal::Mnemonic));
	c.push_back(NoSt("stosd", {0xab}, Refusal::Mnemonic));
	c.push_back(NoSt("rep stosb", {0xf3, 0xaa}, Refusal::Count));
	c.push_back(NoSt("movsd (string)", {0xa5}, Refusal::Shape));
	c.push_back(NoSt("push rax", {0x50}, Refusal::Mnemonic));
	c.push_back(NoSt("call [rbx]", {0xff, 0x13}, Refusal::Mnemonic));
	c.push_back(NoSt("movbe [rbx],eax", {0x0f, 0x38, 0xf1, 0x03}, Refusal::Mnemonic));
	c.push_back(NoSt("mov [rbx],ah", {0x88, 0x23}, Refusal::Register));
	c.push_back(NoSt("mov [rbx],fs", {0x8c, 0x23}, Refusal::Register));
	c.push_back(NoSt("movq [rsi],mm0", {0x0f, 0x7f, 0x06}, Refusal::Register));
	c.push_back(NoSt("movd [rsi],mm0", {0x0f, 0x7e, 0x06}, Refusal::Register));
	c.push_back(NoSt("mov eax,[rbx] (a load)", {0x8b, 0x03}, Refusal::Shape));
	c.push_back(NoSt("mov eax,ebx", {0x89, 0xd8}, Refusal::Shape));
	c.push_back(NoSt("movdqu xmm1,xmm0", {0xf3, 0x0f, 0x7f, 0xc1}, Refusal::Shape));
	c.push_back(NoSt("lock mov [rbx],eax", {0xf0, 0x89, 0x03}, Refusal::Count));
	c.push_back(NoSt("rep mov [rbx],eax", {0xf3, 0x89, 0x03}, Refusal::Prefix));
	c.push_back(NoSt("repne mov [rbx],eax", {0xf2, 0x89, 0x03}, Refusal::Prefix));
	c.push_back(NoSt("mov fs:[rbx],eax", {0x64, 0x89, 0x03}, Refusal::Segment));
	c.push_back(NoSt("mov gs:[rbx],eax", {0x65, 0x89, 0x03}, Refusal::Segment));
	c.push_back(NoSt("mov [ebx],eax", {0x67, 0x89, 0x03}, Refusal::Prefix));
	c.push_back(NoSt("vmovdqu64 [rsi],zmm0", {0x62, 0xf1, 0xfe, 0x48, 0x7f, 0x06}, Refusal::Mnemonic));
	// EVEX: the mask register is a third operand, as for the EVEX load above.
	c.push_back(NoSt("vmovups [rsi],zmm0 (EVEX)", {0x62, 0xf1, 0x7c, 0x48, 0x11, 0x06}, Refusal::Shape));
	c.push_back(NoSt("vmaskmovps [rsi],xmm1,xmm0", {0xc4, 0xe2, 0x71, 0x2e, 0x06}, Refusal::Mnemonic));
	c.push_back(NoSt("movhps [rsi],xmm0", {0x0f, 0x17, 0x06}, Refusal::Mnemonic));
	c.push_back(NoSt("movlps [rsi],xmm0", {0x0f, 0x13, 0x06}, Refusal::Mnemonic));
	c.push_back(NoSt("vextracti128 [rsi],ymm0,1", {0xc4, 0xe3, 0x7d, 0x39, 0x06, 0x01}, Refusal::Mnemonic));
	c.push_back(NoSt("pextrd [rsi],xmm0,1", {0x66, 0x0f, 0x3a, 0x16, 0x06, 0x01}, Refusal::Mnemonic));
	return c;
}

void RunStoreCases() {
	for (const auto& test: StoreCases()) {
		Store   store;
		uint8_t code[16] {};
		std::memcpy(code, test.code.data(), test.code.size());
		std::memset(code + test.code.size(), 0xcc, sizeof(code) - test.code.size());
		const auto refusal = DecodeStore(code, 15, RIP, g_regs, store);
		if (test.refusal == Refusal::Count) {
			Check(refusal != Refusal::None, test.name, "must be refused");
			continue;
		}
		if (refusal != test.refusal) {
			g_failures++;
			g_checks++;
			std::printf("FAIL %-44s refusal %s, expected %s\n", test.name, RefusalName(refusal),
			            RefusalName(test.refusal));
			continue;
		}
		g_checks++;
		if (test.refusal != Refusal::None) {
			continue;
		}
		const uint64_t mask = test.width >= 8 ? ~uint64_t {0} : (uint64_t {1} << (test.width * 8u)) - 1u;
		Check(store.source == test.source, test.name, "source");
		Check(test.source == StoreSource::Immediate || store.reg == test.reg, test.name, "register");
		Check(store.width == test.width, test.name, "width");
		Check(store.length == test.code.size(), test.name, "length");
		Check(test.source != StoreSource::Immediate || (store.immediate & mask) == test.immediate,
		      test.name, "immediate");
		if (store.address != test.address) {
			g_failures++;
			std::printf("FAIL %-44s address 0x%" PRIx64 ", expected 0x%" PRIx64 "\n", test.name,
			            store.address, test.address);
		}
		if (test.source == StoreSource::Gpr || test.source == StoreSource::Immediate) {
			// The bytes: the low `width` bytes of the register or of the immediate.
			uint8_t        bytes[8] {};
			const uint64_t value = test.source == StoreSource::Gpr ? G(test.reg) : test.immediate;
			StoreBytesGpr(store, g_regs, bytes);
			Check(std::memcmp(bytes, &value, test.width) == 0, test.name, "bytes");
		}
		Store again;
		Check(DecodeStore(code, test.code.size(), RIP, g_regs, again) == Refusal::None, test.name,
		      "decodes with its exact length");
		if (test.code.size() > 1) {
			Check(DecodeStore(code, test.code.size() - 1, RIP, g_regs, again) != Refusal::None,
			      test.name, "refused when truncated");
		}
		// A store is not a load, and the load decoder says so.
		Load load;
		Check(Decode(code, 15, RIP, g_regs, load) != Refusal::None, test.name,
		      "the load decoder accepted a store");
	}
	// And no load or compare is a store.
	for (const auto& test: DecodeCases()) {
		if (test.refusal != Refusal::None) {
			continue;
		}
		Store   store;
		uint8_t code[16] {};
		std::memcpy(code, test.code.data(), test.code.size());
		std::memset(code + test.code.size(), 0xcc, sizeof(code) - test.code.size());
		Check(DecodeStore(code, 15, RIP, g_regs, store) != Refusal::None, test.name,
		      "the store decoder accepted a load");
	}
	// Aligned forms at an address where the instruction itself raises #GP.
	uint64_t odd[16];
	std::memcpy(odd, g_regs, sizeof(odd));
	odd[RSI] += 16;
	Store         store;
	const uint8_t movaps[]    = {0x0f, 0x29, 0x0e};
	const uint8_t vmovaps_y[] = {0xc5, 0x7c, 0x29, 0x0e};
	const uint8_t vmovups_y[] = {0xc5, 0xfc, 0x11, 0x06};
	const uint8_t movntdq[]   = {0x66, 0x0f, 0xe7, 0x16};
	Check(DecodeStore(movaps, sizeof(movaps), RIP, odd, store) == Refusal::None,
	      "movaps [rsi],xmm1 rsi%32=16", "16-byte aligned accepted");
	Check(DecodeStore(vmovaps_y, sizeof(vmovaps_y), RIP, odd, store) == Refusal::Alignment,
	      "vmovaps [rsi],ymm9 rsi%32=16", "alignment");
	Check(DecodeStore(vmovups_y, sizeof(vmovups_y), RIP, odd, store) == Refusal::None,
	      "vmovups [rsi],ymm0 rsi%32=16", "unaligned form accepted");
	odd[RSI] += 8;
	Check(DecodeStore(movaps, sizeof(movaps), RIP, odd, store) == Refusal::Alignment,
	      "movaps [rsi],xmm1 rsi%16=8", "alignment");
	Check(DecodeStore(movntdq, sizeof(movntdq), RIP, odd, store) == Refusal::Alignment,
	      "movntdq [rsi],xmm2 rsi%16=8", "alignment");
	Check(DecodeStore(nullptr, 15, RIP, g_regs, store) == Refusal::Undecodable, "null code", "refused");
	Check(DecodeStore(movaps, 0, RIP, g_regs, store) == Refusal::Undecodable, "no bytes", "refused");
	Check(DecodeStore(movaps, 3, RIP, nullptr, store) == Refusal::Undecodable, "no registers", "refused");
	const auto at = [](uint64_t address, uint8_t width) {
		Store s;
		s.address = address;
		s.width   = width;
		return s;
	};
	Check(ServeableAt(at(0x1ff8, 8), 0x1ff8), "serveable store", "last qword of a page");
	Check(!ServeableAt(at(0x1ffc, 8), 0x1ffc), "straddling store", "qword over the end of its page");
	Check(!ServeableAt(at(0x1000, 4), 0x1002), "store address", "fault inside the store, not at its start");
}

#if defined(_WIN32)

// ---------------------------------------------------------------------------------------------
// Part 2: the same instruction on the processor and through the handler.

struct State {
	uint64_t gpr[16];        // RSP's slot is not loaded or stored.
	uint8_t  zmm[16][64];    // Bits 255:0 without AVX-512.
	uint8_t  saved[10][32];  // The caller's XMM6-XMM15.
	uint64_t flags_in;       // RFLAGS before the instruction (status flags, IF, bit 1).
	uint64_t flags_out;      // RFLAGS behind it.
};

struct Native {
	uint8_t* region = nullptr; // code page, readable page, the test page, readable page
	uint8_t* code   = nullptr;
	uint8_t* before = nullptr;
	uint8_t* page   = nullptr; // Its protection changes per run.
	uint8_t* after  = nullptr;
	uint8_t  shadow[4096] {};  // The test page's bytes, for the handler.
	bool     avx512 = false;
	bool     store  = false;   // The tested instruction is a store: write faults are served.
	// What the handler saw.
	int      served = 0, fallbacks = 0, refused_decode = 0, refused_place = 0, refused_context = 0;
	Refusal  last_refusal = Refusal::None;
	uint64_t xstate_mask  = 0;
	bool     xstate_flag  = false;
	bool     seen         = false;
	uint64_t instruction  = 0; // Where the tested instruction starts.
	uint8_t  length       = 0;
};

Native g_native;

LONG CALLBACK NativeHandler(EXCEPTION_POINTERS* info) {
	auto& n = g_native;
	if (info->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
	    info->ExceptionRecord->NumberParameters < 2 ||
	    info->ExceptionRecord->ExceptionInformation[0] > 1) {
		return EXCEPTION_CONTINUE_SEARCH;
	}
	const bool write = info->ExceptionRecord->ExceptionInformation[0] == 1;
	const uint64_t fault = info->ExceptionRecord->ExceptionInformation[1];
	if (fault < reinterpret_cast<uint64_t>(n.page) ||
	    fault >= reinterpret_cast<uint64_t>(n.page) + 4096) {
		return EXCEPTION_CONTINUE_SEARCH;
	}
	auto* context = info->ContextRecord;
	if (!n.seen) {
		n.seen        = true;
		n.xstate_flag = (context->ContextFlags & CONTEXT_XSTATE) == CONTEXT_XSTATE;
		DWORD64 mask  = 0;
		if (n.xstate_flag && GetXStateFeaturesMask(context, &mask)) {
			n.xstate_mask = mask;
		}
	}
	uint64_t rip = 0;
	uint64_t gpr[16];
	Load     load;
	bool     serve = false;
	if (write) {
		// A store: carried out into the shadow, as the emulator carries it out into guest
		// memory through the backing; the page itself stays as it is.
		Store   store;
		uint8_t bytes[32];
		if (n.store && ReadContext(context, rip, gpr) && rip == n.instruction) {
			n.last_refusal = DecodeStore(reinterpret_cast<const uint8_t*>(rip), n.length, rip, gpr, store);
			if (n.last_refusal != Refusal::None) {
				n.refused_decode++;
			} else if (!ServeableAt(store, fault)) {
				n.refused_place++;
			} else if (!StoreBytes(context, gpr, store, bytes)) {
				n.refused_context++;
			} else {
				std::memcpy(n.shadow + (store.address - reinterpret_cast<uint64_t>(n.page)), bytes,
				            store.width);
				CompleteStore(context, store);
				n.served++;
				return EXCEPTION_CONTINUE_EXECUTION;
			}
		}
		DWORD old = 0;
		VirtualProtect(n.page, 4096, PAGE_READWRITE, &old);
		n.fallbacks++;
		return EXCEPTION_CONTINUE_EXECUTION;
	}
	if (ReadContext(context, rip, gpr) && rip == n.instruction) {
		n.last_refusal = Decode(reinterpret_cast<const uint8_t*>(rip), n.length, rip, gpr, load);
		if (n.last_refusal != Refusal::None) {
			n.refused_decode++;
		} else if (!ServeableAt(load, fault)) {
			n.refused_place++;
		} else if (!CanComplete(context, load)) {
			n.refused_context++;
		} else {
			serve = true;
		}
	}
	if (serve) {
		uint8_t bytes[32];
		std::memcpy(bytes, n.shadow + (load.address - reinterpret_cast<uint64_t>(n.page)), load.width);
		Complete(context, load, bytes);
		n.served++;
		return EXCEPTION_CONTINUE_EXECUTION;
	}
	// The stand-in for the ordinary fault path: make the page readable and run the instruction.
	DWORD old = 0;
	VirtualProtect(n.page, 4096, PAGE_READONLY, &old);
	n.fallbacks++;
	return EXCEPTION_CONTINUE_EXECUTION;
}

struct Emitter {
	std::vector<uint8_t> bytes;
	void Put(std::initializer_list<uint8_t> list) { bytes.insert(bytes.end(), list); }
	void Put32(uint32_t value) {
		for (int i = 0; i < 4; i++) {
			bytes.push_back(static_cast<uint8_t>(value >> (8 * i)));
		}
	}
	// mov r64,[rcx+disp32] / mov [rcx+disp32],r64
	void Gpr(bool store, uint8_t reg, uint32_t disp) {
		Put({static_cast<uint8_t>(0x48 | (reg >= 8 ? 0x04 : 0)),
		     static_cast<uint8_t>(store ? 0x89 : 0x8b),
		     static_cast<uint8_t>(0x80 | ((reg & 7) << 3) | 0x01)});
		Put32(disp);
	}
	// vmovdqu ymm,[rcx+disp32] / vmovdqu [rcx+disp32],ymm
	void Ymm(bool store, uint8_t reg, uint32_t disp) {
		Put({0xc5, static_cast<uint8_t>(reg >= 8 ? 0x7e : 0xfe),
		     static_cast<uint8_t>(store ? 0x7f : 0x6f),
		     static_cast<uint8_t>(0x80 | ((reg & 7) << 3) | 0x01)});
		Put32(disp);
	}
	// vmovdqu64 zmm,[rcx+disp32] / vmovdqu64 [rcx+disp32],zmm
	void Zmm(bool store, uint8_t reg, uint32_t disp) {
		Put({0x62, static_cast<uint8_t>(reg >= 8 ? 0x71 : 0xf1), 0xfe, 0x48,
		     static_cast<uint8_t>(store ? 0x7f : 0x6f),
		     static_cast<uint8_t>(0x80 | ((reg & 7) << 3) | 0x01)});
		Put32(disp);
	}
};

// Builds the stub around `instruction` and returns the offset of the instruction in it.
size_t BuildStub(Emitter& e, const std::vector<uint8_t>& instruction, bool avx512, bool zero_upper) {
	const auto zmm_offset   = static_cast<uint32_t>(offsetof(State, zmm));
	const auto saved_offset = static_cast<uint32_t>(offsetof(State, saved));
	e.Put({0x53, 0x55, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57}); // push rbx..r15
	for (uint8_t i = 6; i < 16; i++) {
		e.Ymm(true, i, saved_offset + (i - 6u) * 32u);
	}
	for (uint8_t i = 0; i < 16; i++) {
		if (avx512) {
			e.Zmm(false, i, zmm_offset + i * 64u);
		} else {
			e.Ymm(false, i, zmm_offset + i * 64u);
		}
	}
	if (zero_upper) {
		e.Put({0xc5, 0xf8, 0x77}); // vzeroupper: the upper halves return to their initial state.
	}
	e.Put({0x51}); // push rcx
	e.Put({0xff, 0xb1}); // push qword [rcx+flags_in]
	e.Put32(static_cast<uint32_t>(offsetof(State, flags_in)));
	e.Put({0x9d}); // popfq: nothing up to the tested instruction changes the flags again.
	for (uint8_t reg = 0; reg < 16; reg++) {
		if (reg != RCX && reg != RSP) {
			e.Gpr(false, reg, reg * 8u);
		}
	}
	e.Gpr(false, RCX, RCX * 8u);
	const size_t at = e.bytes.size();
	e.bytes.insert(e.bytes.end(), instruction.begin(), instruction.end());
	e.Put({0x48, 0x87, 0x0c, 0x24}); // xchg [rsp],rcx
	for (uint8_t reg = 0; reg < 16; reg++) {
		if (reg != RCX && reg != RSP) {
			e.Gpr(true, reg, reg * 8u);
		}
	}
	e.Put({0x58});                   // pop rax: the tested RCX
	e.Put({0x48, 0x89, 0x41, 0x08}); // mov [rcx+8],rax
	e.Put({0x9c, 0x58});             // pushfq; pop rax: nothing since the instruction changed them
	e.Put({0x48, 0x89, 0x81});       // mov [rcx+flags_out],rax
	e.Put32(static_cast<uint32_t>(offsetof(State, flags_out)));
	for (uint8_t i = 0; i < 16; i++) {
		if (avx512) {
			e.Zmm(true, i, zmm_offset + i * 64u);
		} else {
			e.Ymm(true, i, zmm_offset + i * 64u);
		}
	}
	for (uint8_t i = 6; i < 16; i++) {
		e.Ymm(false, i, saved_offset + (i - 6u) * 32u);
	}
	e.Put({0xc5, 0xf8, 0x77});                                                       // vzeroupper
	e.Put({0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5d, 0x41, 0x5c, 0x5f, 0x5e, 0x5d, 0x5b}); // pop r15..rbx
	e.Put({0xc3});
	return at;
}

uint64_t g_seed = 0x9e3779b97f4a7c15ull;
uint64_t Random() {
	g_seed ^= g_seed << 13;
	g_seed ^= g_seed >> 7;
	g_seed ^= g_seed << 17;
	return g_seed;
}

struct NativeCase {
	const char* name;
	// The instruction's bytes for an effective address `target`, the instruction placed at
	// `at`; fills the registers of the memory operand.
	std::function<std::vector<uint8_t>(State& state, uint64_t target, uint64_t at)> build;
	int64_t offset;         // Of the load in the test page (may be negative or near the end).
	bool    expect_served;  // Else the handler must fall back.
	bool    store = false;  // A store: the page's bytes afterwards are compared too.
};

using Bytes = std::vector<uint8_t>;

// base register <- target - displacement
NativeCase Based(const char* name, Bytes code, uint8_t base, int64_t disp, int64_t offset = 0x340,
                 bool served = true) {
	return {name,
	        [code, base, disp](State& state, uint64_t target, uint64_t) {
		        state.gpr[base] = target - static_cast<uint64_t>(disp);
		        return code;
	        },
	        offset, served};
}

NativeCase Indexed(const char* name, Bytes code, uint8_t base, uint8_t index, uint8_t scale,
                   int64_t disp, int64_t offset = 0x340) {
	return {name,
	        [code, base, index, scale, disp](State& state, uint64_t target, uint64_t) {
		        state.gpr[index] = 0x25;
		        state.gpr[base]  = target - static_cast<uint64_t>(disp) - 0x25ull * scale;
		        return code;
	        },
	        offset, true};
}

// A RIP-relative operand: the displacement is the four bytes before the last `tail` bytes of
// `code` (an immediate, if any).
NativeCase RipRelative(const char* name, Bytes code, size_t tail = 0) {
	return {name,
	        [code, tail](State&, uint64_t target, uint64_t at) {
		        auto       bytes = code;
		        const auto disp  = static_cast<int64_t>(target) - static_cast<int64_t>(at + bytes.size());
		        const auto d32   = static_cast<uint32_t>(static_cast<int32_t>(disp));
		        for (int i = 0; i < 4; i++) {
			        bytes[bytes.size() - tail - 4 + i] = static_cast<uint8_t>(d32 >> (8 * i));
		        }
		        return bytes;
	        },
	        0x340, true};
}

NativeCase Stored(NativeCase test) {
	test.store = true;
	return test;
}

// A compare whose register operand holds what the memory operand holds (ZF), or that minus
// `delta`. `width` bytes of the register are set; the rest stays random.
NativeCase BasedEqual(const char* name, Bytes code, uint8_t base, uint8_t other, uint8_t width,
                      uint64_t delta, int64_t offset = 0x340) {
	return {name,
	        [code, base, other, width, delta](State& state, uint64_t target, uint64_t) {
		        state.gpr[base] = target;
		        uint64_t value  = 0;
		        std::memcpy(&value, reinterpret_cast<const void*>(target), width);
		        value -= delta;
		        std::memcpy(&state.gpr[other], &value, width);
		        return code;
	        },
	        offset, true};
}

std::vector<NativeCase> NativeCases() {
	std::vector<NativeCase> c;
	// The evidence table.
	c.push_back(Based("mov rsi,[r15+10h]", {0x49, 0x8b, 0x77, 0x10}, R15, 0x10));
	c.push_back(Indexed("mov r15,[rax+rcx*8]", {0x4c, 0x8b, 0x3c, 0xc8}, RAX, RCX, 8, 0));
	c.push_back(Based("vmovntdqa xmm0,[rbx]", {0xc4, 0xe2, 0x79, 0x2a, 0x03}, RBX, 0));
	c.push_back(Based("mov ecx,[rax+0ch]", {0x8b, 0x48, 0x0c}, RAX, 0x0c));
	c.push_back(Based("mov rcx,[rcx+10h]", {0x48, 0x8b, 0x49, 0x10}, RCX, 0x10));
	c.push_back(Based("vmovdqu xmm0,[rsi]", {0xc5, 0xfa, 0x6f, 0x06}, RSI, 0, 0x343));
	c.push_back(Based("vmovq xmm0,[rsi+8]", {0xc5, 0xfa, 0x7e, 0x46, 0x08}, RSI, 8));
	c.push_back(Based("mov r15d,[rax+8]", {0x44, 0x8b, 0x78, 0x08}, RAX, 8));
	c.push_back(Based("mov eax,[r15+4]", {0x41, 0x8b, 0x47, 0x04}, R15, 4));
	c.push_back(Based("mov rdx,[rdx+10h]", {0x48, 0x8b, 0x52, 0x10}, RDX, 0x10));
	c.push_back(Based("mov eax,[r14]", {0x41, 0x8b, 0x06}, R14, 0));
	c.push_back(Based("mov r14d,[rdi+4]", {0x44, 0x8b, 0x77, 0x04}, RDI, 4));
	c.push_back(Indexed("mov edx,[rsi+r14*4]", {0x42, 0x8b, 0x14, 0xb6}, RSI, R14, 4, 0));
	// General-purpose forms.
	c.push_back(Based("mov al,[rbx]", {0x8a, 0x03}, RBX, 0));
	c.push_back(Based("mov sil,[rbx]", {0x40, 0x8a, 0x33}, RBX, 0));
	c.push_back(Based("mov r9b,[rbx]", {0x44, 0x8a, 0x0b}, RBX, 0));
	c.push_back(Based("mov ax,[rbx]", {0x66, 0x8b, 0x03}, RBX, 0));
	c.push_back(Based("mov r10w,[rbx]", {0x66, 0x44, 0x8b, 0x13}, RBX, 0));
	c.push_back(Based("mov rax,[r12]", {0x49, 0x8b, 0x04, 0x24}, R12, 0));
	c.push_back(Based("mov rax,[r13+0]", {0x49, 0x8b, 0x45, 0x00}, R13, 0));
	c.push_back(Based("movzx eax,byte [rbx]", {0x0f, 0xb6, 0x03}, RBX, 0));
	c.push_back(Based("movzx eax,word [rbx]", {0x0f, 0xb7, 0x03}, RBX, 0));
	c.push_back(Based("movzx rax,byte [rbx]", {0x48, 0x0f, 0xb6, 0x03}, RBX, 0));
	c.push_back(Based("movzx rax,word [rbx]", {0x48, 0x0f, 0xb7, 0x03}, RBX, 0));
	c.push_back(Based("movzx ax,byte [rbx]", {0x66, 0x0f, 0xb6, 0x03}, RBX, 0));
	c.push_back(Based("movsx eax,byte [rbx]", {0x0f, 0xbe, 0x03}, RBX, 0));
	c.push_back(Based("movsx eax,word [rbx]", {0x0f, 0xbf, 0x03}, RBX, 0));
	c.push_back(Based("movsx rax,byte [rbx]", {0x48, 0x0f, 0xbe, 0x03}, RBX, 0));
	c.push_back(Based("movsx rax,word [rbx]", {0x48, 0x0f, 0xbf, 0x03}, RBX, 0));
	c.push_back(Based("movsx ax,byte [rbx]", {0x66, 0x0f, 0xbe, 0x03}, RBX, 0));
	c.push_back(Based("movsxd rax,dword [rbx]", {0x48, 0x63, 0x03}, RBX, 0));
	c.push_back(Based("movsxd eax,dword [rbx]", {0x63, 0x03}, RBX, 0));
	c.push_back(Indexed("mov eax,[rbx+rcx*2+7fh]", {0x8b, 0x44, 0x4b, 0x7f}, RBX, RCX, 2, 0x7f));
	c.push_back(Indexed("mov eax,[r13+r15*8+100h]", {0x43, 0x8b, 0x84, 0xfd, 0x00, 0x01, 0x00, 0x00}, R13, R15, 8, 0x100));
	c.push_back(Based("mov eax,[rbx-12345678h]", {0x8b, 0x83, 0x88, 0xa9, 0xcb, 0xed}, RBX, -0x12345678));
	c.push_back(RipRelative("mov eax,[rip+d32]", {0x8b, 0x05, 0, 0, 0, 0}));
	c.push_back(RipRelative("mov rax,[rip+d32]", {0x48, 0x8b, 0x05, 0, 0, 0, 0}));
	c.push_back(RipRelative("vmovdqu xmm1,[rip+d32]", {0xc5, 0xfa, 0x6f, 0x0d, 0, 0, 0, 0}));
	c.push_back(RipRelative("movdqu xmm2,[rip+d32]", {0xf3, 0x0f, 0x6f, 0x15, 0, 0, 0, 0}));
	// The ends of the page.
	c.push_back(Based("mov rax,[rbx] first qword of the page", {0x48, 0x8b, 0x03}, RBX, 0, 0));
	c.push_back(Based("mov rax,[rbx] last qword of the page", {0x48, 0x8b, 0x03}, RBX, 0, 4096 - 8));
	c.push_back(Based("mov al,[rbx] last byte of the page", {0x8a, 0x03}, RBX, 0, 4095));
	c.push_back(Based("vmovdqu ymm3,[rsi] last 32 bytes", {0xc5, 0xfe, 0x6f, 0x1e}, RSI, 0, 4096 - 32));
	c.push_back(Based("mov rax,[rbx] over the end of the page", {0x48, 0x8b, 0x03}, RBX, 0, 4096 - 4, false));
	c.push_back(Based("mov rax,[rbx] from the page before", {0x48, 0x8b, 0x03}, RBX, 0, -4, false));
	c.push_back(Based("vmovdqu xmm0,[rsi] over the end", {0xc5, 0xfa, 0x6f, 0x06}, RSI, 0, 4096 - 9, false));
	c.push_back(Based("vmovdqu xmm0,[rsi] from the page before", {0xc5, 0xfa, 0x6f, 0x06}, RSI, 0, -9, false));
	// Vector forms, legacy SSE: bits above 127 stay.
	c.push_back(Based("movdqu xmm0,[rsi]", {0xf3, 0x0f, 0x6f, 0x06}, RSI, 0, 0x343));
	c.push_back(Based("movdqa xmm0,[rsi]", {0x66, 0x0f, 0x6f, 0x06}, RSI, 0));
	c.push_back(Based("movups xmm0,[rsi]", {0x0f, 0x10, 0x06}, RSI, 0, 0x343));
	c.push_back(Based("movaps xmm0,[rsi]", {0x0f, 0x28, 0x06}, RSI, 0));
	c.push_back(Based("movupd xmm0,[rsi]", {0x66, 0x0f, 0x10, 0x06}, RSI, 0, 0x343));
	c.push_back(Based("movapd xmm0,[rsi]", {0x66, 0x0f, 0x28, 0x06}, RSI, 0));
	c.push_back(Based("lddqu xmm0,[rsi]", {0xf2, 0x0f, 0xf0, 0x06}, RSI, 0, 0x343));
	c.push_back(Based("movntdqa xmm0,[rbx]", {0x66, 0x0f, 0x38, 0x2a, 0x03}, RBX, 0));
	c.push_back(Based("movq xmm0,[rsi+8]", {0xf3, 0x0f, 0x7e, 0x46, 0x08}, RSI, 8));
	c.push_back(Based("movq xmm0,qword [rsi] (66 REX.W 6E)", {0x66, 0x48, 0x0f, 0x6e, 0x06}, RSI, 0));
	c.push_back(Based("movd xmm0,dword [rsi]", {0x66, 0x0f, 0x6e, 0x06}, RSI, 0));
	c.push_back(Based("movss xmm0,[rsi]", {0xf3, 0x0f, 0x10, 0x06}, RSI, 0));
	c.push_back(Based("movsd xmm0,[rsi]", {0xf2, 0x0f, 0x10, 0x06}, RSI, 0));
	c.push_back(Indexed("movdqu xmm15,[r15+rax*2]", {0xf3, 0x45, 0x0f, 0x6f, 0x3c, 0x47}, R15, RAX, 2, 0));
	c.push_back(Based("movdqu xmm6,[rsi]", {0xf3, 0x0f, 0x6f, 0x36}, RSI, 0));
	// Vector forms, VEX.128: bits above 127 become zero.
	c.push_back(Based("vmovdqa xmm0,[rsi]", {0xc5, 0xf9, 0x6f, 0x06}, RSI, 0));
	c.push_back(Based("vmovups xmm0,[rsi]", {0xc5, 0xf8, 0x10, 0x06}, RSI, 0, 0x343));
	c.push_back(Based("vmovaps xmm0,[rsi]", {0xc5, 0xf8, 0x28, 0x06}, RSI, 0));
	c.push_back(Based("vmovupd xmm0,[rsi]", {0xc5, 0xf9, 0x10, 0x06}, RSI, 0, 0x343));
	c.push_back(Based("vlddqu xmm0,[rsi]", {0xc5, 0xfb, 0xf0, 0x06}, RSI, 0, 0x343));
	c.push_back(Based("vmovd xmm0,dword [rsi]", {0xc5, 0xf9, 0x6e, 0x06}, RSI, 0));
	c.push_back(Based("vmovq xmm0,qword [rsi] (W1 6E)", {0xc4, 0xe1, 0xf9, 0x6e, 0x06}, RSI, 0));
	c.push_back(Based("vmovss xmm0,[rsi]", {0xc5, 0xfa, 0x10, 0x06}, RSI, 0));
	c.push_back(Based("vmovsd xmm0,[rsi]", {0xc5, 0xfb, 0x10, 0x06}, RSI, 0));
	c.push_back(Based("vmovdqu xmm8,[rsi]", {0xc5, 0x7a, 0x6f, 0x06}, RSI, 0, 0x343));
	c.push_back(Based("vmovdqu xmm0,[r15]", {0xc4, 0xc1, 0x7a, 0x6f, 0x07}, R15, 0, 0x343));
	c.push_back(Indexed("vmovdqu xmm13,[r12+r9*8+40h]", {0xc4, 0x01, 0x7a, 0x6f, 0x6c, 0xcc, 0x40}, R12, R9, 8, 0x40));
	// Vector forms, VEX.256.
	c.push_back(Based("vmovdqu ymm0,[rsi]", {0xc5, 0xfe, 0x6f, 0x06}, RSI, 0, 0x343));
	c.push_back(Based("vmovdqa ymm0,[rsi]", {0xc5, 0xfd, 0x6f, 0x06}, RSI, 0));
	c.push_back(Based("vmovups ymm0,[rsi]", {0xc5, 0xfc, 0x10, 0x06}, RSI, 0, 0x343));
	c.push_back(Based("vmovaps ymm9,[rsi]", {0xc5, 0x7c, 0x28, 0x0e}, RSI, 0));
	c.push_back(Based("vmovntdqa ymm0,[rbx]", {0xc4, 0xe2, 0x7d, 0x2a, 0x03}, RBX, 0));
	// CMP and TEST: the flags the processor sets. The memory and the registers are random; the
	// offsets differ so that the operands do.
	c.push_back(Based("cmp dword [r14],0", {0x41, 0x83, 0x3e, 0x00}, R14, 0));
	c.push_back(Based("cmp eax,[rbx]", {0x3b, 0x03}, RBX, 0, 0x344));
	c.push_back(Based("cmp [rbx],eax", {0x39, 0x03}, RBX, 0, 0x348));
	c.push_back(Based("cmp [rbx],r9b", {0x44, 0x38, 0x0b}, RBX, 0, 0x34d));
	c.push_back(Based("cmp sil,[rbx]", {0x40, 0x3a, 0x33}, RBX, 0, 0x351));
	c.push_back(Based("cmp [rbx],dx", {0x66, 0x39, 0x13}, RBX, 0, 0x356));
	c.push_back(Based("cmp r10,[rbx+8]", {0x4c, 0x3b, 0x53, 0x08}, RBX, 8, 0x358));
	c.push_back(Based("cmp [rbx],r11", {0x4c, 0x39, 0x1b}, RBX, 0, 0x360));
	c.push_back(Based("cmp byte [rbx],7fh", {0x80, 0x3b, 0x7f}, RBX, 0, 0x369));
	c.push_back(Based("cmp byte [rbx],80h", {0x80, 0x3b, 0x80}, RBX, 0, 0x36a));
	c.push_back(Based("cmp word [rbx],1234h", {0x66, 0x81, 0x3b, 0x34, 0x12}, RBX, 0, 0x36c));
	c.push_back(Based("cmp dword [rbx],12345678h", {0x81, 0x3b, 0x78, 0x56, 0x34, 0x12}, RBX, 0, 0x370));
	c.push_back(Based("cmp dword [rbx],-1", {0x83, 0x3b, 0xff}, RBX, 0, 0x374));
	c.push_back(Based("cmp qword [rbx],-2", {0x48, 0x83, 0x3b, 0xfe}, RBX, 0, 0x378));
	c.push_back(Based("cmp qword [rbx],-80000000h", {0x48, 0x81, 0x3b, 0x00, 0x00, 0x00, 0x80}, RBX, 0, 0x380));
	c.push_back(RipRelative("cmp dword [rip+disp],5", {0x83, 0x3d, 0, 0, 0, 0, 0x05}, 1));
	c.push_back(BasedEqual("cmp [rbx],eax (equal)", {0x39, 0x03}, RBX, RAX, 4, 0));
	c.push_back(BasedEqual("cmp [rbx],eax (memory = reg + 1)", {0x39, 0x03}, RBX, RAX, 4, 1));
	c.push_back(BasedEqual("cmp eax,[rbx] (reg = memory + 1)", {0x3b, 0x03}, RBX, RAX, 4, ~uint64_t {0}));
	c.push_back(BasedEqual("cmp [rbx],r11 (equal)", {0x4c, 0x39, 0x1b}, RBX, R11, 8, 0, 0x388));
	c.push_back(BasedEqual("cmp [rbx],r9b (equal)", {0x44, 0x38, 0x0b}, RBX, R9, 1, 0, 0x391));
	c.push_back(BasedEqual("cmp [rbx],dx (memory = reg + 10h)", {0x66, 0x39, 0x13}, RBX, RDX, 2, 0x10, 0x392));
	c.push_back(Based("test [rbx],eax", {0x85, 0x03}, RBX, 0, 0x394));
	c.push_back(Based("test [rbx],cl", {0x84, 0x0b}, RBX, 0, 0x399));
	c.push_back(Based("test [rbx],r11", {0x4c, 0x85, 0x1b}, RBX, 0, 0x3a0));
	c.push_back(Based("test byte [rbx],1", {0xf6, 0x03, 0x01}, RBX, 0, 0x3a9));
	c.push_back(Based("test word [rbx],8000h", {0x66, 0xf7, 0x03, 0x00, 0x80}, RBX, 0, 0x3aa));
	c.push_back(Based("test dword [rbx],80000000h", {0xf7, 0x03, 0x00, 0x00, 0x00, 0x80}, RBX, 0, 0x3ac));
	c.push_back(Based("test qword [rbx],-1", {0x48, 0xf7, 0x03, 0xff, 0xff, 0xff, 0xff}, RBX, 0, 0x3b0));
	c.push_back(Based("test dword [rbx],0", {0xf7, 0x03, 0x00, 0x00, 0x00, 0x00}, RBX, 0, 0x3b8));
	// Stores: the bytes the processor writes, and nothing else.
	c.push_back(Stored(Based("mov [rbx+8],rax", {0x48, 0x89, 0x43, 0x08}, RBX, 8)));
	c.push_back(Stored(Based("mov [rsi],ecx", {0x89, 0x0e}, RSI, 0, 0x344)));
	c.push_back(Stored(Based("mov [rbx],r9b", {0x44, 0x88, 0x0b}, RBX, 0, 0x34d)));
	c.push_back(Stored(Based("mov [rbx],dx", {0x66, 0x89, 0x13}, RBX, 0, 0x356)));
	c.push_back(Stored(Indexed("mov [rax+rcx*8],r15", {0x4c, 0x89, 0x3c, 0xc8}, RAX, RCX, 8, 0)));
	c.push_back(Stored(RipRelative("mov [rip+disp],eax", {0x89, 0x05, 0, 0, 0, 0})));
	c.push_back(Stored(Based("mov byte [rbx],7fh", {0xc6, 0x03, 0x7f}, RBX, 0, 0x369)));
	c.push_back(Stored(Based("mov word [rbx],1234h", {0x66, 0xc7, 0x03, 0x34, 0x12}, RBX, 0, 0x36c)));
	c.push_back(Stored(Based("mov dword [rbx],12345678h", {0xc7, 0x03, 0x78, 0x56, 0x34, 0x12}, RBX, 0, 0x370)));
	c.push_back(Stored(Based("mov qword [rbx],-2", {0x48, 0xc7, 0x03, 0xfe, 0xff, 0xff, 0xff}, RBX, 0, 0x378)));
	c.push_back(Stored(Based("movnti [rbx],eax", {0x0f, 0xc3, 0x03}, RBX, 0, 0x380)));
	c.push_back(Stored(Based("movnti [rbx],r8", {0x4c, 0x0f, 0xc3, 0x03}, RBX, 0, 0x388)));
	c.push_back(Stored(Based("mov [rbx],rax (last qword of the page)", {0x48, 0x89, 0x03}, RBX, 0, 0xff8)));
	c.push_back(Stored(Based("movdqu [rsi],xmm9", {0xf3, 0x44, 0x0f, 0x7f, 0x0e}, RSI, 0, 0x343)));
	c.push_back(Stored(Based("movaps [rsi],xmm1", {0x0f, 0x29, 0x0e}, RSI, 0)));
	c.push_back(Stored(Based("movups [rsi],xmm12", {0x44, 0x0f, 0x11, 0x26}, RSI, 0, 0x345)));
	c.push_back(Stored(Based("movntdq [rsi],xmm2", {0x66, 0x0f, 0xe7, 0x16}, RSI, 0)));
	c.push_back(Stored(Based("movntps [rsi],xmm2", {0x0f, 0x2b, 0x16}, RSI, 0)));
	c.push_back(Stored(Based("vmovdqu [rsi],xmm3", {0xc5, 0xfa, 0x7f, 0x1e}, RSI, 0, 0x343)));
	c.push_back(Stored(Based("vmovdqu [rsi],ymm3", {0xc5, 0xfe, 0x7f, 0x1e}, RSI, 0, 0x343)));
	c.push_back(Stored(Based("vmovdqa [rsi],ymm3", {0xc5, 0xfd, 0x7f, 0x1e}, RSI, 0)));
	c.push_back(Stored(Based("vmovaps [rsi],ymm9", {0xc5, 0x7c, 0x29, 0x0e}, RSI, 0)));
	c.push_back(Stored(Based("vmovupd [rsi],ymm12", {0xc5, 0x7d, 0x11, 0x26}, RSI, 0, 0x347)));
	c.push_back(Stored(Based("vmovntdq [rsi],ymm2", {0xc5, 0xfd, 0xe7, 0x16}, RSI, 0)));
	c.push_back(Stored(Based("movd [rsi],xmm5", {0x66, 0x0f, 0x7e, 0x2e}, RSI, 0, 0x341)));
	c.push_back(Stored(Based("movq [rsi],xmm5", {0x66, 0x0f, 0xd6, 0x2e}, RSI, 0, 0x341)));
	c.push_back(Stored(Based("vmovd [rsi],xmm5", {0xc5, 0xf9, 0x7e, 0x2e}, RSI, 0, 0x341)));
	c.push_back(Stored(Based("vmovq [rsi],xmm5", {0xc5, 0xf9, 0xd6, 0x2e}, RSI, 0, 0x341)));
	c.push_back(Stored(Based("movss [rsi],xmm5", {0xf3, 0x0f, 0x11, 0x2e}, RSI, 0, 0x341)));
	c.push_back(Stored(Based("movsd [rsi],xmm5", {0xf2, 0x0f, 0x11, 0x2e}, RSI, 0, 0x341)));
	c.push_back(Stored(Based("vmovss [rsi],xmm13", {0xc5, 0x7a, 0x11, 0x2e}, RSI, 0, 0x341)));
	c.push_back(Stored(Based("vmovsd [rsi],xmm5", {0xc5, 0xfb, 0x11, 0x2e}, RSI, 0, 0x341)));
	// Not stores: the handler must leave them to the ordinary path.
	c.push_back(Stored(Based("add [rbx],eax", {0x01, 0x03}, RBX, 0, 0x340, false)));
	c.push_back(Stored(Based("xchg [rbx],eax", {0x87, 0x03}, RBX, 0, 0x340, false)));
	c.push_back(Stored(Based("and dword [rbx],0fh", {0x83, 0x23, 0x0f}, RBX, 0, 0x340, false)));
	c.push_back(Stored(Based("inc dword [rbx]", {0xff, 0x03}, RBX, 0, 0x340, false)));
	c.push_back(Stored(Based("mov [rbx],ah", {0x88, 0x23}, RBX, 0, 0x340, false)));
	c.push_back(Stored(Based("mov [rbx],rax (over the end of the page)", {0x48, 0x89, 0x03}, RBX, 0, 0xffc, false)));
	// Not loads: the handler must leave them to the ordinary path.
	c.push_back(Based("and eax,[rbx+18h]", {0x23, 0x43, 0x18}, RBX, 0x18, 0x340, false));
	c.push_back(Based("mov ah,[rbx]", {0x8a, 0x23}, RBX, 0, 0x340, false));
	c.push_back(Based("add eax,[rbx]", {0x03, 0x03}, RBX, 0, 0x340, false));
	c.push_back(Based("rep mov eax,[rbx]", {0xf3, 0x8b, 0x03}, RBX, 0, 0x340, false));
	c.push_back(Based("vpaddd xmm0,xmm0,[rsi]", {0xc5, 0xf9, 0xfe, 0x06}, RSI, 0, 0x340, false));
	return c;
}

using Stub = void (*)(State*);

void FillState(State& state) {
	for (auto& value: state.gpr) {
		value = Random();
	}
	for (auto& reg: state.zmm) {
		for (auto& byte: reg) {
			byte = static_cast<uint8_t>(Random() >> 24);
		}
	}
	std::memset(state.saved, 0, sizeof(state.saved));
	// Random status flags; IF and the always-one bit as a thread has them.
	state.flags_in  = (Random() & StatusFlags) | 0x202;
	state.flags_out = 0;
}

// One run of the stub. `protect`: the test page is no-access and the handler serves; else the
// instruction runs on the processor alone (`writable` for a store).
void RunStub(State& state, bool protect, bool writable = false) {
	auto& n = g_native;
	DWORD old = 0;
	VirtualProtect(n.page, 4096,
	               protect ? PAGE_NOACCESS : writable ? PAGE_READWRITE : PAGE_READONLY, &old);
	reinterpret_cast<Stub>(n.code)(&state);
	VirtualProtect(n.page, 4096, PAGE_READWRITE, &old);
}

void RunNativeCases() {
	auto& n = g_native;
	n.avx512 = (GetEnabledXStateFeatures() & XSTATE_MASK_AVX512) == XSTATE_MASK_AVX512;
	if ((GetEnabledXStateFeatures() & XSTATE_MASK_AVX) == 0) {
		std::printf("native: AVX is not enabled on this host; part 2 skipped\n");
		return;
	}
	n.region = static_cast<uint8_t*>(
	    VirtualAlloc(nullptr, 4 * 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
	if (n.region == nullptr) {
		Check(false, "native", "VirtualAlloc");
		return;
	}
	n.code   = n.region;
	n.before = n.region + 4096;
	n.page   = n.region + 2 * 4096;
	n.after  = n.region + 3 * 4096;
	DWORD old = 0;
	VirtualProtect(n.code, 4096, PAGE_EXECUTE_READWRITE, &old);
	for (size_t i = 0; i < 3 * 4096; i++) {
		n.before[i] = static_cast<uint8_t>(Random() >> 32);
	}
	std::memcpy(n.shadow, n.page, 4096);
	void* handler = AddVectoredExceptionHandler(1, NativeHandler);

	int cases = 0, served = 0, fallbacks = 0;
	int flag_runs = 0, store_runs = 0, test_runs = 0, test_af_set = 0;
	std::vector<uint8_t> page_before(4096), page_direct(4096);
	for (const auto& test: NativeCases()) {
		for (int upper = 0; upper < 2; upper++) {
			// upper 0: the registers' upper halves hold data; 1: vzeroupper ran before the load.
			const bool zero_upper = upper == 1;
			const auto name = std::string(test.name) + (zero_upper ? " [clean upper]" : " [dirty upper]");
			State initial;
			FillState(initial);
			const uint64_t target = reinterpret_cast<uint64_t>(n.page) + test.offset;
			// The instruction's place is known only once the stub is laid out, and its bytes
			// (RIP-relative) depend on its place: lay out twice.
			Emitter probe;
			const auto at_offset = BuildStub(probe, test.build(initial, target, 0), n.avx512, zero_upper);
			const uint64_t at = reinterpret_cast<uint64_t>(n.code) + at_offset;
			const auto instruction = test.build(initial, target, at);
			Emitter emitter;
			(void)BuildStub(emitter, instruction, n.avx512, zero_upper);
			if (emitter.bytes.size() > 4096) {
				Check(false, name, "stub too long");
				continue;
			}
			std::memcpy(n.code, emitter.bytes.data(), emitter.bytes.size());
			FlushInstructionCache(GetCurrentProcess(), n.code, emitter.bytes.size());
			n.instruction = at;
			n.length      = static_cast<uint8_t>(instruction.size());
			n.store       = test.store;
			Load       decoded;
			const bool compare = Decode(instruction.data(), instruction.size(), at, initial.gpr,
			                            decoded) == Refusal::None &&
			                     decoded.target == Target::Flags;

			// A store changes the page: the processor's run starts from the same bytes as the
			// handler's, and the page is put back afterwards.
			std::memcpy(page_before.data(), n.page, 4096);
			State direct = initial;
			RunStub(direct, false, test.store);
			if (test.store) {
				std::memcpy(page_direct.data(), n.page, 4096);
				std::memcpy(n.page, page_before.data(), 4096);
			}
			const int served_before = n.served, fallbacks_before = n.fallbacks;
			State handled = initial;
			RunStub(handled, true);
			cases++;
			const bool was_served = n.served == served_before + 1 && n.fallbacks == fallbacks_before;
			// An instruction that reads and writes its memory may fault for the read first and
			// for the write afterwards: both fall back.
			const bool fell_back = n.served == served_before &&
			                       (test.store ? n.fallbacks > fallbacks_before
			                                   : n.fallbacks == fallbacks_before + 1);
			// A VEX.256 load into registers whose upper halves are in their initial state: the
			// context has no AVX component to write, and the handler must fall back.
			if (test.expect_served) {
				if (!was_served && !fell_back) {
					Check(false, name, "neither served once nor fell back once");
				}
				served += was_served ? 1 : 0;
				fallbacks += fell_back ? 1 : 0;
				if (fell_back) {
					std::printf("note %-44s fell back (%s)\n", name.c_str(),
					            n.last_refusal != Refusal::None ? RefusalName(n.last_refusal)
					                                            : "context or place");
				}
			} else {
				Check(fell_back, name, "must fall back to the ordinary path");
				fallbacks += fell_back ? 1 : 0;
			}
			bool same = true;
			if (test.store) {
				// Served: the handler's bytes are in the shadow and the page is untouched. Not
				// served: the instruction stored into the page itself.
				store_runs++;
				const uint8_t* result = was_served ? n.shadow : n.page;
				if (std::memcmp(result, page_direct.data(), 4096) != 0) {
					same = false;
					for (size_t i = 0; i < 4096; i++) {
						if (result[i] != page_direct[i]) {
							std::printf("FAIL %-44s byte 0x%zx of the page: processor %02x handler %02x\n",
							            name.c_str(), i, page_direct[i], result[i]);
							break;
						}
					}
				}
				if (was_served && std::memcmp(n.page, page_before.data(), 4096) != 0) {
					same = false;
					std::printf("FAIL %-44s a served store changed the protected page\n", name.c_str());
				}
				std::memcpy(n.page, page_before.data(), 4096);
				std::memcpy(n.shadow, page_before.data(), 4096);
			}
			// The status flags. TEST leaves AF undefined: it is compared apart and reported.
			const bool     logical = compare && decoded.logical;
			const uint64_t mask    = logical ? StatusFlags & ~uint64_t {0x10} : uint64_t {StatusFlags};
			flag_runs += compare ? 1 : 0;
			if (logical) {
				test_runs++;
				test_af_set += (direct.flags_out & 0x10) != 0 ? 1 : 0;
			}
			if ((direct.flags_out & mask) != (handled.flags_out & mask)) {
				same = false;
				std::printf("FAIL %-44s flags: before %03" PRIx64 " processor %03" PRIx64
				            " handler %03" PRIx64 "\n",
				            name.c_str(), initial.flags_in & StatusFlags,
				            direct.flags_out & StatusFlags, handled.flags_out & StatusFlags);
			}
			if (!compare && (direct.flags_out & StatusFlags) != (initial.flags_in & StatusFlags) &&
			    test.expect_served) {
				same = false;
				std::printf("FAIL %-44s a load or store changed the flags on the processor\n",
				            name.c_str());
			}
			for (uint8_t reg = 0; reg < 16; reg++) {
				if (reg != RSP && direct.gpr[reg] != handled.gpr[reg]) {
					same = false;
					std::printf("FAIL %-44s gpr %u: processor %016" PRIx64 " handler %016" PRIx64 "\n",
					            name.c_str(), reg, direct.gpr[reg], handled.gpr[reg]);
				}
			}
			const size_t width = n.avx512 ? 64 : 32;
			for (uint8_t reg = 0; reg < 16; reg++) {
				if (std::memcmp(direct.zmm[reg], handled.zmm[reg], width) != 0) {
					same = false;
					std::printf("FAIL %-44s vector register %u differs:\n  processor", name.c_str(), reg);
					for (size_t i = 0; i < width; i++) {
						std::printf("%s%02x", i % 16 == 0 ? " " : "", direct.zmm[reg][i]);
					}
					std::printf("\n  handler  ");
					for (size_t i = 0; i < width; i++) {
						std::printf("%s%02x", i % 16 == 0 ? " " : "", handled.zmm[reg][i]);
					}
					std::printf("\n");
				}
			}
			g_checks++;
			if (!same) {
				g_failures++;
			}
		}
	}
	RemoveVectoredExceptionHandler(handler);
	VirtualFree(n.region, 0, MEM_RELEASE);
	std::printf("native: %d runs (%s state compared), %d served by the handler, %d fell back; "
	            "exception context: CONTEXT_XSTATE=%d feature mask=0x%" PRIx64
	            " (enabled on this host 0x%" PRIx64 ")\n",
	            cases, n.avx512 ? "ZMM0-15" : "YMM0-15", served, fallbacks, n.xstate_flag ? 1 : 0,
	            n.xstate_mask, static_cast<uint64_t>(GetEnabledXStateFeatures()));
	std::printf("native: refusals seen by the handler: decode=%d place=%d context=%d\n",
	            n.refused_decode, n.refused_place, n.refused_context);
	std::printf("native: %d compare runs with the processor's flags, %d store runs with the "
	            "processor's bytes; AF after TEST (undefined; the handler clears it) was set by "
	            "this processor in %d of %d runs\n",
	            flag_runs, store_runs, test_af_set, test_runs);
	Check(served > 0, "native", "the handler served nothing");
}

#endif // _WIN32

} // namespace

int main() {
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	RunDecodeCases();
	RunStoreCases();
	std::printf("decode: %d checks, %d failures\n", g_checks, g_failures);
#if defined(_WIN32)
	RunNativeCases();
#endif
	std::printf("guest load decoder: %d checks, %d failures\n", g_checks, g_failures);
	return g_failures == 0 ? 0 : 1;
}
