#!/bin/bash
# makes the blocks of machine code with which the nets run on processors (blob.c), one for each kind; about 5 seconds each. On x64 Linux with gcc 12 or newer, on Arm with gcc 13 or newer:
#   make_block.sh FOLDER [arm64 | avx2 | avxvnni | avx512 ...]      SRC=file: another source with such a table;  OPTIONS=...: more options for the compiler;  CROSS=x86_64-linux-gnu-: compiler and tools for another processor (tools/x64 has them, see tests/x64_here.sh)
set -e; here="$(cd "$(dirname "$0")" && pwd)"; out=$1; shift; t=$(mktemp -d); trap 'rm -f $t/b.o $t/b.elf $t/b.ld $t/b.txt; rmdir $t' EXIT; CC=${CC:-${CROSS}gcc}
cat > $t/b.ld <<X
SECTIONS { . = 0; .blob : { *(.head) *(.text .text.*) . = ALIGN(4096); *(.rodata .rodata.* .data.rel.ro .data.rel.ro.*) . = ALIGN(64); } blob_end = .; .changeable : { *(.data .data.* .bss .bss.* COMMON) } .got : { *(.got .got.*) } .linker : { *(.dynsym) *(.dynstr) *(.hash) *(.gnu.hash) *(.dynamic) *(.rela.*) } /DISCARD/ : { *(.eh_frame*) *(.note*) *(.comment*) } }
ASSERT(ADDR(.blob) == 0, "the code finds its constants relative to pages of 4096 bytes, so the block must begin at one")
X
for kind in "$@"; do case $kind in arm64) o="-march=armv8.6-a+fp16fml -mtune=neoverse-v2";; avx2) o="-mno-red-zone -march=haswell";; avxvnni) o="-mno-red-zone -march=alderlake";; avx512) o="-mno-red-zone -march=haswell -mtune=znver4 -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni";; *) echo "unknown: $kind"; exit 1;; esac
$CC -DBLOB -O3 $o $OPTIONS -fno-math-errno -ffp-contract=fast -fPIC -fvisibility=hidden -ffreestanding -fno-stack-protector -fstack-clash-protection -fno-asynchronous-unwind-tables -c -o $t/b.o "${SRC:-$here/blob.c}"
${CROSS}ld -shared -Bsymbolic --no-undefined -T $t/b.ld -o $t/b.elf $t/b.o 2> >(grep -v 'RWX permissions' >&2)
[ "$(${CROSS}readelf -rW $t/b.elf 2>/dev/null | grep -c '^[0-9a-f]\{8,\}')" = 0 ] || { echo "places in the code depend on its address:"; ${CROSS}readelf -rW $t/b.elf | head -8; exit 1; }
[ -z "$(${CROSS}readelf -SW $t/b.elf 2>/dev/null | grep changeable | awk '$0 !~ / 000000 00 /')" ] || { echo "the block has changeable data:"; ${CROSS}readelf -SW $t/b.elf | grep changeable; exit 1; }
# On Windows nothing may stand below the stack pointer (-mno-red-zone), and a function of Windows must be called, not jumped to (another source, SRC, may have tables of jumps)
[ $kind = arm64 ] || { ${CROSS}objdump -d -j .text $t/b.o > $t/b.txt; below=$(grep -v 'lea ' $t/b.txt | grep -cE -- '-0x[0-9a-f]+\(%rsp\)') || true; jumps=$(grep -cE 'jmp +\*%r' $t/b.txt) || true; [ -z "$SRC" ] || jumps=0; rm -f $t/b.txt; [ "$below$jumps" = 00 ] || { echo "not allowed on Windows: $below accesses below the stack pointer, $jumps jumps to a function"; exit 1; }; }
${CROSS}objcopy -O binary -j .blob $t/b.elf "$out/processor-$kind.bin"; echo "processor-$kind.bin: $(stat -c %s "$out/processor-$kind.bin") bytes"; done
