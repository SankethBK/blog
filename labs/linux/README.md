# Linux memory labs

Start with [Lab 2](../../content/posts/operating-systems/linux/labs/2026-07-25-kernel-lab-2-observing-page-cache.md) if you want to revisit the original page cache experiment. The new labs share [one C program](pages.c) and a [GDB helper](leaf.py).

| Lab | Guest argument | Question | Recorded run |
| --- | --- | --- | --- |
| [3](../../content/posts/operating-systems/linux/labs/2026-12-19-kernel-lab-3-residency.md) | `aliases` | Does a cached page need a present translation? | [Two virtual addresses](traces/aliases.txt) |
| [4](../../content/posts/operating-systems/linux/labs/2026-12-19-kernel-lab-4-private-file.md) | `private` | Does a discarded private write survive? | [Three readers](traces/private.txt) |
| [5](../../content/posts/operating-systems/linux/labs/2026-12-19-kernel-lab-5-fork.md) | `fork` | Which frame changes after a child writes? | [Forward walks](traces/fork.txt) |
| [6](../../content/posts/operating-systems/linux/labs/2026-12-19-kernel-lab-6-reverse-mapping.md) | `fork` | Which candidate VMAs still map the original frame? | [Reverse walks](traces/reverse.txt) |

## Run the userspace measurements

On Linux with procfs and CONFIG_PROC_PAGE_MONITOR, compile in this directory and run from a writable directory on a regular local filesystem. Each file experiment creates its own temporary file and immediately unlinks it. No global cache drop is needed.

```sh
gcc -O2 -g -Wall -Wextra -Werror pages.c -o pages
./pages aliases
./pages private
./pages fork
```

R is mincore residency, P is pagemap bit 63 (present), F is bit 61 (file or shared anonymous), and E is bit 56 (exclusive). See the [kernel's pagemap documentation](https://github.com/torvalds/linux/blob/v6.17-rc6/Documentation/admin-guide/mm/pagemap.rst). E is a snapshot with large-page caveats. The program checks contents and system calls while leaving kernel-dependent observations visible.

## Match the Buildroot run

We ran QEMU with 2 GiB of RAM, Linux 6.17.0-rc6 x86-64, four-level paging, 4 KiB base pages, KASLR off and transparent huge pages disabled. The latter explains the MADV_NOHUGEPAGE diagnostic. GCC 9.4 built the static binary. The ext2 filesystem lived on a loop device backed by a guest tmpfs file. This setup exercises file mappings without measuring physical disk performance.

On the Linux host, use the existing lab share. If starting from the repository, copy pages.c and leaf.py into the directory below first. A compiled copy and a blank ext2 image are already there on the lab host. To rebuild them in a fresh directory, run the following.

```sh
cd ~/kernel-lab/lab-programs/pages-03-06
gcc -static -O2 -g -Wall -Wextra -Werror pages.c -o pages
test ! -e lab.img && truncate -s 16M lab.img && mkfs.ext2 -q -F lab.img
```

Boot the existing Buildroot setup with the host share mounted at /mnt. For these runs we used a temporary copy of the launcher with the share restricted to the lab directory and the GDB stub bound to 127.0.0.1. With the usual full share, use the following in a fresh guest on the serial console (telnet localhost 4321 from the host).

```sh
D=/mnt/lab-programs/pages-03-06
mkdir -p /work
cp "$D/lab.img" /tmp/lab.img
mount -t ext2 -o loop /tmp/lab.img /work
cd /work
"$D/pages" aliases
"$D/pages" private
STEP=1 "$D/pages" fork
```

If sharing only the lab directory, set D=/mnt instead. Mount once per boot. Use STEP=1 with any mode to print addresses and wait for Enter at each measurement.

## Walk the page tables

In a second shell on the host, start GDB from the matching kernel build directory. Load the kernel helpers once, skipping the first source command if they already loaded automatically.

```text
cd ~/linux
gdb -q -nx vmlinux
(gdb) source vmlinux-gdb.py
(gdb) source ~/kernel-lab/lab-programs/pages-03-06/leaf.py
(gdb) target remote 127.0.0.1:1234
```

Connecting stops the guest. Substitute the live decimal PIDs and hexadecimal addresses in these examples from Lab 6. For fork, A is the printed base and B is base + 0x1000. For aliases, add 0x2000 to the first base and use the second unchanged. For private, use both bases unchanged.

```text
(gdb) lab-leaf 151 0x7fe02d213000
(gdb) lab-leaf 151 0x7fe02d214000
(gdb) lab-leaf 152 0x7fe02d213000
(gdb) p/x $lx_task_by_pid(151).mm->pgd
(gdb) p/x $lx_task_by_pid(152).mm->pgd
(gdb) lab-reverse 0x7f5d1
(gdb) lab-reverse 0x3513
(gdb) detach
```

At each pause, detach before pressing Enter in the guest. Reconnect with the same target command at the next pause. For Lab 6 take both PFNs from the parent's leaves at the “both alive, before store” stop. Repeat the reverse checks with those same PFNs at “both alive, after store”. The child exits after the next Enter.

Use lab-reverse only on the live, ordinary anonymous base pages in this experiment. The helper assumes the lab kernel's structure layout, direct map and vmemmap symbols, ordinary unencrypted x86-64 entries and a stopped VM. W is the leaf write bit. The saved traces combine guest output and GDB observations at each pause, with terminal noise and unrelated debugger stop locations removed. Each trace is a separate run.
