---
title: "Kernel Lab 5: Which Page Does fork() Copy?"
date: 2026-12-19T10:03:00+05:30
categories: ["operating systems", "linux"]
tags: ["fork","copy-on-write","page tables"]
---

[Lab 4]({{< relref "posts/operating-systems/linux/labs/2026-12-19-kernel-lab-4-private-file.md" >}}) gave a private file mapping a new frame on its first write. We could always ask the file for the original byte. This time we'll put `42` in anonymous memory and call `fork()`. There is no file to ask.

If a child writes `99` and the parent still sees `42`, have we proved copy-on-write? An eager copy of the entire address space at fork would give exactly the same values. We need a measurement **between fork and the store**.

## 1. Give the experiment a second page

We allocate two adjacent private anonymous pages. Each gets a real store before fork so neither depends on Linux's shared zero page.

```c
char *p = map_pages(-1, MAP_PRIVATE | MAP_ANONYMOUS, 2, 0);
p[0] = 42;
p[ps] = 7;
```

Here `ps` is 4096 bytes. Page B starts exactly one page after A. The child will only change A. If the kernel copies the entire two-page region, B's frame should change too.

The [program](https://github.com/sankethBK/blog/tree/main/labs/linux/pages.c) uses two pipes to hold both processes at useful points. Waiting for the child to exit before inspecting the parent would destroy the evidence of sharing.

```text
parent                              child
fork ─────────────────────────────► wait
sample both page tables
send one byte ────────────────────► read A and B
                                    store 99 into A
wait ◄───────────────────────────── send one byte
sample both page tables             wait
release child ────────────────────► exit
waitpid, sample parent
```

## 2. Follow the frames

We stopped the Buildroot guest and looked up each task by PID in GDB. From each task's `mm->pgd` we walked the page tables for `0x7f81f9caa000` and `0x7f81f9cab000`. Looking at the currently running CPU's `cr3` would be a poor shortcut. Both tasks can be asleep in a pipe or terminal read.

Each cell below gives the guest PFN and the write bit of the final PTE. For example, `3521 / 1` means frame `0x3521` with writes enabled at the leaf.

| Stop | Parent A | Child A | Parent B | Child B |
| --- | --- | --- | --- | --- |
| Before fork | 3521 / 1 | — | 3529 / 1 | — |
| Both alive, before store | 3521 / 0 | 3521 / 0 | 3529 / 0 | 3529 / 0 |
| Both alive, after store | 3521 / 0 | 7f5e3 / 1 | 3529 / 0 | 3529 / 0 |

The middle row rules out an eager data copy for both pages. It also explains why the **parent** had to lose write permission. If the parent could still store directly into frame `0x3521`, the child could see that change.

In the last row only the child's A points somewhere new. B gives us the control we wanted. Both processes still read `7` through the same frame. For these two addresses we went from two distinct resident frames to three. We're counting data frames for these addresses only. Fork also creates kernel objects and can allocate page tables.

## 3. Why is the parent's A still read-only?

Here is what the guest program printed. `E` is the exclusive mapping flag, bit 56 in `/proc/self/pagemap`. We're looking at ordinary 4 KiB anonymous pages. This kernel was built without transparent huge pages.

```text
stage            A  E   B  E
parent before    42 1    7 1
parent forked    42 0    7 0
child before     42 0    7 0
child after      99 1    7 0
parent after     42 1    7 0
parent alone     42 1    7 1
```

Read `parent after` alongside the GDB table. A has `E=1` and `W=0` at the same checkpoint. The child has moved on. The parent's PTE still asks the hardware to fault on a store.

These two bits answer different questions. E describes how the underlying page is mapped. W controls a store through this translation. Updating the child's PTE was enough to isolate the write. Nothing required Linux to visit the parent's PTE to make it writable immediately.

If the parent writes next, another write fault needn't imply another copy. Look for the reuse path in `do_wp_page` in [mm/memory.c](https://github.com/torvalds/linux/blob/v6.17-rc6/mm/memory.c). Our run ends before testing that possibility. A useful extension is to store `43` in the parent while the child is still parked, then check both the PFN and W.

## 4. Reproduce it

Run `STEP=1 ./pages fork` and use [the GDB helper](https://github.com/sankethBK/blog/tree/main/labs/linux) with both PIDs at each shared stop. Compare against the [full trace](https://github.com/sankethBK/blog/tree/main/labs/linux/traces/fork.txt). The `MADV_NOHUGEPAGE` warning in this run was expected on this kernel. The walker reached the 4 KiB leaf for each address.

We found the child's copy by starting from its PID. The reclaim code faces the opposite problem. Given frame `0x3521`, how can it tell that the child has moved on? [Lab 6]({{< relref "posts/operating-systems/linux/labs/2026-12-19-kernel-lab-6-reverse-mapping.md" >}}) starts from the frame and follows the links back.
