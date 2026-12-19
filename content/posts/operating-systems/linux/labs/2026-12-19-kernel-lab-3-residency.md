---
title: "Kernel Lab 3: Can a Resident Page Still Fault?"
date: 2026-12-19T10:01:00+05:30
categories: ["operating systems", "linux"]
tags: ["page cache","mincore","pagemap","mmap"]
---

In [Lab 2]({{< relref "posts/operating-systems/linux/labs/2026-07-25-kernel-lab-2-observing-page-cache.md" >}}) we read page 2 of a file. The first line of `mincore` output lit up with a whole run of `R`s. We had only executed one load. Had Linux installed page table entries for all those addresses too?

We can separate those two questions without trying to predict how far Linux will read ahead. Give the **same file page two virtual addresses**. Read through one and look at the other.

```text
                       file page 2
                       byte 8192
                          ▲  ▲
          A = base + 8192 ┘  └ B = base of second mapping
```

If residency tells us everything about the translation, both addresses should give the same answer throughout. We'll check that prediction three ways.

## 1. Start with a warm page

In this run the Buildroot guest used Linux 6.17.0-rc6 on x86-64 with 4096-byte pages. We made a three-page file on ext2, wrote `a` at offset 8192 and called `fsync`. We want the page in cache. Starting cold would mix a question about storage into a question about translations.

Here is the mapping part of [pages.c](https://github.com/sankethBK/blog/tree/main/labs/linux/pages.c). The last two arguments to `map_pages` are the length and starting file offset, both in pages.

```c
char *base = map_pages(fd, MAP_SHARED, 3, 0);
char *a = base + 2 * ps;
char *b = map_pages(fd, MAP_SHARED, 1, 2);
```

For A we skip two pages inside the mapping. For B the mapping itself skips two pages in the file. Both calculations land on byte 8192. A and B are in separate virtual memory areas (VMAs), so even a fault that installs several translations in the first VMA cannot simply run through the second one.

## 2. Look without touching

A debugger command that reads the byte through the program can change the very state we're trying to observe. Our sampler asks for metadata only.

- **R** is the low bit returned by `mincore` for one page. We own the file and hold it open for writing. Linux can mask residency for files the caller lacks access to inspect.
- **P** is bit 63 of the corresponding 64-bit entry in `/proc/self/pagemap`. For address `va` the byte offset into this pseudo-file is `8 * (va / page_size)` using integer division.

Before reading the next table, predict just one pair of bits. After reading A, what should B report?

```text
stage        A     B
             R P   R P
mapped       1 0   1 0
read A       1 1   1 0
read B       1 1   1 1
discard A    1 0   1 1
reread A     1 1   1 1
```

The interesting row is the second one. B already has access to a cached byte, but its page table still lacks a present translation. On this ordinary mapping a load through B needs a page fault to install one. The data can come from memory.

The missing piece is in [mm/mincore.c](https://github.com/torvalds/linux/blob/v6.17-rc6/mm/mincore.c). When the page table walk reaches a hole in a file mapping, `__mincore_unmapped_range` computes the file index and calls `mincore_page` on the file's address space. It has another place to look even when the hardware has no usable entry.

## 3. Remove one translation

After reading both addresses we issue `madvise(a, ps, MADV_DONTNEED)`. We leave B alone. If this operation had evicted the shared file page, how could B still point to it?

We paused QEMU and walked the process's page tables in GDB from `mm->pgd`. A page frame number (PFN) identifies a physical frame in the guest. Here are the two walks immediately around the call.

```text
             A (0x7f71cccf2000)    B (0x7f71cccef000)
before       PFN 0x350e            PFN 0x350e
after        absent at shift 12    PFN 0x350e
reread       PFN 0x350e            PFN 0x350e
```

Shift 12 is the final lookup for a 4 KiB page. A lost that entry while B kept the same frame. Reading A restored the translation. This is a useful way to make a warm page fault again. We didn't count faults or measure I/O here, and the original Lab 2 bitmap alone still can't tell us how many translations that earlier read installed.

## 4. Reproduce it

Run `./pages aliases` from a writable ext2 directory. Use `STEP=1 ./pages aliases` to pause after each row. Follow the [build and GDB instructions](https://github.com/sankethBK/blog/tree/main/labs/linux) and compare the [captured walks](https://github.com/sankethBK/blog/tree/main/labs/linux/traces/aliases.txt). As a check, calculate A from the first printed base before looking at its GDB line.

We deliberately used two shared mappings. [Lab 4]({{< relref "posts/operating-systems/linux/labs/2026-12-19-kernel-lab-4-private-file.md" >}}) keeps the same file byte and gives one address permission to keep its own changes. Which byte will come back after we discard that translation?
