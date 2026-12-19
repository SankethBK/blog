---
title: "Kernel Lab 4: Where Does a Private File Write Go?"
date: 2026-12-19T10:02:00+05:30
categories: ["operating systems", "linux"]
tags: ["mmap","copy-on-write","page cache"]
---

In [Lab 3]({{< relref "posts/operating-systems/linux/labs/2026-12-19-kernel-lab-3-residency.md" >}}) two addresses led to the same cached byte. We discarded one translation, read the address again and got the same byte back. That last read was a weak test. Both the file and the mapping contained `a`. We couldn't tell which one supplied the answer.

Let's give them different answers.

```text
file page 2 starts with 'a'

S   MAP_SHARED    read only during the experiment
P   MAP_PRIVATE   write 'b' here, then discard this page
```

We will read the byte through the file descriptor, through S and through P. If P comes back with `b`, its edit survived. If it comes back with `a`, we need to explain how a writable address lost its change.

## 1. How early does private become private?

Both mappings request `PROT_READ | PROT_WRITE`. Both start at offset `2 * 4096` in the same test file. The first comparison deliberately reads both bytes so we can inspect present page table entries (PTEs) in GDB.

```text
initial reads, Linux 6.17.0-rc6

S  0x7f237fda0000 ──► PFN 0x21c2   W=0
P  0x7f237fd9f000 ──► PFN 0x21c2   W=0
```

Both addresses reach the very same physical frame. Even P, the private mapping, starts there. The promise of privacy concerns what happens to our changes. Linux can defer allocating a separate frame until we actually make one.

Why is the writable mapping showing `W=0`? The VMA describes which accesses Linux allows. The hardware checks the current PTE. Keeping the private PTE read-only gives Linux a chance to intervene on the first store. S is also read-only at this instant. We won't infer the fault handler's decision from that bit alone.

## 2. Change one byte

```c
compare("initial", fd, s, p, 'a');
*(volatile char *)p = 'b';
compare("private write", fd, s, p, 'b');
```

`compare` uses `pread` at the original file offset and then samples both mappings. The last column is bit 61 of P's pagemap entry. Linux sets it for a file page or shared anonymous page. We have an ordinary ext2 file and a private VMA, so the shared anonymous case doesn't apply here.

```text
stage           pread  shared  private F
initial         a      a       a       1
private write   a      a       b       0
```

`pread` tells us what a reader of this file sees. It can use the page cache, so this isn't a measurement of persistent storage.

The GDB walk gives us the mechanism behind those three characters.

```text
S ──► 0x21c2   W=0   'a'    original file frame
P ──► 0x7f5b3  W=1   'b'    anonymous copy
```

A store into the read-only private translation faults. In [mm/memory.c](https://github.com/torvalds/linux/blob/v6.17-rc6/mm/memory.c), follow `do_wp_page` to `wp_page_copy` for this case. Linux needs the original frame to keep serving the file. It copies the contents into a private anonymous page and installs a writable translation. The retried store can now change a single byte without changing S. That's copy-on-write.

## 3. Discard the only copy of the edit

We use a disposable file because this step deliberately loses data. We advise just P with `MADV_DONTNEED`. The order of the next two measurements matters.

```text
before reread   private present=0 resident=1
reread          a      a       a       1
```

Before the first load, GDB found the PTE absent at P. The `resident=1` is especially easy to misread. The VMA still describes a file, so `mincore` can find the original cached file page. That one bit tells us nothing about the survival of `b`.

After the load, GDB found P pointing at **0x21c2** again. All three readers agreed on `a`. The private edit was gone from this mapping. We didn't observe when the kernel recycled frame `0x7f5b3`.

## 4. Reproduce it

Run `STEP=1 ./pages private` in the same writable ext2 directory. Use the two printed bases directly. Both already start at file page 2. The [source and setup](https://github.com/sankethBK/blog/tree/main/labs/linux) and [full trace](https://github.com/sankethBK/blog/tree/main/labs/linux/traces/private.txt) include the intermediate stop before the reread.

Try predicting the last row if we omit `madvise`. Which object would have to change for `pread` to return `b`?

Here the file supplied a stable original. In [Lab 5]({{< relref "posts/operating-systems/linux/labs/2026-12-19-kernel-lab-5-fork.md" >}}) we'll take the file away. When a child writes to memory inherited from its parent, which process keeps the old frame?
