---
title: "Kernel Lab 6: Does Every Reverse Mapping Still Match?"
date: 2026-12-19T10:04:00+05:30
categories: ["operating systems", "linux"]
tags: ["reverse mapping","anon_vma","page reclaim","GDB"]
---

The [reclaim note]({{< relref "posts/operating-systems/linux/2026-08-22-page-reclaim.md" >}}) ended with an address calculation. Given an anonymous page and a virtual memory area (VMA), we could work out where to look for that page. [Lab 5]({{< relref "posts/operating-systems/linux/labs/2026-12-19-kernel-lab-5-fork.md" >}}) left us with a way to test how much that calculation proves.

The child changed one page in a two-page VMA. The other page stayed shared. Does Linux remove the child's link to the original anonymous memory when it copies the first page? If it did, how would it find the child for the second one?

## 1. Start from the old frame

We repeated the fork experiment with an extra GDB command. This is a fresh run, so the PIDs and physical frame numbers differ. Parent 151 and child 152 inherited the same virtual addresses. Before the child's store they agreed on A (`0x7f5d1`) and B (`0x3513`).

Take A's original frame number. We want to discover possible addresses without feeding the walker either PID.

```text
PFN 0x7f5d1
    │  vmemmap_base + PFN * sizeof(struct page)
    ▼
metadata for this single-page folio
    ├── index                         which offset?
    └── mapping (low bits 01)
           │  remove anonymous tag
           ▼
         anon_vma
           └── interval tree
                 ├── anon_vma_chain ──► parent VMA ──► parent mm
                 └── anon_vma_chain ──► child VMA  ──► child mm
```

A folio is the unit of memory management we're inspecting. Here each folio covers one base page. The arrow out of `mapping` deserves care. For these ordinary anonymous folios, Linux encodes a pointer with a tag in its low bits. The helper checks those bits before subtracting one. Treating the raw field as a file's `address_space` would take us into the wrong structure.

Each `anon_vma_chain` links a VMA to an `anon_vma`. The tree indexes ranges of page offsets. In [mm/rmap.c](https://github.com/torvalds/linux/blob/v6.17-rc6/mm/rmap.c), `rmap_walk_anon` queries the overlapping ranges and calls a callback for each eligible candidate. Our [GDB helper](https://github.com/sankethBK/blog/tree/main/labs/linux/leaf.py) visits the tiny tree in order and filters the ranges itself. QEMU is stopped throughout each walk.

## 2. Turn one offset into two lookups

Use B first because it makes the subtraction visible. Both VMAs gave us the same three inputs.

```text
vm_start      0x7fe02d213000    bytes
vm_pgoff      0x7fe02d213       pages
folio index   0x7fe02d214       pages
```

The index of the first page here is already a large number. Thinking of it as zero because we just called `mmap` would put us far outside the VMA. What we need is the difference.

```text
delta = 0x7fe02d214 - 0x7fe02d213 = 1 page
VA    = 0x7fe02d213000 + 1 * 4096
      = 0x7fe02d214000
```

Check that the resulting address is within the VMA, with the upper bound excluded. Now we have the same address twice. Which lookup should we perform?

Both. The parent and child have different page table roots. We identified the roots separately through the tasks so we could label the results.

```text
parent 151   mm->pgd = 0xffff888005602000
child  152   mm->pgd = 0xffff888005109000
```

## 3. Try to disprove each candidate

For each candidate we walk from its own `vm_mm->pgd` to the final PTE. A present entry passes only if it names the frame we started from.

| Original frame | Stop | Parent found | Child found | Matches |
| --- | --- | --- | --- | --- |
| A, 0x7f5d1 | Before store | 0x7f5d1 | 0x7f5d1 | 2 of 2 |
| B, 0x3513 | Before store | 0x3513 | 0x3513 | 2 of 2 |
| A, 0x7f5d1 | After store | 0x7f5d1 | **0x351c** | **1 of 2** |
| B, 0x3513 | After store | 0x3513 | 0x3513 | 2 of 2 |

The third row is the experiment. The child's VMA still covers A's index, the address calculation succeeds, and the child's PTE is present. It even points to a perfectly valid anonymous page. It just points to a different one.

The fourth row explains why the link is still useful. One VMA covers both offsets. Removing the child from this tree altogether would lose a genuine mapping of B.

**The interval tree gives us places to check. The page table tells us which ones still map this frame.** For a concrete kernel consumer, follow `try_to_unmap_one` into [page_vma_mapped_walk](https://github.com/torvalds/linux/blob/v6.17-rc6/mm/page_vma_mapped.c). Our snapshot reproduces the identity check for a simple case. We never invoked reclaim, cleared a PTE or measured eviction.

## 4. Reproduce it

Follow the [setup](https://github.com/sankethBK/blog/tree/main/labs/linux) and run `STEP=1 ./pages fork`. At the first stop with both processes alive, run `lab-leaf` on the parent's two addresses. Write down both PFNs. Use `lab-reverse` on each, let the child write, then repeat with the **original** PFNs. Starting from the child's new PFN would answer another question.

The [recorded walk](https://github.com/sankethBK/blog/tree/main/labs/linux/traces/reverse.txt) includes both roots, every candidate address and the comparison result. Try hiding the `match` column and reconstructing it from the target and found PFNs.

One question remains before we can explain reclaim. Now that we can find the translations, how can Linux tell whether either process has used a page recently? A next experiment could clear the referenced state, touch only B and inspect what changes before introducing memory pressure.
