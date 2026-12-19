"""Source in GDB with vmlinux-gdb.py loaded. For the x86-64 lab VM only."""
import gdb


class Leaf(gdb.Command):
    """lab-leaf PID VA -- inspect one 4 KiB user translation in the lab guest."""

    def __init__(self):
        super().__init__("lab-leaf", gdb.COMMAND_USER)

    def invoke(self, arg, from_tty):
        pid, va = [int(x, 0) for x in gdb.string_to_argv(arg)]
        table = int(gdb.parse_and_eval("$lx_task_by_pid(%d).mm->pgd" % pid))
        pfn, writable, shift = walk(table, va)
        if pfn is None:
            print("pid=%d va=%#x absent at shift=%d" % (pid, va, shift))
        else:
            print("pid=%d va=%#x pfn=%#x W=%d" % (pid, va, pfn, writable))


def walk(table, va):
    if int(gdb.parse_and_eval("$cr4")) & (1 << 12) or not 0 <= va < 2**47:
        raise gdb.GdbError("Expected four-level user address")
    direct = int(gdb.parse_and_eval("page_offset_base"))
    for shift in (39, 30, 21, 12):
        slot = (va >> shift) & 511
        raw = gdb.selected_inferior().read_memory(table + 8 * slot, 8)
        value = int.from_bytes(raw, "little")
        if not value & 1:
            return None, None, shift
        frame = value & 0x000ffffffffff000
        if shift == 12:
            return frame >> 12, (value >> 1) & 1, shift
        if value & 128:
            raise gdb.GdbError("Unexpected large page")
        table = direct + frame


Leaf()


class Reverse(gdb.Command):
    """lab-reverse PFN -- check candidates for one ordinary anonymous lab page."""

    def __init__(self):
        super().__init__("lab-reverse", gdb.COMMAND_USER)

    def invoke(self, arg, from_tty):
        from linux import rbtree
        pfn = int(arg, 0)
        folio = gdb.parse_and_eval("((struct folio *)((struct page *)vmemmap_base + %d))" % pfn)
        mapping = int(folio["mapping"])
        if mapping & 3 != 1:
            raise gdb.GdbError("Expected a non-KSM anonymous folio")
        anon = gdb.Value(mapping - 1).cast(gdb.lookup_type("struct anon_vma").pointer())
        index = int(folio["index"])
        print("target=%#x index=%#x" % (pfn, index))
        chain = gdb.lookup_type("struct anon_vma_chain").pointer()
        root = anon["rb_root"]["rb_root"]
        for link in rbtree.rb_inorder_for_each_entry(root, chain, "rb"):
            vma = link["vma"]
            start = int(vma["vm_start"])
            offset = int(vma["vm_pgoff"])
            va = start + (index - offset) * 4096
            if start <= va < int(vma["vm_end"]):
                pgd = int(vma["vm_mm"]["pgd"])
                actual, _, _ = walk(pgd, va)
                print("pgd=%#x start=%#x pgoff=%#x va=%#x found=%s match=%s" %
                      (pgd, start, offset, va, "absent" if actual is None else hex(actual),
                       actual == pfn))


Reverse()
