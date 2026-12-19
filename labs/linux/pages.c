#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>

static size_t ps;
static int step;

static void check(int ok, const char *what)
{
    if (!ok) {
        perror(what);
        exit(1);
    }
}

static void expect(int ok, const char *what)
{
    if (!ok) {
        fprintf(stderr, "Unexpected result: %s\n", what);
        exit(1);
    }
}

static void pause_here(const char *stage)
{
    if (step) {
        printf("%s, press Enter to continue\n", stage);
        expect(getchar() != EOF, "end of input");
    }
}

static char *map_pages(int fd, int flags, size_t count, size_t offset)
{
    char *p = mmap(NULL, count * ps, PROT_READ | PROT_WRITE, flags, fd, offset * ps);
    check(p != MAP_FAILED, "mmap");
    if (step)
        printf("pid=%ld base=%p pages=%zu offset=%zu\n",
               (long)getpid(), (void *)p, count, offset);
    return p;
}

static uint64_t entry(const char *p)
{
    // Open after fork so /proc/self refers to the process being sampled.
    int fd = open("/proc/self/pagemap", O_RDONLY);
    check(fd >= 0, "open pagemap");
    uint64_t value;
    ssize_t n = pread(fd, &value, sizeof value, ((uintptr_t)p / ps) * sizeof value);
    check(n >= 0, "pread pagemap");
    expect(n == sizeof value, "short pagemap read");
    close(fd);
    return value;
}

static int bit(uint64_t value, unsigned n)
{
    return (value >> n) & 1;
}

static int file_page(void)
{
    char path[] = "./pages-XXXXXX";
    int fd = mkstemp(path);
    check(fd >= 0, "mkstemp");
    check(unlink(path) == 0, "unlink");
    check(ftruncate(fd, 3 * ps) == 0, "ftruncate");
    check(pwrite(fd, "a", 1, 2 * ps) == 1, "pwrite");
    check(fsync(fd) == 0, "fsync");
    return fd;
}

static int resident(char *p)
{
    unsigned char vec;
    check(mincore(p, ps, &vec) == 0, "mincore");
    return vec & 1;
}

static void sample(const char *stage, char *a, char *b)
{
    // Don't dereference either pointer here. That would install a translation.
    printf("%-12s %d %d   %d %d\n", stage, resident(a), bit(entry(a), 63),
           resident(b), bit(entry(b), 63));
    pause_here(stage);
}

static void aliases(void)
{
    int fd = file_page();
    char *base = map_pages(fd, MAP_SHARED, 3, 0);
    char *a = base + 2 * ps;
    char *b = map_pages(fd, MAP_SHARED, 1, 2);
    puts("stage        A     B\n             R P   R P");
    sample("mapped", a, b);
    expect(*(volatile char *)a == 'a', "read A");
    sample("read A", a, b);
    expect(*(volatile char *)b == 'a', "read B");
    sample("read B", a, b);
    check(madvise(a, ps, MADV_DONTNEED) == 0, "madvise A");
    sample("discard A", a, b);
    expect(*(volatile char *)a == 'a', "reread A");
    sample("reread A", a, b);
    close(fd);
}

static void snapshot(const char *stage, char *p)
{
    uint64_t first = entry(p), second = entry(p + ps);
    expect(bit(first, 63) && bit(second, 63), "nonresident page");
    printf("%-16s %2d %d   %2d %d\n", stage, p[0], bit(first, 56),
           p[ps], bit(second, 56));
}

static void fork_pages(void)
{
    char *p = map_pages(-1, MAP_PRIVATE | MAP_ANONYMOUS, 2, 0);
    if (madvise(p, 2 * ps, MADV_NOHUGEPAGE) < 0) {
        check(errno == EINVAL, "MADV_NOHUGEPAGE");
        puts("MADV_NOHUGEPAGE unavailable; verify base pages in smaps");
    }
    p[0] = 42;
    p[ps] = 7;
    puts("stage            A  E   B  E");
    snapshot("parent before", p);
    pause_here("before fork");
    int go[2], done[2];
    check(pipe(go) == 0 && pipe(done) == 0, "pipe");
    pid_t child = fork();
    check(child >= 0, "fork");
    char token;
    if (!child) {
        close(go[1]);
        close(done[0]);
        expect(read(go[0], &token, 1) == 1, "start child");
        snapshot("child before", p);
        p[0] = 99;
        snapshot("child after", p);
        check(write(done[1], "x", 1) == 1, "signal parent");
        expect(read(go[0], &token, 1) == 1, "release child");
        _exit(0);
    }
    close(go[0]);
    close(done[1]);
    if (step)
        printf("child pid=%ld\n", (long)child);
    snapshot("parent forked", p);
    pause_here("both alive, before store");
    check(write(go[1], "x", 1) == 1, "start child");
    expect(read(done[0], &token, 1) == 1, "child finished store");
    snapshot("parent after", p);
    expect(p[0] == 42 && p[ps] == 7, "parent contents");
    pause_here("both alive, after store");
    check(write(go[1], "x", 1) == 1, "release child");
    int status;
    check(waitpid(child, &status, 0) == child, "waitpid");
    expect(WIFEXITED(status) && WEXITSTATUS(status) == 0, "child failed");
    snapshot("parent alone", p);
}

static void compare(const char *stage, int fd, char *s, char *p, char expected)
{
    char file_byte;
    check(pread(fd, &file_byte, 1, 2 * ps) == 1, "pread file");
    char shared = *(volatile char *)s;
    char private = *(volatile char *)p;
    printf("%-15s %c      %c       %c       %d\n", stage, file_byte, shared,
           private, bit(entry(p), 61));
    expect(file_byte == 'a' && shared == 'a' && private == expected, "file views");
    pause_here(stage);
}

static void private_file(void)
{
    int fd = file_page();
    char *s = map_pages(fd, MAP_SHARED, 1, 2);
    char *p = map_pages(fd, MAP_PRIVATE, 1, 2);
    puts("stage           pread  shared  private F");
    compare("initial", fd, s, p, 'a');
    *(volatile char *)p = 'b';
    compare("private write", fd, s, p, 'b');
    check(madvise(p, ps, MADV_DONTNEED) == 0, "madvise private");
    printf("before reread   private present=%d resident=%d\n",
           bit(entry(p), 63), resident(p));
    pause_here("discarded");
    compare("reread", fd, s, p, 'a');
    close(fd);
}

int main(int argc, char **argv)
{
    setbuf(stdout, NULL);
    long size = sysconf(_SC_PAGESIZE);
    check(size > 0, "page size");
    ps = size;
    struct utsname u;
    check(uname(&u) == 0, "uname");
    printf("%s %s %s page=%zu\n", u.sysname, u.release, u.machine, ps);
    step = getenv("STEP") != NULL;
    if (argc == 2 && !strcmp(argv[1], "aliases"))
        aliases();
    else if (argc == 2 && !strcmp(argv[1], "fork"))
        fork_pages();
    else if (argc == 2 && !strcmp(argv[1], "private"))
        private_file();
    else {
        fprintf(stderr, "usage: %s aliases|fork|private\n", argv[0]);
        return 2;
    }
    return 0;
}
