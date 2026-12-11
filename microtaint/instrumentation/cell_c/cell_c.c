/*
 * cell_c.c — pure-C drop-in replacement for PCodeCellEvaluator.
 *
 * Public API matches microtaint.instrumentation.cell.PCodeCellEvaluator:
 *   evaluate_concrete(cell, flat_inputs)        -> int  (or raises PCodeFallbackNeeded)
 *   evaluate_concrete_state(cell, regs, mem)    -> int
 *   evaluate_differential(cell, or_in, and_in)  -> int
 *   stats() -> {'native_calls', 'fallback_calls', 'fallback_rate'}
 *   .native_calls / .fallback_calls properties (read/write)
 *
 * Architecture-aware: register table is built per-instance from
 * microtaint.instrumentation.cell._build_reg_maps(arch).
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "cell_core.h"

#ifdef MICROTAINT_HAVE_REEXEC
/* 4th concrete-execution path: run the real instruction on the host CPU when
 * host ISA == target ISA.  Compiled in by hatch_build.py only on hosts reexec
 * supports; every use is gated on self->reexec_enabled (env MICROTAINT_REEXEC).
 * ALL ISA specifics (which registers, how they map to the host cpu_state) live
 * in microtaint/reexec/ behind the reexec_arch_* / reexec_run_regs API; cell_c
 * stays ISA-agnostic -- it only resolves the arch's register NAMES to frame
 * offsets and shuttles their values. */
#include "reexec.h"

#define REEXEC_MAX_REGS 40
#endif

/* Address the instruction's p-code is lifted at.  MUST match the base passed to
 * ctx.translate() in cell.pyx (_decode_instruction); PC-relative operands are
 * baked against it, so a mismatch silently decouples them from the memory the
 * caller seeds. */
#define CELL_LIFT_BASE 0x1000

/* ──────────── Per-architecture register table ──────────── */

typedef struct {
    char name[16];
    int  off;
    int  sz;
} RegEntry;

#define MAX_REGS 2048

/* Open-addressing hash for register names → index in reg_table.
 * MAX_REGS=2048, hash capacity 4096 for ~50% load factor. */
#define REG_HASH_CAP   4096
#define REG_HASH_MASK  (REG_HASH_CAP - 1)
#define REG_HASH_EMPTY -1

/* FNV-1a 32-bit string hash */
static uint32_t name_hash(const char *s) {
    uint32_t h = 2166136261u;
    while (*s) { h ^= (uint8_t)*s++; h *= 16777619u; }
    return h;
}

static int reg_offset_in(const RegEntry *t, int n, const char *name) {
    /* Kept for fallback paths; hot path uses reg_lookup() below. */
    for (int i = 0; i < n; i++) if (strcmp(t[i].name, name) == 0) return t[i].off;
    return -1;
}
static int reg_size_in(const RegEntry *t, int n, const char *name) {
    for (int i = 0; i < n; i++) if (strcmp(t[i].name, name) == 0) return t[i].sz;
    return 8;
}

/* Uppercase a string into a small buffer (returns true if it fit) */
static int upper_into(char *dst, int dst_sz, const char *src) {
    int i;
    for (i = 0; i < dst_sz - 1 && src[i]; i++) {
        char c = src[i];
        dst[i] = (c >= 'a' && c <= 'z') ? c - 32 : c;
    }
    dst[i] = 0;
    return src[i] == 0;
}

/* ──────────── frame-recycle frame sharing ──────────── */
/* Per-evaluate cache of already-executed frames, keyed by (bundle, loaded
 * register inputs). A flag-setting instruction's result + flags load the
 * identical frame, so the 2nd..Nth output read their slice off the first
 * execution instead of re-running the whole p-code program. Frames come from a
 * fixed pool (a cache hit costs no allocation). Bit-exact: identical inputs =>
 * identical frame. Armed per top-level evaluate by reset_frame_cache.
 * ON by default; set MICROTAINT_RECYCLE_FRAMES=0 to disable. */
#define RECYCLE_POOL 32          /* max distinct frames per evaluate (else uncached) */
#define RECYCLE_MAX_INPUTS 16    /* == CellHandle input cap */
/* Key = the fully-loaded frame identity: same bundle AND, for every input,
 * same (offset, size, value). Two output handles of one instruction that load
 * the identical frame (e.g. add's RAX and CF, both {RAX,RBX} same polarity)
 * match and share the execution; anything that would load a different frame
 * (different offset/size/value/order) misses and executes separately. */
typedef struct {
    const void *bundle;                 /* DecodedBundle* identity */
    int         n;                      /* n_inputs */
    int         off[RECYCLE_MAX_INPUTS];  /* h->inp_off[i] */
    int         sz[RECYCLE_MAX_INPUTS];   /* h->inp_sz[i]  */
    uint64_t    vals[RECYCLE_MAX_INPUTS]; /* input_values[i] */
    int         frame_idx;              /* index into frame_pool */
} RecycleEntry;

/* ──────────── Object type ──────────── */

typedef struct {
    PyObject_HEAD
    Frame    frame_a;
    Frame    frame_b;
    /* Taint frame for the one-pass per-op composer (execute_decoded_t). */
    Frame    frame_t;
    /* frame-recycle frame sharing (see above) */
    Frame      frame_pool[RECYCLE_POOL];
    RecycleEntry recycle_cache[RECYCLE_POOL];
    int        recycle_count;    /* live cache entries this evaluate */
    int        pool_idx;       /* next free pool frame */
    int        recycle_active;   /* armed for this evaluate */
    int        recycle_enabled;  /* on unless env MICROTAINT_RECYCLE_FRAMES == "0" */
    PyObject *arch;
    PyObject *get_decoded_fn;
    PyObject *fallback_exc;
    PyObject *bundle_cache;     /* dict: bytes -> capsule */
    int      native_calls;
    int      fallback_calls;
    RegEntry reg_table[MAX_REGS];
    int      n_regs;
    /* Hash table: maps name → index in reg_table (-1 = empty slot) */
    int      reg_hash[REG_HASH_CAP];
    int      pc_off;
    int      pc_sz;
#ifdef MICROTAINT_HAVE_REEXEC
    int          reexec_enabled;                 /* env MICROTAINT_REEXEC and host==target */
    int          reexec_n_regs;                  /* # regs reexec shuttles for this arch */
    int          reexec_reg_off[REEXEC_MAX_REGS];/* frame offset of reexec reg i, or -1 */
    int          reexec_reg_sz[REEXEC_MAX_REGS]; /* frame size of reexec reg i */
    char         reexec_arch[24];                /* arch name string for reexec_run_regs */
    long         reexec_hits;                    /* # concrete execs served by native re-exec */
#endif
} EvalC;

/* O(1) hash-table register lookup. Returns index in reg_table or -1. */
static inline int reg_lookup(const EvalC *self, const char *name) {
    uint32_t h = name_hash(name) & REG_HASH_MASK;
    for (int probes = 0; probes < REG_HASH_CAP; probes++) {
        int idx = self->reg_hash[h];
        if (idx == REG_HASH_EMPTY) return -1;
        if (strcmp(self->reg_table[idx].name, name) == 0) return idx;
        h = (h + 1) & REG_HASH_MASK;
    }
    return -1;
}

/* Get (offset, size) from name; returns 1 on success, 0 on miss. */
static inline int reg_off_size(const EvalC *self, const char *name, int *off, int *sz) {
    /* Whole wide vector varnode VW_<hex>_<size>: carries both absolute offset and
     * byte size (native SIMD, no lane split).  Mirrors cell.pyx _resolve_off. */
    if (name[0] == 'V' && name[1] == 'W' && name[2] == '_') {
        char *endp = NULL;
        long v = strtol(name + 3, &endp, 16);
        if (endp && *endp == '_' && v >= 0) {
            long s = strtol(endp + 1, &endp, 10);
            if (endp && *endp == '\0' && s > 0) { *off = (int)v; *sz = (int)s; return 1; }
        }
    }
    /* Synthetic vector lane VL_<hex>: an 8-byte window at an absolute sleigh
     * offset (mirrors cell.pyx _resolve_off), so any ISA's wide vector register
     * is byte-addressable without a per-arch table. */
    if (name[0] == 'V' && name[1] == 'L' && name[2] == '_') {
        char *endp = NULL;
        long v = strtol(name + 3, &endp, 16);
        if (endp && *endp == '\0' && v >= 0) { *off = (int)v; *sz = 8; return 1; }
    }
    int idx = reg_lookup(self, name);
    if (idx < 0) return 0;
    *off = self->reg_table[idx].off;
    *sz  = self->reg_table[idx].sz;
    return 1;
}

/* Insert a name → index mapping into the hash table */
static void reg_hash_insert(EvalC *self, const char *name, int idx) {
    uint32_t h = name_hash(name) & REG_HASH_MASK;
    for (int probes = 0; probes < REG_HASH_CAP; probes++) {
        if (self->reg_hash[h] == REG_HASH_EMPTY) {
            self->reg_hash[h] = idx;
            return;
        }
        h = (h + 1) & REG_HASH_MASK;
    }
}

static PyTypeObject EvalCType;

/* ──────────── Bundle cache ──────────── */

static void bundle_destructor(PyObject *cap) {
    free(PyCapsule_GetPointer(cap, "DecodedBundle"));
}

static DecodedBundle *get_bundle(EvalC *self, PyObject *bytestring) {
    PyObject *cap = PyDict_GetItem(self->bundle_cache, bytestring);
    if (cap) return (DecodedBundle *)PyCapsule_GetPointer(cap, "DecodedBundle");

    PyObject *decoded_obj = PyObject_CallFunctionObjArgs(
        self->get_decoded_fn, self->arch, bytestring, NULL);
    if (!decoded_obj) return NULL;

    PyObject *buf_bytes = PyObject_CallMethod(decoded_obj, "get_buf_bytes", NULL);
    if (!buf_bytes) { Py_DECREF(decoded_obj); return NULL; }

    DecodedBundle *bundle = (DecodedBundle *)malloc(sizeof(DecodedBundle));
    if (!bundle) { Py_DECREF(buf_bytes); Py_DECREF(decoded_obj); PyErr_NoMemory(); return NULL; }

    PyObject *tmp;
    tmp = PyObject_GetAttrString(decoded_obj, "n_ops");
    bundle->n_ops = (int)PyLong_AsLong(tmp); Py_DECREF(tmp);
    tmp = PyObject_GetAttrString(decoded_obj, "has_fallback");
    bundle->has_fallback = PyObject_IsTrue(tmp); Py_DECREF(tmp);
    tmp = PyObject_GetAttrString(decoded_obj, "avalanche_ok");
    bundle->avalanche_ok = tmp ? PyObject_IsTrue(tmp) : 0;
    Py_XDECREF(tmp);
    if (PyErr_Occurred()) PyErr_Clear();
    tmp = PyObject_GetAttrString(decoded_obj, "next_instr_addr");
    bundle->next_instr_addr = (uint64_t)PyLong_AsUnsignedLongLong(tmp); Py_DECREF(tmp);

    /* Copy imark_to_pc dict (addr -> pc) into a C array.  Used by
     * BRANCH/CBRANCH to translate ram-space targets to pcode pcs. */
    bundle->n_imarks = 0;
    PyObject *imark_dict = PyObject_GetAttrString(decoded_obj, "imark_to_pc");
    if (imark_dict && PyDict_Check(imark_dict)) {
        PyObject *k, *v;
        Py_ssize_t pos = 0;
        while (PyDict_Next(imark_dict, &pos, &k, &v)) {
            if (bundle->n_imarks >= MAX_PCODE_OPS) break;
            bundle->imarks[bundle->n_imarks].addr =
                (uint64_t)PyLong_AsUnsignedLongLong(k);
            bundle->imarks[bundle->n_imarks].pc =
                (int)PyLong_AsLong(v);
            if (PyErr_Occurred()) { PyErr_Clear(); continue; }
            bundle->n_imarks++;
        }
    }
    Py_XDECREF(imark_dict);

    Py_buffer view;
    if (PyObject_GetBuffer(buf_bytes, &view, PyBUF_SIMPLE) == 0) {
        Py_ssize_t copy_sz = view.len < (Py_ssize_t)sizeof(bundle->buf)
                             ? view.len : (Py_ssize_t)sizeof(bundle->buf);
        memcpy(bundle->buf, view.buf, copy_sz);
        PyBuffer_Release(&view);
    }
    Py_DECREF(buf_bytes);
    Py_DECREF(decoded_obj);

    /* Native-re-exec eligibility: a SINGLE register-only instruction with no
     * memory, control-flow, or opaque (CALLOTHER/FLOAT) ops.  Executing such an
     * instruction on the host CPU is bit-identical to SLEIGH on every defined
     * output; the caller (cell_eval_fast) only uses this when reexec is enabled. */
    bundle->reexec_ok = 0;
    if (!bundle->has_fallback && !bundle->avalanche_ok && bundle->n_imarks <= 1) {
        int ok = 1;
        for (int i = 0; i < bundle->n_ops; i++) {
            switch (bundle->buf[i].oid) {
            case OP_LOAD: case OP_STORE:
            case OP_BRANCH: case OP_CBRANCH: case OP_BRANCHIND:
            case OP_CALL: case OP_CALLIND: case OP_CALLOTHER: case OP_RETURN:
            case OP_UNIMPLEMENTED: case OP_UNKNOWN:
                ok = 0; break;
            default: break;
            }
            if (!ok) break;
        }
        bundle->reexec_ok = ok;
    }

    PyObject *new_cap = PyCapsule_New(bundle, "DecodedBundle", bundle_destructor);
    if (!new_cap) { free(bundle); return NULL; }
    PyDict_SetItem(self->bundle_cache, bytestring, new_cap);
    Py_DECREF(new_cap);
    return bundle;
}

/* ──────────── Frame loaders ──────────── */

static int load_wide_reg(Frame *f, int off, int sz, PyObject *val, int be);

static void load_regs_state(EvalC *self, Frame *f, PyObject *regs_dict) {
    PyObject *key, *val;
    Py_ssize_t pos = 0;
    while (PyDict_Next(regs_dict, &pos, &key, &val)) {
        if (!PyUnicode_Check(key)) continue;
        const char *name = PyUnicode_AsUTF8(key);
        if (!name) continue;
        char up[24]; if (!upper_into(up, sizeof(up), name)) continue;
        int off, sz;
        if (!reg_off_size(self, up, &off, &sz)) continue;
        if (sz > 8) {
            /* Wide vector input: store the full value (no 64-bit truncation). */
            if (load_wide_reg(f, off, sz, val, f->is_big_endian) < 0 && PyErr_Occurred())
                PyErr_Clear();
            continue;
        }
        uint64_t v = (uint64_t)(PyLong_AsUnsignedLongLong(val) & 0xFFFFFFFFFFFFFFFFULL);
        if (PyErr_Occurred()) PyErr_Clear();
        frame_write_reg(f, off, sz, mask64(v, sz));
    }
}

static void load_mem_state(EvalC *self, Frame *f, PyObject *mem_dict) {
    PyObject *addr_obj, *val_obj;
    Py_ssize_t pos = 0;
    while (PyDict_Next(mem_dict, &pos, &addr_obj, &val_obj)) {
        uint64_t addr = (uint64_t)PyLong_AsUnsignedLongLong(addr_obj);
        if (PyErr_Occurred()) PyErr_Clear();
        uint64_t mval = (uint64_t)(PyLong_AsUnsignedLongLong(val_obj) & 0xFFFFFFFFFFFFFFFFULL);
        if (PyErr_Occurred()) PyErr_Clear();
        int msz;
        if (mval == 0) {
            msz = 8;
        } else {
            int bl = 64 - __builtin_clzll(mval);
            msz = (bl + 7) / 8;
            if (msz < 1) msz = 1;
            if (msz > 8) msz = 8;
        }
        mem_write(&f->mem, addr, mval, msz, f->is_big_endian);
    }
}

/* Store a WIDE (>8-byte) vector input value into the frame, lane by lane.  The
 * Python int `val` is the target-endian value; we place its bytes so that a
 * later lane read (frame_read_d off+k) returns the right 8 bytes.  Returns 0 on
 * success, -1 on error (caller clears). */
static int load_wide_reg(Frame *f, int off, int sz, PyObject *val, int be) {
    if (sz <= 0 || sz > 64) return -1;
    PyObject *bytes = PyObject_CallMethod(val, "to_bytes", "is", sz, "little");
    if (!bytes) return -1;
    char *buf; Py_ssize_t blen;
    if (PyBytes_AsStringAndSize(bytes, &buf, &blen) < 0 || blen < sz) {
        Py_DECREF(bytes); return -1;
    }
    for (int k = 0; k < sz; k += 8) {
        int lsz = (sz - k < 8) ? (sz - k) : 8;
        uint64_t lane = 0;
        for (int j = 0; j < lsz; j++) {
            int src = be ? (sz - 1 - (k + j)) : (k + j);  /* sleigh byte off+k+j = value byte src */
            lane |= ((uint64_t)(uint8_t)buf[src]) << (j * 8);
        }
        frame_write_reg(f, off + k, lsz, lane);
    }
    Py_DECREF(bytes);
    return 0;
}

/* Read a WIDE (>8-byte) register output as a target-endian Python int, lane by
 * lane (symmetric with load_wide_reg).  Returns a new ref or NULL on error. */
static PyObject *read_wide_pylong(const Frame *f, long off, int sz, int be) {
    unsigned char buf[64];
    if (sz <= 0 || sz > 64) return PyLong_FromLong(0);
    memset(buf, 0, (size_t)sz);
    for (int k = 0; k < sz; k += 8) {
        int lsz = (sz - k < 8) ? (sz - k) : 8;
        uint64_t lane = frame_read_reg(f, off + k, lsz);
        for (int j = 0; j < lsz; j++) {
            int pos = be ? (sz - 1 - (k + j)) : (k + j);
            buf[pos] = (uint8_t)(lane >> (j * 8));
        }
    }
    PyObject *bytes = PyBytes_FromStringAndSize((char *)buf, sz);
    if (!bytes) return NULL;
    PyObject *r = PyObject_CallMethod((PyObject *)&PyLong_Type, "from_bytes", "Os", bytes, "little");
    Py_DECREF(bytes);
    return r;
}

/* The p-code is lifted at a FIXED base (see CELL_LIFT_BASE), so a PC-relative
 * operand is baked into it as an absolute address at that base -- the executing
 * p-code reads THERE, not at the guest's runtime PC.  A MEM_<PC>_<off>_<size>
 * input must therefore be placed at the lift base plus the offset; placing it at
 * the runtime PC leaves the load reading untouched memory, both differential
 * corners see identical bytes, and the taint silently disappears. */
static int is_pc_regname(const char *n) {
    return strcmp(n, "RIP") == 0 || strcmp(n, "EIP") == 0 || strcmp(n, "PC") == 0;
}

/* Address for a Format-B/C cell key's register part: `RDI`, or `RDI+RAX*4` for
 * a base+index operand.  Writes the address through *out and returns 1, or
 * returns 0 when a register named in it is not in this state format -- which
 * every caller treats as "skip this key", exactly what it did before an index
 * could appear.
 *
 * `want_pc_base` selects the PC treatment: an INPUT placement resolves a
 * PC-relative operand against the lift base (see is_pc_regname), an output read
 * does not, which is the behaviour each caller had before this was factored out.
 *
 * cell.pyx::_mem_key_addr must compute the same address from the same string. */
static int mem_key_regpart_addr(EvalC *self, Frame *f, const char *regpart,
                                int want_pc_base, uint64_t *out) {
    char name[64];
    const char *plus = strchr(regpart, '+');
    Py_ssize_t blen = plus ? (plus - regpart) : (Py_ssize_t)strlen(regpart);
    if (blen <= 0 || blen >= (Py_ssize_t)sizeof(name)) return 0;
    for (Py_ssize_t j = 0; j < blen; j++) {
        char c = regpart[j];
        name[j] = (c >= 'a' && c <= 'z') ? c - 32 : c;
    }
    name[blen] = 0;

    int roff, rsz;
    uint64_t addr;
    if (name[0] == '0' && name[1] == 0) {
        /* An index with no base register: `[rcx*8]`.  The base contributes
         * nothing, and "0" is not a register to look up. */
        addr = 0;
    } else if (!reg_off_size(self, name, &roff, &rsz)) {
        return 0;
    } else {
        addr = (want_pc_base && is_pc_regname(name))
             ? (uint64_t)CELL_LIFT_BASE
             : frame_read_reg(f, roff, rsz);
    }

    if (plus) {
        const char *star = strrchr(plus + 1, '*');
        if (!star) return 0;
        Py_ssize_t ilen = star - (plus + 1);
        if (ilen <= 0 || ilen >= (Py_ssize_t)sizeof(name)) return 0;
        for (Py_ssize_t j = 0; j < ilen; j++) {
            char c = plus[1 + j];
            name[j] = (c >= 'a' && c <= 'z') ? c - 32 : c;
        }
        name[ilen] = 0;
        if (!reg_off_size(self, name, &roff, &rsz)) return 0;
        uint64_t scale = (uint64_t)strtoull(star + 1, NULL, 10);
        addr += frame_read_reg(f, roff, rsz) * scale;
    }
    *out = addr;
    return 1;
}

static int load_flat(EvalC *self, Frame *f, PyObject *inputs_dict) {
    PyObject *key, *val;
    Py_ssize_t pos = 0;
    PyObject *deferred = PyList_New(0);
    if (!deferred) return -1;

    /* Pass 1: registers */
    while (PyDict_Next(inputs_dict, &pos, &key, &val)) {
        if (!PyUnicode_Check(key)) continue;
        const char *name = PyUnicode_AsUTF8(key);
        if (!name) continue;
        if (strncmp(name, "MEM_", 4) == 0) {
            PyList_Append(deferred, key);
            continue;
        }
        char up[24]; if (!upper_into(up, sizeof(up), name)) continue;
        int off, sz;
        if (!reg_off_size(self, up, &off, &sz)) continue;
        if (sz > 8) {
            /* Wide vector input: store the full value (no 64-bit truncation). */
            if (load_wide_reg(f, off, sz, val, f->is_big_endian) < 0 && PyErr_Occurred())
                PyErr_Clear();
            continue;
        }
        uint64_t v = (uint64_t)(PyLong_AsUnsignedLongLong(val) & 0xFFFFFFFFFFFFFFFFULL);
        if (PyErr_Occurred()) PyErr_Clear();
        frame_write_reg(f, off, sz, mask64(v, sz));
    }

    /* Pass 2: MEM_ entries */
    Py_ssize_t n = PyList_GET_SIZE(deferred);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *k = PyList_GET_ITEM(deferred, i);
        PyObject *vobj = PyDict_GetItem(inputs_dict, k);
        if (!vobj) continue;
        uint64_t v = (uint64_t)(PyLong_AsUnsignedLongLong(vobj) & 0xFFFFFFFFFFFFFFFFULL);
        if (PyErr_Occurred()) PyErr_Clear();
        const char *name = PyUnicode_AsUTF8(k);
        if (!name) continue;
        const char *body = name + 4;
        const char *last_us = strrchr(body, '_');
        if (!last_us) continue;
        int size = atoi(last_us + 1);

        char head[128];
        Py_ssize_t hlen = last_us - body;
        if (hlen <= 0 || hlen >= (Py_ssize_t)sizeof(head)) continue;
        memcpy(head, body, hlen); head[hlen] = 0;

        uint64_t addr;
        if (head[0] == '0' && head[1] == 'x') {
            addr = (uint64_t)strtoull(head, NULL, 16);
        } else if (head[0] == '-' && head[1] == '0' && head[2] == 'x') {
            addr = (uint64_t)(int64_t)strtoll(head, NULL, 16);
        } else {
            const char *inner = strrchr(head, '_');
            if (!inner) continue;
            char regpart[128];
            Py_ssize_t rlen = inner - head;
            if (rlen <= 0 || rlen >= (Py_ssize_t)sizeof(regpart)) continue;
            memcpy(regpart, head, rlen); regpart[rlen] = 0;
            int64_t offset = (int64_t)atoll(inner + 1);
            uint64_t base;
            /* want_pc_base: PC-relative operands resolve against the lift base,
             * not the runtime PC.  See is_pc_regname. */
            if (!mem_key_regpart_addr(self, f, regpart, 1, &base)) continue;
            addr = base + (uint64_t)offset;
        }
        mem_write(&f->mem, addr, v, size, f->is_big_endian);
    }
    Py_DECREF(deferred);
    return 0;
}

/* Read output: handles register, MEM_<hex>, MEM_<reg>_<off>. */
static uint64_t read_output_full(EvalC *self, Frame *f,
                                  const char *out_reg, int bit_start, int bit_end) {
    int width = bit_end - bit_start + 1;
    uint64_t val, m;

    if (strncmp(out_reg, "MEM_", 4) == 0) {
        const char *body = out_reg + 4;
        const char *last_us = strrchr(body, '_');
        if (!last_us) return 0;
        int size = atoi(last_us + 1);
        char head[128];
        Py_ssize_t hlen = last_us - body;
        if (hlen <= 0 || hlen >= (Py_ssize_t)sizeof(head)) return 0;
        memcpy(head, body, hlen); head[hlen] = 0;

        uint64_t addr;
        if (head[0] == '0' && head[1] == 'x') {
            addr = (uint64_t)strtoull(head, NULL, 16);
        } else if (head[0] == '-' && head[1] == '0' && head[2] == 'x') {
            addr = (uint64_t)(int64_t)strtoll(head, NULL, 16);
        } else {
            const char *inner = strrchr(head, '_');
            if (!inner) return 0;
            char regpart[128];
            Py_ssize_t rlen = inner - head;
            if (rlen <= 0 || rlen >= (Py_ssize_t)sizeof(regpart)) return 0;
            memcpy(regpart, head, rlen); regpart[rlen] = 0;
            int64_t offset = (int64_t)atoll(inner + 1);
            uint64_t base;
            if (!mem_key_regpart_addr(self, f, regpart, 0, &base)) return 0;
            addr = base + (uint64_t)offset;
        }
        val = mem_read(&f->mem, addr, size, f->is_big_endian);
        if (width >= 64) return val >> bit_start;
        m = ((uint64_t)1 << width) - 1;
        return (val >> bit_start) & m;
    }

    char up[16];
    if (!upper_into(up, sizeof(up), out_reg)) return 0;
    int off, sz;
    if (!reg_off_size(self, up, &off, &sz)) return 0;
    val = frame_read_reg(f, off, sz);

    if (width >= 64) return val >> bit_start;
    m = ((uint64_t)1 << width) - 1;
    return (val >> bit_start) & m;
}

/* Concrete output as a Python int: a WIDE (>64-bit) vector slice is read at full
 * width (native SIMD), a <=64-bit slice via the scalar read_output_full.  Used by
 * every evaluate_concrete* entry so an InstructionCellExpr over a wide output
 * returns the whole value (its XOR with the other polarity is the wide taint). */
static PyObject *output_pylong(EvalC *self, Frame *f, const char *out_reg, int bs, int be) {
    int width = be - bs + 1;
    if (width > 64) {
        char up[24]; int off, sz;
        if (upper_into(up, sizeof(up), out_reg) && reg_off_size(self, up, &off, &sz))
            return read_wide_pylong(f, (long)off + (bs / 8), width / 8, f->is_big_endian);
        return PyLong_FromLong(0);
    }
    return PyLong_FromUnsignedLongLong(read_output_full(self, f, out_reg, bs, be));
}

/* ──────────── Type lifecycle ──────────── */

static PyObject *EvalC_new(PyTypeObject *type, PyObject *args, PyObject *kw) {
    (void)args; (void)kw;
    EvalC *self = (EvalC *)type->tp_alloc(type, 0);
    if (!self) return NULL;
    memset(&self->frame_a, 0, sizeof(Frame));
    memset(&self->frame_b, 0, sizeof(Frame));
    memset(&self->frame_t, 0, sizeof(Frame));
    /* An all-zero mem hash is not an EMPTY one: slot 0 would read as the
     * live key 0 and every probe for another address would scan forever. */
    mem_clear(&self->frame_a.mem);
    mem_clear(&self->frame_b.mem);
    mem_clear(&self->frame_t.mem);
    memset(self->frame_pool, 0, sizeof(self->frame_pool));
    for (int i = 0; i < RECYCLE_POOL; i++) mem_clear(&self->frame_pool[i].mem);
    self->recycle_count = 0;
    self->pool_idx = 0;
    self->recycle_active = 0;
    /* Frame recycling is ON by default (bit-exact; shares an instruction's
     * result+flags cell executions).  Set MICROTAINT_RECYCLE_FRAMES=0 to
     * disable it (A/B debugging / measuring the unshared cost). */
    { const char *e = getenv("MICROTAINT_RECYCLE_FRAMES");
      self->recycle_enabled = (e && e[0] == '0' && e[1] == '\0') ? 0 : 1; }
    self->arch = NULL;
    self->get_decoded_fn = NULL;
    self->fallback_exc = NULL;
    self->bundle_cache = PyDict_New();
    self->native_calls = 0;
    self->fallback_calls = 0;
    self->n_regs = 0;
    for (int i = 0; i < REG_HASH_CAP; i++) self->reg_hash[i] = REG_HASH_EMPTY;
    self->pc_off = 0;
    self->pc_sz = 0;
    return (PyObject *)self;
}

static int EvalC_init(EvalC *self, PyObject *args, PyObject *kw) {
    (void)kw;
    PyObject *arch;
    if (!PyArg_ParseTuple(args, "O", &arch)) return -1;
    Py_XDECREF(self->arch);
    self->arch = arch; Py_INCREF(arch);

    /* Target byte order, derived from the architecture name exactly as
     * CellSimulator and _PCodeFrame do (a trailing "BE").  The register file is
     * byte-offset indexed, so this decides where a sub-register lives; without it
     * a BE target reads the wrong bytes and the differential silently collapses. */
    {
        PyObject *arch_str = PyObject_Str(arch);
        int be = 0;
        if (arch_str) {
            const char *cs = PyUnicode_AsUTF8(arch_str);
            if (cs) {
                size_t n = strlen(cs);
                be = (n >= 2 && (cs[n-2] == 'B' || cs[n-2] == 'b')
                             && (cs[n-1] == 'E' || cs[n-1] == 'e'));
            }
            Py_DECREF(arch_str);
        }
        self->frame_a.is_big_endian = be;
        self->frame_b.is_big_endian = be;
        self->frame_t.is_big_endian = be;
        for (int _i = 0; _i < RECYCLE_POOL; _i++) self->frame_pool[_i].is_big_endian = be;
    }

    PyObject *cell_mod = PyImport_ImportModule("microtaint.instrumentation.cell");
    if (!cell_mod) return -1;
    self->get_decoded_fn = PyObject_GetAttrString(cell_mod, "_get_decoded");
    self->fallback_exc   = PyObject_GetAttrString(cell_mod, "PCodeFallbackNeeded");
    PyObject *build_fn   = PyObject_GetAttrString(cell_mod, "_build_reg_maps");
    Py_DECREF(cell_mod);
    if (!self->get_decoded_fn || !self->fallback_exc || !build_fn) {
        Py_XDECREF(build_fn); return -1;
    }

    PyObject *result = PyObject_CallFunctionObjArgs(build_fn, arch, NULL);
    Py_DECREF(build_fn);
    if (!result || !PyTuple_Check(result) || PyTuple_GET_SIZE(result) < 2) {
        Py_XDECREF(result); return -1;
    }
    PyObject *offsets = PyTuple_GET_ITEM(result, 0);
    PyObject *sizes   = PyTuple_GET_ITEM(result, 1);

    PyObject *key, *val;
    Py_ssize_t pos = 0;
    self->n_regs = 0;
    while (PyDict_Next(offsets, &pos, &key, &val) && self->n_regs < MAX_REGS) {
        if (!PyUnicode_Check(key)) continue;
        const char *name = PyUnicode_AsUTF8(key);
        if (!name) continue;
        int off = (int)PyLong_AsLong(val);
        if (PyErr_Occurred()) { PyErr_Clear(); continue; }
        PyObject *sz_obj = PyDict_GetItem(sizes, key);
        int sz = sz_obj ? (int)PyLong_AsLong(sz_obj) : 8;
        if (PyErr_Occurred()) { PyErr_Clear(); sz = 8; }
        RegEntry *e = &self->reg_table[self->n_regs++];
        size_t nlen = strlen(name);
        if (nlen >= sizeof(e->name)) nlen = sizeof(e->name) - 1;
        memcpy(e->name, name, nlen);
        e->name[nlen] = 0;
        for (size_t i = 0; i < nlen; i++)
            if (e->name[i] >= 'a' && e->name[i] <= 'z') e->name[i] -= 32;
        e->off = off;
        e->sz  = sz;
        reg_hash_insert(self, e->name, self->n_regs - 1);
    }
    Py_DECREF(result);

    /* PC: try RIP, EIP, PC */
    static const char *PC_NAMES[] = {"RIP","EIP","PC",NULL};
    for (int i = 0; PC_NAMES[i]; i++) {
        int off = reg_offset_in(self->reg_table, self->n_regs, PC_NAMES[i]);
        if (off >= 0) {
            self->pc_off = off;
            self->pc_sz  = reg_size_in(self->reg_table, self->n_regs, PC_NAMES[i]);
            self->frame_a.arch_pc_off = off;
            self->frame_a.arch_pc_sz  = self->pc_sz;
            self->frame_b.arch_pc_off = off;
            self->frame_b.arch_pc_sz  = self->pc_sz;
            /* The frame-recycle pool frames execute branch instructions too,
             * so they need the same PC seed; without it a relative-branch
             * target computes from PC=0 and the recycled frame reports a wrong
             * (zero) PC, collapsing the control-flow taint differential. */
            for (int _i = 0; _i < RECYCLE_POOL; _i++) {
                self->frame_pool[_i].arch_pc_off = off;
                self->frame_pool[_i].arch_pc_sz  = self->pc_sz;
            }
            break;
        }
    }

#ifdef MICROTAINT_HAVE_REEXEC
    /* Native re-execution (4th path).  Enabled only when MICROTAINT_REEXEC=1 and
     * reexec supports the target on this host (reexec_arch_reg_count > 0).  The
     * register list + cpu_state mapping is owned by reexec; here we only resolve
     * each reexec register NAME to its frame (offset,size).  ISA-agnostic. */
    self->reexec_enabled = 0;
    self->reexec_n_regs = 0;
    self->reexec_hits = 0;
    self->reexec_arch[0] = 0;
    {
        const char *ev = getenv("MICROTAINT_REEXEC");
        int want = (ev && ev[0] == '1' && ev[1] == '\0');
        PyObject *as = PyObject_Str(self->arch);
        if (as) {
            const char *s = PyUnicode_AsUTF8(as);
            if (s) { strncpy(self->reexec_arch, s, sizeof(self->reexec_arch) - 1); }
            Py_DECREF(as);
        }
        int n = want ? reexec_arch_reg_count(self->reexec_arch) : 0;
        if (n > 0 && n <= REEXEC_MAX_REGS) {
            for (int i = 0; i < n; i++) {
                const char *nm = reexec_arch_reg_name(self->reexec_arch, i);
                int off = -1, sz = 8;
                if (nm) reg_off_size(self, nm, &off, &sz);
                self->reexec_reg_off[i] = off;
                self->reexec_reg_sz[i] = sz;
            }
            self->reexec_n_regs = n;
            self->reexec_enabled = 1;
        }
    }
#endif

    return 0;
}

static void EvalC_dealloc(EvalC *self) {
    Py_XDECREF(self->arch);
    Py_XDECREF(self->get_decoded_fn);
    Py_XDECREF(self->fallback_exc);
    Py_XDECREF(self->bundle_cache);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

/* ──────────── Common: hex → bytes for instruction key ──────────── */

static PyObject *hex_to_bytes(const char *hex) {
    Py_ssize_t hlen = strlen(hex);
    Py_ssize_t blen = hlen / 2;
    if (blen > 32) blen = 32;
    uint8_t buf[32];
    for (Py_ssize_t i = 0; i < blen; i++) {
        char p[3] = {hex[i*2], hex[i*2+1], 0};
        buf[i] = (uint8_t)strtoul(p, NULL, 16);
    }
    return PyBytes_FromStringAndSize((char*)buf, blen);
}

/* Read cell.instruction (hex string) → bytes object, NULL on error */
static PyObject *cell_instr_bytes(PyObject *cell_obj) {
    PyObject *hex = PyObject_GetAttrString(cell_obj, "instruction");
    if (!hex) return NULL;
    const char *s = PyUnicode_AsUTF8(hex);
    if (!s) { Py_DECREF(hex); return NULL; }
    PyObject *r = hex_to_bytes(s);
    Py_DECREF(hex);
    return r;
}

/* Read cell.out_reg / out_bit_start / out_bit_end into out params.
 * Returns newly-allocated copy of out_reg in *out_reg_copy (caller frees).
 * On error returns -1 and sets exception. */
static int cell_output_info(PyObject *cell_obj, char **out_reg_copy,
                             int *bit_start, int *bit_end) {
    *out_reg_copy = NULL;
    PyObject *r = PyObject_GetAttrString(cell_obj, "out_reg");
    PyObject *bs = PyObject_GetAttrString(cell_obj, "out_bit_start");
    PyObject *be = PyObject_GetAttrString(cell_obj, "out_bit_end");
    if (!r || !bs || !be) {
        Py_XDECREF(r); Py_XDECREF(bs); Py_XDECREF(be);
        return -1;
    }
    const char *s = PyUnicode_AsUTF8(r);
    if (!s) { Py_DECREF(r); Py_DECREF(bs); Py_DECREF(be); return -1; }
    *out_reg_copy = strdup(s);
    *bit_start = (int)PyLong_AsLong(bs);
    *bit_end   = (int)PyLong_AsLong(be);
    Py_DECREF(r); Py_DECREF(bs); Py_DECREF(be);
    return 0;
}

/* ──────────────────────────────────────────────────────────────────
 * Fast-path C API for circuit_c
 * ──────────────────────────────────────────────────────────────────
 * A compile-time-resolved cell handle that pre-extracts everything
 * we need from a Python InstructionCellExpr.  Compiled once per cell
 * (currently cached implicitly — the bundle is pulled from get_bundle
 * which is cached on bytestring), but the handle struct itself stores
 * the parsed bytes and out_reg info to avoid repeated GetAttr calls.
 */
typedef struct {
    /* Bundle key bytes — owned PyObject (interned by us). */
    PyObject *instr_bytes;
    /* Output register: pre-resolved offset & size, plus bit window */
    int       out_off;
    int       out_sz;
    int       bit_start;
    int       bit_end;
    /* Cell out_reg name as a C string for read_output_full's MEM/EFLAGS path */
    char      out_reg[16];
    /* Cached resolved offsets for each input name (parallel to inputs list) */
    int       n_inputs;
    int       inp_off[16];
    int       inp_sz[16];
    /* Memory inputs.  A cell input keyed MEM_<...> carries an already-computed
     * value (the caller pushes it) that must be written to the frame's memory,
     * not a register.  inp_is_mem[i]=1 marks it, and inp_off[i] is left -1 so the
     * register-load pass skips it.  Address form:
     *   Format-A (static):  inp_mem_base_off[i] < 0, inp_mem_addr[i] = abs addr.
     *   Format-B (reg-rel): inp_mem_base_off/sz[i] locate the base register in the
     *                        frame and inp_mem_off[i] is the signed byte offset.
     * inp_sz[i] is the access size in bytes for a memory input. */
    int       inp_is_mem[16];
    uint64_t  inp_mem_addr[16];
    int       inp_mem_base_off[16];
    int       inp_mem_base_sz[16];
    int64_t   inp_mem_off[16];
    /* Whether out_reg requires the slow read_output_full path (MEM_ / EFLAGS) */
    int       use_slow_read;
} CellHandle;

/* Build a CellHandle from a Python InstructionCellExpr.
 * Caller owns the handle and must free instr_bytes via Py_DECREF. */
static int cell_handle_init(EvalC *self, PyObject *cell_obj,
                             const char **input_names, int n_inputs,
                             CellHandle *h) {
    /* Get instruction hex → bytes (interned to share with bundle cache) */
    PyObject *hex_obj = PyObject_GetAttrString(cell_obj, "instruction");
    if (!hex_obj) return -1;
    const char *hex_str = PyUnicode_AsUTF8(hex_obj);
    if (!hex_str) { Py_DECREF(hex_obj); return -1; }
    Py_ssize_t hlen = strlen(hex_str);
    Py_ssize_t blen = hlen / 2;
    if (blen > 32) blen = 32;
    uint8_t buf[32];
    for (Py_ssize_t i = 0; i < blen; i++) {
        char p[3] = {hex_str[i*2], hex_str[i*2+1], 0};
        buf[i] = (uint8_t)strtoul(p, NULL, 16);
    }
    h->instr_bytes = PyBytes_FromStringAndSize((char*)buf, blen);
    Py_DECREF(hex_obj);
    if (!h->instr_bytes) return -1;

    /* out_reg / bit_start / bit_end */
    PyObject *r  = PyObject_GetAttrString(cell_obj, "out_reg");
    PyObject *bs = PyObject_GetAttrString(cell_obj, "out_bit_start");
    PyObject *be = PyObject_GetAttrString(cell_obj, "out_bit_end");
    if (!r || !bs || !be) {
        Py_XDECREF(r); Py_XDECREF(bs); Py_XDECREF(be);
        Py_DECREF(h->instr_bytes); return -1;
    }
    const char *out_reg = PyUnicode_AsUTF8(r);
    h->bit_start = (int)PyLong_AsLong(bs);
    h->bit_end   = (int)PyLong_AsLong(be);
    Py_DECREF(bs); Py_DECREF(be);

    /* Detect whether out_reg needs the slow path (MEM_*).
     * Fast path uses direct frame_read_reg + masking. */
    int needs_slow = 0;
    if (strncmp(out_reg, "MEM_", 4) == 0 || strncmp(out_reg, "mem_", 4) == 0) {
        needs_slow = 1;
    }
    h->use_slow_read = needs_slow;

    /* Resolve out_reg → (offset, size) for the fast path */
    char up[16];
    if (!upper_into(up, sizeof(up), out_reg)) { Py_DECREF(r); Py_DECREF(h->instr_bytes); return -1; }
    if (!reg_off_size(self, up, &h->out_off, &h->out_sz)) {
        h->out_off = -1; /* signal: must use slow path */
        h->use_slow_read = 1;
    }
    /* Save out_reg name (for slow path) */
    size_t orlen = strlen(out_reg);
    if (orlen >= sizeof(h->out_reg)) orlen = sizeof(h->out_reg) - 1;
    memcpy(h->out_reg, out_reg, orlen);
    h->out_reg[orlen] = 0;
    Py_DECREF(r);

    /* Pre-resolve input names.  Register inputs -> (offset, size); memory inputs
     * (MEM_<...>) -> parsed address form (mirrors load_flat's Pass 2 so the fast
     * path resolves the identical address the flat/Unicorn paths would). */
    h->n_inputs = (n_inputs > 16) ? 16 : n_inputs;
    for (int i = 0; i < h->n_inputs; i++) {
        const char *nm = input_names[i];
        h->inp_is_mem[i]      = 0;
        h->inp_off[i]         = -1;
        h->inp_sz[i]          = 8;
        h->inp_mem_base_off[i] = -1;

        if (strncmp(nm, "MEM_", 4) == 0 || strncmp(nm, "mem_", 4) == 0) {
            const char *body = nm + 4;
            const char *last_us = strrchr(body, '_');
            if (!last_us) continue;                 /* malformed: skip (loads nothing) */
            int msize = atoi(last_us + 1);
            char head[128];
            Py_ssize_t hlen = last_us - body;
            if (hlen <= 0 || hlen >= (Py_ssize_t)sizeof(head)) continue;
            memcpy(head, body, hlen); head[hlen] = 0;

            if (head[0] == '0' && head[1] == 'x') {
                h->inp_mem_addr[i]     = (uint64_t)strtoull(head, NULL, 16);
                h->inp_mem_base_off[i] = -1;         /* static */
                h->inp_is_mem[i]       = 1;
                h->inp_sz[i]           = msize;
            } else if (head[0] == '-' && head[1] == '0' && head[2] == 'x') {
                h->inp_mem_addr[i]     = (uint64_t)(int64_t)strtoll(head, NULL, 16);
                h->inp_mem_base_off[i] = -1;
                h->inp_is_mem[i]       = 1;
                h->inp_sz[i]           = msize;
            } else {
                const char *inner = strrchr(head, '_');
                if (!inner) continue;
                char regname[64];
                Py_ssize_t rlen = inner - head;
                if (rlen <= 0 || rlen >= (Py_ssize_t)sizeof(regname)) continue;
                for (int j = 0; j < rlen; j++) {
                    char c = head[j];
                    regname[j] = (c >= 'a' && c <= 'z') ? c - 32 : c;
                }
                regname[rlen] = 0;
                int roff, rsz;
                if (!reg_off_size(self, regname, &roff, &rsz)) continue;
                int64_t moff = (int64_t)atoll(inner + 1);
                if (is_pc_regname(regname)) {
                    /* PC-relative: the p-code has the address baked at the lift
                     * base, so resolve it statically there rather than against
                     * the runtime PC (see is_pc_regname). */
                    h->inp_mem_addr[i]     = (uint64_t)CELL_LIFT_BASE + (uint64_t)moff;
                    h->inp_mem_base_off[i] = -1;
                    h->inp_is_mem[i]       = 1;
                    h->inp_sz[i]           = msize;
                    continue;
                }
                h->inp_mem_base_off[i] = roff;
                h->inp_mem_base_sz[i]  = rsz;
                h->inp_mem_off[i]      = moff;
                h->inp_is_mem[i]       = 1;
                h->inp_sz[i]           = msize;
            }
            continue;
        }

        char up_in[32];
        upper_into(up_in, sizeof(up_in), nm);
        int off, sz;
        if (reg_off_size(self, up_in, &off, &sz)) {
            h->inp_off[i] = off;
            h->inp_sz[i]  = sz;
        }
    }
    return 0;
}

/* Load a cell's inputs into frame f: registers first, then memory operands
 * (a register-relative address resolves against a base register loaded in the
 * first pass), mirroring load_flat's two-pass order.  Each pushed value is the
 * already-computed corner (register or memory).  Used by both the frame-recycle
 * miss path and the unshared path so memory inputs are never dropped. */
static inline void load_cell_frame(Frame *f, CellHandle *h, const uint64_t *input_values) {
    for (int i = 0; i < h->n_inputs; i++) {
        if (h->inp_is_mem[i] || h->inp_off[i] < 0) continue;
        frame_write_reg(f, h->inp_off[i], h->inp_sz[i], mask64(input_values[i], h->inp_sz[i]));
    }
    for (int i = 0; i < h->n_inputs; i++) {
        if (!h->inp_is_mem[i]) continue;
        uint64_t addr;
        if (h->inp_mem_base_off[i] < 0) {
            addr = h->inp_mem_addr[i];
        } else {
            uint64_t base = frame_read_reg(f, h->inp_mem_base_off[i], h->inp_mem_base_sz[i]);
            addr = base + (uint64_t)h->inp_mem_off[i];
        }
        mem_write(&f->mem, addr, input_values[i], h->inp_sz[i], f->is_big_endian);
    }
}

#ifdef MICROTAINT_HAVE_REEXEC
/* Native re-execution 4th path: run a register-only AMD64 instruction on the
 * host CPU instead of interpreting its p-code.  The frame already holds the
 * (polarised) input registers via load_cell_frame; on success the frame holds
 * the post-execution register+flag state -- bit-identical to execute_decoded on
 * every defined output -- and 1 is returned.  On any fault or error 0 is
 * returned and the caller falls back to SLEIGH (execute_decoded). */
static inline int reexec_try(EvalC *self, Frame *f, CellHandle *h) {
    char *ib; Py_ssize_t iblen;
    if (PyBytes_AsStringAndSize(h->instr_bytes, &ib, &iblen) != 0) { PyErr_Clear(); return 0; }
    int n = self->reexec_n_regs;
    uint64_t rv[REEXEC_MAX_REGS];
    for (int i = 0; i < n; i++)
        rv[i] = (self->reexec_reg_off[i] >= 0)
            ? frame_read_reg(f, self->reexec_reg_off[i], self->reexec_reg_sz[i]) : 0;
    if (reexec_run_regs(self->reexec_arch, (const unsigned char *)ib, (int)iblen, rv, n) != 0)
        return 0;  /* fault / unsupported -> fall back to SLEIGH */
    for (int i = 0; i < n; i++)
        if (self->reexec_reg_off[i] >= 0)
            frame_write_reg(f, self->reexec_reg_off[i], self->reexec_reg_sz[i], rv[i]);
    return 1;
}
#endif

/* Fast-path cell call — used by circuit_c via PyCapsule.
 *
 * Inputs: pre-built CellHandle, packed uint64 values (one per input).
 *
 * Returns: 0 on success (out_value populated), 1 on fallback needed
 * (caller raises PCodeFallbackNeeded), -1 on hard error. */
static int cell_eval_fast(EvalC *self, CellHandle *h,
                           const uint64_t *input_values,
                           uint64_t *out_value) {
    DecodedBundle *bundle = get_bundle(self, h->instr_bytes);
    if (!bundle) {
        self->fallback_calls++;
        return -1;
    }
    if (bundle->has_fallback) {
        self->fallback_calls++;
        return 1;  /* fallback */
    }

    Frame *f;
    int n = h->n_inputs;
    uint64_t v;  /* declared before read_slice: label (C: no decl right after label) */

    /* frame-recycle frame sharing: reuse an already-executed frame with the identical
     * loaded state (same bundle + same (off,sz,val) for every input) so this
     * instruction's other output slices skip re-execution. Bit-exact. */
    if (self->recycle_active && n <= RECYCLE_MAX_INPUTS) {
        for (int e = 0; e < self->recycle_count; e++) {
            RecycleEntry *pe = &self->recycle_cache[e];
            if (pe->bundle != (const void *)bundle || pe->n != n) continue;
            int match = 1;
            for (int i = 0; i < n; i++) {
                if (pe->off[i] != h->inp_off[i] || pe->sz[i] != h->inp_sz[i]
                        || pe->vals[i] != input_values[i]) { match = 0; break; }
            }
            if (match) {
                f = &self->frame_pool[pe->frame_idx];  /* HIT: no execute */
                goto read_slice;
            }
        }
        if (self->pool_idx < RECYCLE_POOL) {
            int fidx = self->pool_idx;
            f = &self->frame_pool[fidx];
            frame_clear(f);
            load_cell_frame(f, h, input_values);
#ifdef MICROTAINT_HAVE_REEXEC
            if (self->reexec_enabled && bundle->reexec_ok && reexec_try(self, f, h)) {
                self->native_calls++;
                self->reexec_hits++;
            } else
#endif
            if (execute_decoded(f, bundle) == EXEC_FALLBACK) {
                self->fallback_calls++;
                return 1;  /* pool frame left unused; pool_idx not advanced */
            } else {
                self->native_calls++;
            }
            self->pool_idx = fidx + 1;
            RecycleEntry *pe = &self->recycle_cache[self->recycle_count++];
            pe->bundle = (const void *)bundle;
            pe->n = n;
            pe->frame_idx = fidx;
            for (int i = 0; i < n; i++) {
                pe->off[i] = h->inp_off[i];
                pe->sz[i] = h->inp_sz[i];
                pe->vals[i] = input_values[i];
            }
            goto read_slice;
        }
        /* pool/cache exhausted: fall through to the unshared frame_a path */
    }

    f = &self->frame_a;
    frame_clear(f);
    load_cell_frame(f, h, input_values);

#ifdef MICROTAINT_HAVE_REEXEC
    if (self->reexec_enabled && bundle->reexec_ok && reexec_try(self, f, h)) {
        self->native_calls++;
        self->reexec_hits++;
    } else
#endif
    if (execute_decoded(f, bundle) == EXEC_FALLBACK) {
        self->fallback_calls++;
        return 1;
    } else {
        self->native_calls++;
    }

read_slice:
    /* Read output: fast path uses pre-resolved (off, sz) + direct masking.
     * native_calls is incremented at the execute sites above (once per real
     * execution), so a shared-frame HIT reads with no execute and no count. */
    if (h->use_slow_read || h->out_off < 0) {
        v = read_output_full(self, f, h->out_reg, h->bit_start, h->bit_end);
    } else {
        uint64_t raw = frame_read_reg(f, h->out_off, h->out_sz);
        int width = h->bit_end - h->bit_start + 1;
        uint64_t m = (width >= 64) ? UINT64_MAX : (((uint64_t)1 << width) - 1);
        v = (raw >> h->bit_start) & m;
    }
    *out_value = v;
    return 0;
}

/* Build a CellHandle and return it as a PyCapsule for circuit_c to keep.
 * Args: (cell_obj, list_of_input_names_in_order)
 * Returns: PyCapsule wrapping a CellHandle*. */
static void cell_handle_destructor(PyObject *cap) {
    CellHandle *h = (CellHandle *)PyCapsule_GetPointer(cap, "CellHandle");
    if (h) {
        Py_XDECREF(h->instr_bytes);
        free(h);
    }
}

static PyObject *EvalC_make_cell_handle(EvalC *self, PyObject *args) {
    PyObject *cell_obj, *names_list;
    if (!PyArg_ParseTuple(args, "OO", &cell_obj, &names_list)) return NULL;
    if (!PyList_Check(names_list)) {
        PyErr_SetString(PyExc_TypeError, "names must be a list");
        return NULL;
    }
    int n = (int)PyList_GET_SIZE(names_list);
    if (n > 16) {
        PyErr_SetString(PyExc_ValueError, "too many cell inputs (>16)");
        return NULL;
    }
    const char *names[16];
    for (int i = 0; i < n; i++) {
        PyObject *s = PyList_GET_ITEM(names_list, i);
        names[i] = PyUnicode_AsUTF8(s);
        if (!names[i]) return NULL;
    }
    CellHandle *h = (CellHandle *)calloc(1, sizeof(CellHandle));
    if (!h) { PyErr_NoMemory(); return NULL; }
    if (cell_handle_init(self, cell_obj, names, n, h) < 0) {
        free(h);
        return NULL;
    }
    return PyCapsule_New(h, "CellHandle", cell_handle_destructor);
}

/* Export the fast-call function and the EvalC->fallback_exc via a
 * single capsule.  circuit_c retrieves these via PyCapsule_Import. */
typedef struct {
    int (*cell_eval_fast)(EvalC *self, CellHandle *h,
                          const uint64_t *input_values, uint64_t *out_value);
    PyObject *(*get_fallback_exc)(EvalC *self);
    /* frame-recycle: arm/clear the per-evaluate frame cache. Called once per top-level
     * evaluate by circuit_c. On by default; disabled by MICROTAINT_RECYCLE_FRAMES=0. */
    void (*reset_frame_cache)(EvalC *self, int enable);
    PyTypeObject *evaluator_type;
} CellCAPI;

static PyObject *get_fallback_exc_impl(EvalC *self) {
    return self->fallback_exc;
}

static void reset_frame_cache_impl(EvalC *self, int enable) {
    if (!self->recycle_enabled) { self->recycle_active = 0; return; }
    self->recycle_active = enable ? 1 : 0;
    self->recycle_count  = 0;
    self->pool_idx     = 0;
}

static CellCAPI _cell_capi = {
    .cell_eval_fast    = cell_eval_fast,
    .get_fallback_exc  = get_fallback_exc_impl,
    .reset_frame_cache = reset_frame_cache_impl,
    .evaluator_type    = &EvalCType,
};

static PyObject *EvalC_evaluate_concrete(EvalC *self, PyObject *args) {
    PyObject *cell_obj, *flat_inputs;
    if (!PyArg_ParseTuple(args, "OO", &cell_obj, &flat_inputs)) return NULL;

    PyObject *ib = cell_instr_bytes(cell_obj);
    if (!ib) return NULL;
    DecodedBundle *bundle = get_bundle(self, ib);
    Py_DECREF(ib);
    if (!bundle) { self->fallback_calls++; return NULL; }
    if (bundle->has_fallback) {
        self->fallback_calls++;
        PyErr_SetString(self->fallback_exc, "instruction requires Unicorn");
        return NULL;
    }

    char *out_reg = NULL; int bs, be;
    if (cell_output_info(cell_obj, &out_reg, &bs, &be) < 0) return NULL;

    Frame *f = &self->frame_a;
    frame_clear(f);
    if (load_flat(self, f, flat_inputs) < 0) { free(out_reg); return NULL; }

    if (execute_decoded(f, bundle) == EXEC_FALLBACK) {
        free(out_reg);
        self->fallback_calls++;
        PyErr_SetString(self->fallback_exc, "execution requires Unicorn");
        return NULL;
    }
    PyObject *out = output_pylong(self, f, out_reg, bs, be);
    free(out_reg);
    self->native_calls++;
    return out;
}

static PyObject *EvalC_evaluate_concrete_state(EvalC *self, PyObject *args) {
    PyObject *cell_obj, *regs_dict, *mem_dict;
    if (!PyArg_ParseTuple(args, "OOO", &cell_obj, &regs_dict, &mem_dict)) return NULL;

    PyObject *ib = cell_instr_bytes(cell_obj);
    if (!ib) return NULL;
    DecodedBundle *bundle = get_bundle(self, ib);
    Py_DECREF(ib);
    if (!bundle) { self->fallback_calls++; return NULL; }
    if (bundle->has_fallback) {
        self->fallback_calls++;
        PyErr_SetString(self->fallback_exc, "instruction requires Unicorn");
        return NULL;
    }

    char *out_reg = NULL; int bs, be;
    if (cell_output_info(cell_obj, &out_reg, &bs, &be) < 0) return NULL;

    Frame *f = &self->frame_a;
    frame_clear(f);
    load_regs_state(self, f, regs_dict);
    load_mem_state(self, f, mem_dict);

    if (execute_decoded(f, bundle) == EXEC_FALLBACK) {
        free(out_reg);
        self->fallback_calls++;
        PyErr_SetString(self->fallback_exc, "execution requires Unicorn");
        return NULL;
    }
    PyObject *out = output_pylong(self, f, out_reg, bs, be);
    free(out_reg);
    self->native_calls++;
    return out;
}

/* Avalanche floor: an input is tainted iff its value differs between the V|T
 * (or_inputs) and V&~T (and_inputs) polarities.  Returns 1 if ANY does. */
static int any_input_differs(PyObject *or_inputs, PyObject *and_inputs) {
    PyObject *key, *va;
    Py_ssize_t pos = 0;
    while (PyDict_Next(or_inputs, &pos, &key, &va)) {
        PyObject *vb = PyDict_GetItem(and_inputs, key);  /* borrowed, may be NULL */
        if (vb == NULL) {
            if (PyObject_IsTrue(va)) return 1;   /* absent in and -> differs iff va != 0 */
            continue;
        }
        int ne = PyObject_RichCompareBool(va, vb, Py_NE);
        if (ne < 0) { PyErr_Clear(); continue; }
        if (ne) return 1;
    }
    return 0;
}

static PyObject *EvalC_evaluate_differential(EvalC *self, PyObject *args) {
    PyObject *cell_obj, *or_inputs, *and_inputs;
    if (!PyArg_ParseTuple(args, "OOO", &cell_obj, &or_inputs, &and_inputs)) return NULL;

    PyObject *ib = cell_instr_bytes(cell_obj);
    if (!ib) return NULL;
    DecodedBundle *bundle = get_bundle(self, ib);
    Py_DECREF(ib);
    if (!bundle) { self->fallback_calls++; return NULL; }
    /* Opaque data op (shuffle / crypto / float SIMD): avalanche the whole output
     * slice if any input is tainted -- no concrete execution, no Unicorn. */
    if (bundle->avalanche_ok) {
        char *av_reg = NULL; int av_bs, av_be;
        if (cell_output_info(cell_obj, &av_reg, &av_bs, &av_be) < 0) return NULL;
        free(av_reg);
        int width = av_be - av_bs + 1;
        int differ = any_input_differs(or_inputs, and_inputs);
        self->native_calls++;
        if (!differ) return PyLong_FromLong(0);
        if (width > 64) {
            /* Wide output: full mask of `width` bits as a Python int. */
            PyObject *one = PyLong_FromLong(1);
            PyObject *w = PyLong_FromLong(width);
            PyObject *sh = one && w ? PyNumber_Lshift(one, w) : NULL;
            PyObject *mask = sh ? PyNumber_Subtract(sh, one) : NULL;
            Py_XDECREF(one); Py_XDECREF(w); Py_XDECREF(sh);
            return mask;
        }
        uint64_t full = (width >= 64) ? 0xFFFFFFFFFFFFFFFFULL
                                      : (((uint64_t)1 << width) - 1);
        return PyLong_FromUnsignedLongLong(full);
    }
    if (bundle->has_fallback) {
        self->fallback_calls++;
        PyErr_SetString(self->fallback_exc, "instruction requires Unicorn");
        return NULL;
    }

    char *out_reg = NULL; int bs, be;
    if (cell_output_info(cell_obj, &out_reg, &bs, &be) < 0) return NULL;

    Frame *fa = &self->frame_a;
    Frame *fb = &self->frame_b;
    frame_clear(fa);
    frame_clear(fb);
    if (load_flat(self, fa, or_inputs)  < 0) { free(out_reg); return NULL; }
    if (load_flat(self, fb, and_inputs) < 0) { free(out_reg); return NULL; }

    int rc_a = execute_decoded(fa, bundle);
    int rc_b = execute_decoded(fb, bundle);
    if (rc_a == EXEC_FALLBACK || rc_b == EXEC_FALLBACK) {
        free(out_reg);
        self->fallback_calls++;
        PyErr_SetString(self->fallback_exc, "execution requires Unicorn");
        return NULL;
    }
    /* Native wide SIMD output (>64-bit slice): read the full width per lane and
     * return the wide Python-int taint -- no per-8-byte-lane VL_ splitting. */
    int width = be - bs + 1;
    if (width > 64) {
        char up[24];
        int off, sz;
        self->native_calls++;
        if (upper_into(up, sizeof(up), out_reg) && reg_off_size(self, up, &off, &sz)) {
            PyObject *pa = read_wide_pylong(fa, (long)off + (bs / 8), width / 8, fa->is_big_endian);
            PyObject *pb = read_wide_pylong(fb, (long)off + (bs / 8), width / 8, fb->is_big_endian);
            free(out_reg);
            if (!pa || !pb) { Py_XDECREF(pa); Py_XDECREF(pb); return NULL; }
            PyObject *r = PyNumber_Xor(pa, pb);
            Py_DECREF(pa); Py_DECREF(pb);
            return r;
        }
        free(out_reg);
        return PyLong_FromLong(0);
    }
    uint64_t va = read_output_full(self, fa, out_reg, bs, be);
    uint64_t vb = read_output_full(self, fb, out_reg, bs, be);
    free(out_reg);
    self->native_calls++;
    return PyLong_FromUnsignedLongLong(va ^ vb);
}

/* evaluate_concrete_flat(cell, flat_inputs, ctx_input_values=None) -> int
 *
 * Same as evaluate_concrete but takes a flat dict in cell.pyx format directly,
 * skipping the MachineState construction in ast.pyx _build_machine_state.
 *
 * The optional ctx_input_values is consulted only for resolving MEM_<reg>_<off>_<size>
 * keys when no equivalent MEM_ key is in flat_inputs (currently load_flat handles
 * this from the dict itself, so ctx_input_values is reserved for future use).
 *
 * Caller invariant: flat_inputs uses the same key format as evaluate_concrete:
 *   "REG_NAME" -> int        (uppercase or lowercase OK)
 *   "MEM_<hex>_<size>"       static address
 *   "MEM_<reg>_<signed_off>_<size>"  register-relative
 *   "MEM_<reg>+<idx>*<scale>_<signed_off>_<size>"  base+index
 */
static PyObject *EvalC_evaluate_concrete_flat(EvalC *self, PyObject *args) {
    PyObject *cell_obj, *flat_inputs;
    PyObject *_unused = NULL;
    if (!PyArg_ParseTuple(args, "OO|O", &cell_obj, &flat_inputs, &_unused)) return NULL;

    PyObject *ib = cell_instr_bytes(cell_obj);
    if (!ib) return NULL;
    DecodedBundle *bundle = get_bundle(self, ib);
    Py_DECREF(ib);
    if (!bundle) { self->fallback_calls++; return NULL; }
    if (bundle->has_fallback) {
        self->fallback_calls++;
        PyErr_SetString(self->fallback_exc, "instruction requires Unicorn");
        return NULL;
    }

    char *out_reg = NULL; int bs, be;
    if (cell_output_info(cell_obj, &out_reg, &bs, &be) < 0) return NULL;

    Frame *f = &self->frame_a;
    frame_clear(f);
    if (load_flat(self, f, flat_inputs) < 0) { free(out_reg); return NULL; }

    if (execute_decoded(f, bundle) == EXEC_FALLBACK) {
        free(out_reg);
        self->fallback_calls++;
        PyErr_SetString(self->fallback_exc, "execution requires Unicorn");
        return NULL;
    }
    PyObject *out = output_pylong(self, f, out_reg, bs, be);
    free(out_reg);
    self->native_calls++;
    return out;
}


/* taint_step(code, values, taints, out_names) -> (taints, values, cost) | None
 *
 * The one-pass per-op taint composer, exposed for validation and measurement.
 * `code` is the raw instruction bytes; `values` and `taints` map register names
 * to the concrete input state and its taint mask.  One call runs the whole
 * p-code program once and every requested output -- result registers and flags
 * alike -- reads its taint straight off the taint frame.
 *
 * Returns None when the pass declines (a shape it does not model), which the
 * caller must treat as "fall back to the monolithic differential", never as
 * "no taint".
 */
static PyObject *EvalC_taint_step(EvalC *self, PyObject *args) {
    PyObject *code_obj, *vals, *taints, *outs;
    if (!PyArg_ParseTuple(args, "OOOO", &code_obj, &vals, &taints, &outs))
        return NULL;
    if (!PyDict_Check(vals) || !PyDict_Check(taints)) {
        PyErr_SetString(PyExc_TypeError, "values and taints must be dicts");
        return NULL;
    }
    DecodedBundle *bundle = get_bundle(self, code_obj);
    if (!bundle) return NULL;
    if (bundle->has_fallback) Py_RETURN_NONE;

    Frame *f  = &self->frame_a;
    Frame *tf = &self->frame_t;
    frame_clear(f);
    frame_clear(tf);
    f->arch_pc_off  = (uint64_t)self->pc_off;
    f->arch_pc_sz   = self->pc_sz;
    tf->arch_pc_off = (uint64_t)self->pc_off;
    tf->arch_pc_sz  = self->pc_sz;
    load_regs_state(self, f, vals);
    load_regs_state(self, tf, taints);

    MtTaintCost tc;
    memset(&tc, 0, sizeof(tc));
    int rc = execute_decoded_t(f, tf, bundle, &tc);
    if (rc != EXEC_OK) Py_RETURN_NONE;

    PyObject *td = PyDict_New(), *vd = PyDict_New();
    if (!td || !vd) { Py_XDECREF(td); Py_XDECREF(vd); return NULL; }
    Py_ssize_t n = PySequence_Size(outs);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *item = PySequence_GetItem(outs, i);
        if (!item) { Py_DECREF(td); Py_DECREF(vd); return NULL; }
        const char *name = PyUnicode_AsUTF8(item);
        char up[24];
        int off, sz;
        if (name && upper_into(up, sizeof(up), name)
                 && reg_off_size(self, up, &off, &sz) && sz <= 8) {
            PyObject *tv = PyLong_FromUnsignedLongLong(frame_read_reg(tf, off, sz));
            PyObject *vv = PyLong_FromUnsignedLongLong(frame_read_reg(f,  off, sz));
            if (tv) { PyDict_SetItem(td, item, tv); Py_DECREF(tv); }
            if (vv) { PyDict_SetItem(vd, item, vv); Py_DECREF(vv); }
        }
        Py_DECREF(item);
    }
    PyObject *cost = Py_BuildValue(
        "{s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I}",
        "pcode_ops", tc.pcode_ops, "ops", tc.ops,
        "n_route", tc.n_route, "n_diff", tc.n_diff,
        "n_floor", tc.n_floor, "n_cube", tc.n_cube,
        "reads", tc.reads, "writes", tc.writes, "forks", tc.forks);
    if (!cost) { Py_DECREF(td); Py_DECREF(vd); return NULL; }
    return Py_BuildValue("(NNN)", td, vd, cost);
}

static PyObject *EvalC_stats(EvalC *self, PyObject *_unused) {
    (void)_unused;
    double total = self->native_calls + self->fallback_calls;
    double rate  = total > 0 ? self->fallback_calls / total : 0.0;
    long reexec_hits = 0;
#ifdef MICROTAINT_HAVE_REEXEC
    reexec_hits = self->reexec_hits;
#endif
    return Py_BuildValue("{s:i,s:i,s:d,s:l}",
        "native_calls",   self->native_calls,
        "fallback_calls", self->fallback_calls,
        "fallback_rate",  rate,
        "reexec_hits",    reexec_hits);
}

static PyObject *EvalC_get_native_calls(EvalC *self, void *_) { (void)_; return PyLong_FromLong(self->native_calls); }
static PyObject *EvalC_get_fallback_calls(EvalC *self, void *_) { (void)_; return PyLong_FromLong(self->fallback_calls); }
static int EvalC_set_native_calls(EvalC *self, PyObject *v, void *_) { (void)_; self->native_calls = (int)PyLong_AsLong(v); return 0; }
static int EvalC_set_fallback_calls(EvalC *self, PyObject *v, void *_) { (void)_; self->fallback_calls = (int)PyLong_AsLong(v); return 0; }
static PyObject *EvalC_get_fallback_rate(EvalC *self, void *_) {
    (void)_;
    double total = self->native_calls + self->fallback_calls;
    return PyFloat_FromDouble(total > 0 ? self->fallback_calls / total : 0.0);
}
/* _offsets / _sizes: Python dicts built from the reg_table for compat with
 * tests and external callers that read them.  Built lazily on access. */
static PyObject *EvalC_build_offsets(EvalC *self, int want_sizes) {
    PyObject *d = PyDict_New();
    if (!d) return NULL;
    for (int i = 0; i < self->n_regs; i++) {
        const RegEntry *e = &self->reg_table[i];
        PyObject *k = PyUnicode_FromString(e->name);
        PyObject *v = PyLong_FromLong(want_sizes ? e->sz : e->off);
        if (!k || !v) { Py_XDECREF(k); Py_XDECREF(v); Py_DECREF(d); return NULL; }
        PyDict_SetItem(d, k, v);
        Py_DECREF(k); Py_DECREF(v);
    }
    return d;
}
static PyObject *EvalC_get_offsets(EvalC *self, void *_) { (void)_; return EvalC_build_offsets(self, 0); }
static PyObject *EvalC_get_sizes  (EvalC *self, void *_) { (void)_; return EvalC_build_offsets(self, 1); }

static PyGetSetDef EvalC_getset[] = {
    {"native_calls",   (getter)EvalC_get_native_calls,   (setter)EvalC_set_native_calls,   NULL, NULL},
    {"fallback_calls", (getter)EvalC_get_fallback_calls, (setter)EvalC_set_fallback_calls, NULL, NULL},
    {"fallback_rate",  (getter)EvalC_get_fallback_rate,  NULL, NULL, NULL},
    {"_offsets",       (getter)EvalC_get_offsets,        NULL, NULL, NULL},
    {"_sizes",         (getter)EvalC_get_sizes,          NULL, NULL, NULL},
    {NULL}
};

static PyMethodDef EvalC_methods[] = {
    {"evaluate_differential",   (PyCFunction)EvalC_evaluate_differential,   METH_VARARGS, NULL},
    {"evaluate_concrete",       (PyCFunction)EvalC_evaluate_concrete,       METH_VARARGS, NULL},
    {"evaluate_concrete_state", (PyCFunction)EvalC_evaluate_concrete_state, METH_VARARGS, NULL},
    {"evaluate_concrete_flat",  (PyCFunction)EvalC_evaluate_concrete_flat,  METH_VARARGS, NULL},
    {"make_cell_handle",        (PyCFunction)EvalC_make_cell_handle,        METH_VARARGS, NULL},
    {"taint_step",              (PyCFunction)EvalC_taint_step,              METH_VARARGS, NULL},
    {"stats",                   (PyCFunction)EvalC_stats,                   METH_NOARGS,  NULL},
    {NULL}
};

static PyTypeObject EvalCType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name      = "cell_c.PCodeCellEvaluatorC",
    .tp_basicsize = sizeof(EvalC),
    .tp_dealloc   = (destructor)EvalC_dealloc,
    .tp_flags     = Py_TPFLAGS_DEFAULT,
    .tp_methods   = EvalC_methods,
    .tp_getset    = EvalC_getset,
    .tp_new       = EvalC_new,
    .tp_init      = (initproc)EvalC_init,
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "cell_c", NULL, -1, NULL
};

PyMODINIT_FUNC PyInit_cell_c(void) {
    if (PyType_Ready(&EvalCType) < 0) return NULL;
    PyObject *m = PyModule_Create(&moduledef);
    if (!m) return NULL;
    Py_INCREF(&EvalCType);
    PyModule_AddObject(m, "PCodeCellEvaluatorC", (PyObject *)&EvalCType);

    /* Export the CellCAPI capsule for circuit_c to import via PyCapsule_Import. */
    PyObject *cap = PyCapsule_New(&_cell_capi, "cell_c._cell_capi", NULL);
    if (!cap) return NULL;
    PyModule_AddObject(m, "_cell_capi", cap);
    return m;
}
