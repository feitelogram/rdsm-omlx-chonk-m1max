/* SPDX-License-Identifier: Apache-2.0
 *
 * _sam_pyext.c — Ultra-low-overhead CPython C-API wrapper around _sam_core.c.
 *
 * Eliminates ctypes argument marshaling (~1.4 us -> ~0.12 us per lookup) while
 * sharing 100% identical logic with lib_m1max_sam.dylib via #include "_sam_core.c".
 * Zero external dependencies (standard Python.h only).
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "_sam_core.c"

typedef struct {
    PyObject_HEAD
    SamAutomaton *sam;
} PySamObject;

static void PySam_dealloc(PySamObject *self) {
    if (self->sam) {
        sam_destroy(self->sam);
        self->sam = NULL;
    }
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *PySam_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    int initial_cap = 1024;
    static char *kwlist[] = {"initial_cap", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|i", kwlist, &initial_cap)) {
        return NULL;
    }
    PySamObject *self = (PySamObject *)type->tp_alloc(type, 0);
    if (!self) return NULL;
    self->sam = sam_create((int32_t)initial_cap);
    if (!self->sam) {
        Py_DECREF(self);
        return PyErr_NoMemory();
    }
    return (PyObject *)self;
}

static PyObject *PySam_close(PySamObject *self, PyObject *Py_UNUSED(ignored)) {
    if (self->sam) {
        sam_destroy(self->sam);
        self->sam = NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *PySam_build(PySamObject *self, PyObject *arg) {
    if (!self->sam) {
        PyErr_SetString(PyExc_ValueError, "SAM automaton is closed");
        return NULL;
    }
    /* Fast zero-copy path for contiguous int32 buffer (e.g. numpy int32 array). */
    Py_buffer view;
    if (PyObject_GetBuffer(arg, &view, PyBUF_FORMAT | PyBUF_ND | PyBUF_C_CONTIGUOUS) == 0) {
        if (view.ndim == 1 && view.itemsize == 4 && view.format &&
            (view.format[0] == 'i' || view.format[0] == 'I')) {
            int32_t n = (int32_t)(view.len / 4);
            int rc = sam_build(self->sam, (const int32_t *)view.buf, n);
            PyBuffer_Release(&view);
            if (rc != 0) return PyErr_NoMemory();
            Py_RETURN_NONE;
        }
        PyBuffer_Release(&view);
    } else {
        PyErr_Clear();
    }

    PyObject *seq = PySequence_Fast(arg, "tokens must be a sequence");
    if (!seq) return NULL;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    if (n == 0) {
        Py_DECREF(seq);
        if (sam_build(self->sam, NULL, 0) != 0) return PyErr_NoMemory();
        Py_RETURN_NONE;
    }
    int32_t *buf = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (!buf) {
        Py_DECREF(seq);
        return PyErr_NoMemory();
    }
    PyObject **items = PySequence_Fast_ITEMS(seq);
    for (Py_ssize_t i = 0; i < n; i++) {
        long v = PyLong_AsLong(items[i]);
        if (v == -1 && PyErr_Occurred()) {
            free(buf);
            Py_DECREF(seq);
            return NULL;
        }
        buf[i] = (int32_t)v;
    }
    int rc = sam_build(self->sam, buf, (int32_t)n);
    free(buf);
    Py_DECREF(seq);
    if (rc != 0) return PyErr_NoMemory();
    Py_RETURN_NONE;
}

static PyObject *PySam_append_batch(PySamObject *self, PyObject *arg) {
    if (!self->sam) {
        PyErr_SetString(PyExc_ValueError, "SAM automaton is closed");
        return NULL;
    }
    PyObject *seq = PySequence_Fast(arg, "tokens must be a sequence");
    if (!seq) return NULL;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    if (n == 0) {
        Py_DECREF(seq);
        Py_RETURN_NONE;
    }
    int32_t stack_buf[64];
    int32_t *buf = (n <= 64) ? stack_buf : (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (!buf) {
        Py_DECREF(seq);
        return PyErr_NoMemory();
    }
    PyObject **items = PySequence_Fast_ITEMS(seq);
    for (Py_ssize_t i = 0; i < n; i++) {
        long v = PyLong_AsLong(items[i]);
        if (v == -1 && PyErr_Occurred()) {
            if (buf != stack_buf) free(buf);
            Py_DECREF(seq);
            return NULL;
        }
        buf[i] = (int32_t)v;
    }
    int rc = sam_append_batch(self->sam, buf, (int32_t)n);
    if (buf != stack_buf) free(buf);
    Py_DECREF(seq);
    if (rc != 0) return PyErr_NoMemory();
    Py_RETURN_NONE;
}

static PyObject *PySam_query_and_copy(
    PySamObject *self,
    PyObject *const *args,
    Py_ssize_t nargs
) {
    if (!self->sam) {
        PyErr_SetString(PyExc_ValueError, "SAM automaton is closed");
        return NULL;
    }
    if (nargs != 10) {
        PyErr_SetString(PyExc_TypeError, "query_and_copy_fast expects 10 positional int args");
        return NULL;
    }
    int32_t min_match = (int32_t)PyLong_AsLong(args[0]);
    int32_t max_copy = (int32_t)PyLong_AsLong(args[1]);
    int32_t enable_bridge = (int32_t)PyLong_AsLong(args[2]);
    int32_t bridge_min_tail = (int32_t)PyLong_AsLong(args[3]);
    int32_t bridge_min_pre = (int32_t)PyLong_AsLong(args[4]);
    int32_t bridge_min_total = (int32_t)PyLong_AsLong(args[5]);
    int32_t warm_active = (int32_t)PyLong_AsLong(args[6]);
    int32_t warm_last_end = (int32_t)PyLong_AsLong(args[7]);
    int32_t warm_window = (int32_t)PyLong_AsLong(args[8]);
    int32_t warm_min_match = (int32_t)PyLong_AsLong(args[9]);
    if (PyErr_Occurred()) return NULL;

    if (max_copy > 64) max_copy = 64;
    int32_t out_toks[64];
    SamQueryResult res;
    int32_t taken = sam_query_and_copy(
        self->sam,
        min_match, max_copy, enable_bridge, bridge_min_tail, bridge_min_pre,
        bridge_min_total, warm_active, warm_last_end, warm_window, warm_min_match,
        out_toks, &res
    );

    PyObject *tok_list = PyList_New(taken);
    if (!tok_list) return NULL;
    for (int32_t i = 0; i < taken; i++) {
        PyObject *item = PyLong_FromLong(out_toks[i]);
        if (!item) {
            Py_DECREF(tok_list);
            return NULL;
        }
        PyList_SET_ITEM(tok_list, i, item);
    }

    PyObject *ret = PyTuple_New(7);
    if (!ret) {
        Py_DECREF(tok_list);
        return NULL;
    }
    PyTuple_SET_ITEM(ret, 0, tok_list);
    PyTuple_SET_ITEM(ret, 1, PyLong_FromLong(res.match_len));
    PyTuple_SET_ITEM(ret, 2, PyLong_FromLong(res.exact_len));
    PyTuple_SET_ITEM(ret, 3, PyLong_FromLong(res.endpos));
    PyTuple_SET_ITEM(ret, 4, PyLong_FromLong(res.out_degree));
    PyTuple_SET_ITEM(ret, 5, PyBool_FromLong(res.bridged));
    PyTuple_SET_ITEM(ret, 6, PyBool_FromLong(res.is_warm));
    return ret;
}

static PyObject *PySam_get_n_tokens(PySamObject *self, void *closure) {
    (void)closure;
    return PyLong_FromLong(self->sam ? sam_len(self->sam) : 0);
}

static PyObject *PySam_get_n_states(PySamObject *self, void *closure) {
    (void)closure;
    return PyLong_FromLong(self->sam ? sam_num_states(self->sam) : 0);
}

static PyObject *PySam_get_n_edges(PySamObject *self, void *closure) {
    (void)closure;
    return PyLong_FromLong(self->sam ? sam_num_edges(self->sam) : 0);
}

static PyMethodDef PySam_methods[] = {
    {"build", (PyCFunction)PySam_build, METH_O, "Bulk-build SAM from token sequence"},
    {"append_batch", (PyCFunction)PySam_append_batch, METH_O, "Append committed tokens"},
    {"query_and_copy_fast", (PyCFunction)(void (*)(void))PySam_query_and_copy, METH_FASTCALL, "Fast tail suffix query"},
    {"close", (PyCFunction)PySam_close, METH_NOARGS, "Free native SAM resources"},
    {NULL, NULL, 0, NULL}
};

static PyGetSetDef PySam_getset[] = {
    {"n_tokens", (getter)PySam_get_n_tokens, NULL, NULL, NULL},
    {"n_states", (getter)PySam_get_n_states, NULL, NULL, NULL},
    {"n_edges", (getter)PySam_get_n_edges, NULL, NULL, NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

static PyTypeObject PySamType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_sam_pyext.CSamAutomaton",
    .tp_basicsize = sizeof(PySamObject),
    .tp_itemsize = 0,
    .tp_dealloc = (destructor)PySam_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = PySam_methods,
    .tp_getset = PySam_getset,
    .tp_new = PySam_new,
};

static PyModuleDef sam_pyext_module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_sam_pyext",
    .m_doc = "High-speed CPython Suffix Automaton for oMLX C26",
    .m_size = -1,
};

PyMODINIT_FUNC PyInit__sam_pyext(void) {
    if (PyType_Ready(&PySamType) < 0) return NULL;
    PyObject *m = PyModule_Create(&sam_pyext_module);
    if (!m) return NULL;
    Py_INCREF(&PySamType);
    if (PyModule_AddObject(m, "CSamAutomaton", (PyObject *)&PySamType) < 0) {
        Py_DECREF(&PySamType);
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
