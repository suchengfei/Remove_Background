// Minimal declarations for the vendored PyMaxflow core build.
//
// PyMaxflow's graph.h declares optional Python/Numpy grid helpers that are not
// used by this C++ pipeline. Forward declarations are enough for those unused
// pointer-only signatures, and avoid linking the standalone executable against
// Python.

#pragma once

struct _object;
typedef _object PyObject;

struct PyArrayObject;
