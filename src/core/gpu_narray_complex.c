/* gpu_narray_complex.c -- complex arithmetic, conj and abs, on
 * shader/complex.comp.
 *
 * A complex array of shape S is a float32 buffer of shape S + [2]. Some
 * operations are right on those buffers as they are, and gpu_na_binop and
 * the scalar operations run them on elementwise.comp: two complex arrays
 * added or subtracted, and a complex array scaled by a real array or a
 * number. Everything else with a complex operand comes here, where an
 * operand is counted in elements, a complex element being one: products and
 * quotients of complex numbers, sums with real ones, conj and abs.
 */
#include "gpu_narray_core_internal.h"

/* The shape of an operand as the caller sees it: a complex array's without
 * the part dimension. */
static uint32_t operand_shape(const gpu_core_buffer *buf, int complex,
                              uint32_t shape[GPU_CORE_MAX_DIMS]) {
  const uint32_t ndim = na_shape(buf, shape);
  return complex ? ndim - 1 : ndim;
}

/* What complex.comp reads an operand as: its dtype, or a complex operand. */
static uint32_t operand_dtype(const gpu_core_buffer *buf, int complex) {
  return complex ? (uint32_t)ELEMENTWISE_DTYPE_COMPLEX : (uint32_t)gpu_core_buffer_dtype(buf);
}

/* A new complex array of shape S, as a float32 buffer of shape S + [2]. */
static gpu_core_buffer *create_complex(uint32_t ndim, const uint32_t *shape) {
  uint32_t s[GPU_CORE_MAX_DIMS];
  for (uint32_t d = 0; d < ndim; d++) s[d] = shape[d];
  s[ndim] = 2;
  gpu_core_buffer *c = na_create(GPU_CORE_DTYPE_FLOAT32, ndim + 1, s);
  if (c) gpu_core_buffer_set_tag(c, gpu_core_buffer_tag(c) | GPU_NA_TAG_COMPLEX);
  return c;
}

/* Record c = a (op) b on complex.comp, one invocation per output element,
 * `n` of them. `b` is NULL when there is no array b; the binding still
 * needs a buffer, so `a` is bound there and not read. `rank` is 0 when
 * output element i reads element i of a and of b, and otherwise what
 * na_push_index returned. 0 or -1. */
static long complex_dispatch(uint32_t op, uint32_t adtype, uint32_t bdtype, uint32_t bkind,
                             uint32_t rank, uint32_t n, gpu_core_buffer *a, gpu_core_buffer *b,
                             gpu_core_buffer *c, ElementwisePush *push, const char *label) {
  ElementwiseVariant variant = {
    .spec = { op, adtype, bdtype, bkind, rank, rank > 1 },
    .out = ELEMENTWISE_OUT_COMPLEX,
  };
  /* As in elementwise_dispatch: shifts when every extent the shader divides
   * by is a power of two. */
  for (uint32_t d = 5 - rank; rank > 1 && d < 4; d++) {
    if ((push->oshape[d] & (push->oshape[d] - 1)) != 0) variant.spec[5] = 0;
  }
  push->n = n;
  gpu_core_buffer *bufs[3] = {a, b ? b : a, c};
  return na_dispatch_elementwise(&variant, label, bufs, push, sizeof(*push),
                                 n / 256 + (n % 256 ? 1 : 0));
}

gpu_core_buffer *na_complex_binop(long op, gpu_core_buffer *a, gpu_core_buffer *b,
                                  const char *label) {
  const int ac = (int)gpu_na_is_complex(a), bc = (int)gpu_na_is_complex(b);
  uint32_t as[GPU_CORE_MAX_DIMS], bs[GPU_CORE_MAX_DIMS], os[GPU_CORE_MAX_DIMS];
  const uint32_t an = operand_shape(a, ac, as), bn = operand_shape(b, bc, bs);
  if ((!ac && na_check_complex_partner(an) != 0) || (!bc && na_check_complex_partner(bn) != 0)) {
    return NULL;
  }

  /* Broadcasting, as in gpu_na_binop. Neither shape has more than
   * GPU_CORE_MAX_DIMS - 1 dimensions, so the result's buffer has room for
   * the part dimension. */
  const uint32_t on = an > bn ? an : bn;
  for (uint32_t k = 1; k <= on; k++) {
    uint32_t ea = k <= an ? as[an - k] : 1;
    uint32_t eb = k <= bn ? bs[bn - k] : 1;
    if (ea != eb && ea != 1 && eb != 1) {
      na_fail_broadcast(an, as, bn, bs, label);
      return NULL;
    }
    os[on - k] = ea == 1 ? eb : ea;
  }

  gpu_core_buffer *c = create_complex(on, os);
  if (!c) return NULL;
  uint32_t n, na, nb;
  if (na_len(c, &n) != 0 || na_len(a, &na) != 0 || na_len(b, &nb) != 0) {
    gpu_core_buffer_release(c);
    return NULL;
  }
  n /= 2;
  if (ac) na /= 2;
  if (bc) nb /= 2;

  ElementwisePush push;
  memset(&push, 0, sizeof(push));
  uint32_t rank = 0;
  /* An operand with as many elements as the output is not broadcast. */
  if (na != n || nb != n) {
    uint32_t astr[GPU_CORE_MAX_DIMS], bstr[GPU_CORE_MAX_DIMS];
    na_broadcast_strides(on, an, as, astr);
    na_broadcast_strides(on, bn, bs, bstr);
    rank = na_push_index(&push, on, os, astr, bstr);
  }
  if (complex_dispatch((uint32_t)op, operand_dtype(a, ac), operand_dtype(b, bc),
                       ELEMENTWISE_B_ARRAY, rank, n, a, b, c, &push, label) != 0) {
    gpu_core_buffer_release(c);
    return NULL;
  }
  return c;
}

gpu_core_buffer *na_complex_scalar(long op, gpu_core_buffer *a, uint32_t scalar,
                                   const char *label) {
  uint32_t shape[GPU_CORE_MAX_DIMS], n;
  const uint32_t ndim = operand_shape(a, 1, shape);
  gpu_core_buffer *c = create_complex(ndim, shape);
  if (!c) return NULL;
  if (na_len(c, &n) != 0) {
    gpu_core_buffer_release(c);
    return NULL;
  }
  ElementwisePush push;
  memset(&push, 0, sizeof(push));
  push.scalar = scalar;
  if (complex_dispatch((uint32_t)op, ELEMENTWISE_DTYPE_COMPLEX, 0, ELEMENTWISE_B_SCALAR, 0, n / 2,
                       a, NULL, c, &push, label) != 0) {
    gpu_core_buffer_release(c);
    return NULL;
  }
  return c;
}

gpu_core_buffer *na_complex_lscalar(long op, uint32_t scalar, gpu_core_buffer *a,
                                    const char *label) {
  uint32_t shape[GPU_CORE_MAX_DIMS], n;
  const uint32_t ndim = operand_shape(a, 1, shape);
  gpu_core_buffer *c = create_complex(ndim, shape);
  if (!c) return NULL;
  if (na_len(c, &n) != 0) {
    gpu_core_buffer_release(c);
    return NULL;
  }
  ElementwisePush push;
  memset(&push, 0, sizeof(push));
  push.scalar = scalar;
  if (complex_dispatch((uint32_t)op, ELEMENTWISE_DTYPE_COMPLEX, 0, ELEMENTWISE_B_LSCALAR, 0, n / 2,
                       a, NULL, c, &push, label) != 0) {
    gpu_core_buffer_release(c);
    return NULL;
  }
  return c;
}

/* conj or abs of a complex array: a complex array or a float32 array of its
 * shape. */
static gpu_core_buffer *complex_unary(gpu_core_buffer *a, uint32_t op, const char *what) {
  if (!gpu_na_is_complex(a)) {
    gpu_core_fail(GPU_CORE_TYPE, "%s works on a complex array", what);
    return NULL;
  }
  uint32_t shape[GPU_CORE_MAX_DIMS], n;
  const uint32_t ndim = operand_shape(a, 1, shape);
  gpu_core_buffer *c = (op == ELEMENTWISE_OP_COMPLEX_ABS || op == ELEMENTWISE_OP_ANGLE)
    ? na_create(GPU_CORE_DTYPE_FLOAT32, ndim, shape)
    : create_complex(ndim, shape);
  if (!c) return NULL;
  if (na_len(a, &n) != 0) {
    gpu_core_buffer_release(c);
    return NULL;
  }
  ElementwisePush push;
  memset(&push, 0, sizeof(push));
  if (complex_dispatch(op, ELEMENTWISE_DTYPE_COMPLEX, 0, ELEMENTWISE_B_NONE, 0, n / 2, a, NULL, c,
                       &push, what) != 0) {
    gpu_core_buffer_release(c);
    return NULL;
  }
  return c;
}

gpu_core_buffer *gpu_na_conj(gpu_core_buffer *a) {
  return complex_unary(a, ELEMENTWISE_OP_CONJ, "conj");
}

gpu_core_buffer *gpu_na_abs(gpu_core_buffer *a) {
  if (!gpu_na_is_complex(a)) return na_real_abs(a);
  return complex_unary(a, ELEMENTWISE_OP_COMPLEX_ABS, "abs");
}

gpu_core_buffer *gpu_na_angle(gpu_core_buffer *a) {
  return complex_unary(a, ELEMENTWISE_OP_ANGLE, "angle");
}
