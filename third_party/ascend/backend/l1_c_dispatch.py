"""Versioned C dispatch over the existing single-kernel launch ABI."""
import ctypes
import json
from .l1_native_score import NativeResult, SELECT, identity

SINGLE = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p,
                         ctypes.c_int, ctypes.c_int, ctypes.c_int,
                         ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                         ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p),
                         ctypes.POINTER(ctypes.c_size_t), ctypes.c_int)


class Variant(ctypes.Structure):
    _fields_ = [('name', ctypes.c_char_p), ('function', ctypes.c_void_p),
                ('launch', SINGLE), ('binary_sha256', ctypes.c_char_p)]


class Descriptor(ctypes.Structure):
    _fields_ = [('version', ctypes.c_uint32), ('size', ctypes.c_uint32),
                ('score_identity', ctypes.c_char_p), ('select', SELECT),
                ('l1', Variant), ('ordinary', Variant)]


class Result(ctypes.Structure):
    _fields_ = [('status', ctypes.c_int), ('variant', ctypes.c_int),
                ('reason', ctypes.c_char_p), ('binary_sha256', ctypes.c_char_p), ('score', ctypes.c_double)]


def export(dispatch, primary_path, primary_function):
    """Return a live descriptor; its owner must outlive queued C submissions."""
    primary = ctypes.CDLL(primary_path)
    ordinary = ctypes.CDLL(dispatch.ordinary.run.get_launcher_so_path())
    manifest = dispatch.metadata.l1_dispatch
    descriptor = Descriptor(1, ctypes.sizeof(Descriptor), dispatch.prepared.identity.encode(),
                            dispatch.prepared.function,
                            Variant(dispatch.metadata.kernel_name.encode(), primary_function,
                                    SINGLE(('triton_launch_kernel', primary)), manifest['l1_binary_sha256'].encode()),
                            Variant(dispatch.ordinary.metadata.kernel_name.encode(), dispatch.ordinary.function,
                                    SINGLE(('triton_launch_kernel', ordinary)), manifest['ordinary_binary_sha256'].encode()))
    descriptor.owners = (primary, ordinary, dispatch)
    return descriptor


def emit(metadata, constants, signature, c_guard, cpp_type):
    if getattr(metadata, 'l1_dispatch', None) is None:
        return ''
    if any(not isinstance(ty, str) or ty.startswith('tensordesc') for ty in signature.values()):
        raise RuntimeError('L1 staging dispatch requires a flat public argument ABI')
    public = [(key, ty) for key, ty in sorted(signature.items())
              if ty != 'constexpr' and key not in constants and (key,) not in constants]
    checks = [f'if (!kernel_args[{i}] || arg_sizes[{i}] != sizeof({cpp_type(ty)})) return fail(2,"invalid public argument ABI");'
              for i, (_, ty) in enumerate(public)]
    loads = []
    for index, (_, ty) in enumerate(public):
        # Match the launcher's public integer ABI, including unsigned inputs.
        # The evaluator represents signed-64 values; a larger unsigned value is
        # UNKNOWN in both APIs, never wrapped into a different profitability.
        if ty.startswith(('i', 'u')) and ty[1:].isdigit():
            ctype = cpp_type(ty)
            loads.append(f'''{ctype} scalar_{index}; memcpy(&scalar_{index},kernel_args[{index}],sizeof(scalar_{index}));
  if constexpr (std::is_signed_v<{ctype}>) {{
    values[{index+2}]=scalar_{index}; known[{index+2}]=1;
  }} else if (uint64_t(scalar_{index}) <= uint64_t(INT64_MAX)) {{
    values[{index+2}]=int64_t(scalar_{index}); known[{index+2}]=1;
  }}''')
    manifest = metadata.l1_dispatch
    key = identity(metadata.l1_program_split_profitability['candidate'])
    # The same generated safety predicate is used by Python, the original C
    # launcher, and this pre-dispatch check. No ordinary fallback on guard failure.
    validator = c_guard.replace('return;', 'return false;')
    return '''
#include <type_traits>
struct L1ScoreResultV1 { int variant; const char *reason; double score; };
using L1ScoreFunctionV1 = L1ScoreResultV1 (*)(const int64_t*,const int64_t*,const uint8_t*,size_t);
using L1SingleLaunchV1 = void (*)(const char*,cann_func_handle,cann_stream,int,int,int,
  const int64_t*,const int*,int,const int*,const void* const*,const size_t*,int);
struct L1VariantV1 { const char *name; cann_func_handle function; L1SingleLaunchV1 launch; const char *binary_sha256; };
struct L1DispatchV1 { uint32_t version,size; const char *score_identity; L1ScoreFunctionV1 select; L1VariantV1 l1,ordinary; };
struct L1DispatchResultV1 { int status,variant; const char *reason,*binary_sha256; double score; };
static bool l1_dispatch_domain(int gridX,int gridY,int gridZ,const void* const* kernel_args,const size_t*arg_sizes,int num_args) {
''' + validator + '''
  return true;
}
extern "C" int triton_launch_kernel_v2(const L1DispatchV1 *d,cann_stream stream,
  int gridX,int gridY,int gridZ,const int64_t *shapes_data,const int *shape_dims,int num_tensors,
  const int *tensor_kinds,const void* const*kernel_args,const size_t*arg_sizes,int num_args,L1DispatchResultV1 *result) {
  auto fail=[&](int status,const char *reason) { if(result) *result={status,-1,reason,nullptr,0}; return status; };
  if(!result || !d || d->version!=1 || d->size!=sizeof(L1DispatchV1) || !d->select ||
     !d->score_identity || strcmp(d->score_identity,''' + json.dumps(key) + ''') ||
     !d->l1.name || !d->ordinary.name || !d->l1.function || !d->ordinary.function ||
     !d->l1.launch || !d->ordinary.launch || !d->l1.binary_sha256 || !d->ordinary.binary_sha256 ||
     strcmp(d->l1.binary_sha256,''' + json.dumps(manifest['l1_binary_sha256']) + ''') ||
     strcmp(d->ordinary.binary_sha256,''' + json.dumps(manifest['ordinary_binary_sha256']) + '''))
    return fail(1,"invalid dual-artifact descriptor");
  if(num_args!=''' + str(len(public)) + ''' || !kernel_args || !arg_sizes) return fail(2,"invalid public argument count");
  ''' + '\n  '.join(checks) + '''
  if(!l1_dispatch_domain(gridX,gridY,gridZ,kernel_args,arg_sizes,num_args)) return fail(2,"invalid launch domain");
  int64_t grid[3]={gridX,gridY,gridZ},values[''' + str(len(public)+2) + ''']={};
  uint8_t known[''' + str(len(public)+2) + ''']={};
  ''' + '\n  '.join(loads) + '''
  auto choice=d->select(grid,values,known,sizeof(known));
  if(choice.variant!=0 && choice.variant!=1) return fail(3,"score evaluation failed");
  const auto &v=choice.variant==0?d->ordinary:d->l1;
  *result={0,choice.variant,choice.reason,v.binary_sha256,choice.score};
  // Each existing launcher owns its ABI packing, workspace/locks and grid mapping.
  v.launch(v.name,v.function,stream,gridX,gridY,gridZ,shapes_data,shape_dims,num_tensors,tensor_kinds,kernel_args,arg_sizes,num_args);
  return 0;
}
'''
