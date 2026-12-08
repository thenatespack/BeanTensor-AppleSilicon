// Fill kernels: write one host-computed bit pattern to every element.
// The host converts the fill value to the destination dtype (with the same
// casts as the CUDA/HIP launch_set_static), so the GPU only stores bits and
// float64 tensors need no double support in the shader.
#include <metal_stdlib>
using namespace metal;

kernel void bt_fill_u8(device uchar* dst [[buffer(0)]],
                       constant uchar& bits [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    dst[i] = bits;
}

kernel void bt_fill_u16(device ushort* dst [[buffer(0)]],
                        constant ushort& bits [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    dst[i] = bits;
}

kernel void bt_fill_u32(device uint* dst [[buffer(0)]],
                        constant uint& bits [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    dst[i] = bits;
}

kernel void bt_fill_u64(device ulong* dst [[buffer(0)]],
                        constant ulong& bits [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    dst[i] = bits;
}

// Device-to-device copy (Metal::copy between two GPU allocations).
template<typename E>
kernel void bt_copy(device E* dst [[buffer(0)]],
                    const device E* src [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    dst[i] = src[i];
}
template [[host_name("bt_copy_w1")]] kernel decltype(bt_copy<uchar>) bt_copy<uchar>;
template [[host_name("bt_copy_w4")]] kernel decltype(bt_copy<uint>) bt_copy<uint>;
