#pragma OPENCL EXTENSION cl_khr_fp16 : enable
// Common benchmark inputs are H/T/D; MNN Q is T/H/D and K is H/D/T.
__kernel void reorder_q(__global const half *src, __global half *dst, int t, int h) {
    int i = get_global_id(0);
    if (i >= t*h*128) return;
    int d = i%128, row = (i/128)%t, head = i/(128*t);
    dst[(row*h+head)*128+d] = src[i];
}
__kernel void reorder_k(__global const half *src, __global half *dst, int t, int h) {
    int i = get_global_id(0);
    if (i >= t*h*128) return;
    int d = i%128, row = (i/128)%t, head = i/(128*t);
    dst[(head*128+d)*t+row] = src[i];
}
