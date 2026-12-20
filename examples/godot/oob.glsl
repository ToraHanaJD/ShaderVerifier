#[compute]
#version 450
layout(local_size_x = 8) in;
shared uint tile[8];
layout(set = 0, binding = 0, std430) buffer Output { uint data[8]; } result;
void main() {
    uint i = gl_LocalInvocationIndex;
    tile[i + 1u] = i;
    barrier();
    result.data[i] = tile[7u - i];
}
