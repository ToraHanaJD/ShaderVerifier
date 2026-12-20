#[compute]
#version 450
layout(local_size_x = 8) in;
layout(set = 0, binding = 0, std430) buffer Luminance { uint bins[8]; } histogram;
shared uint tile[8];
shared uint pairs[4];
shared uint halves[2];
#line 24 "res://compute/race.glsl"
void main() {
    uint lane = gl_LocalInvocationIndex;
    tile[lane] = histogram.bins[lane];
    // The first synchronization was dropped.
    if (lane < 4u) {
        pairs[lane] = tile[2u * lane] + tile[2u * lane + 1u];
    }
    barrier();
    if (lane < 2u) {
        halves[lane] = pairs[2u * lane] + pairs[2u * lane + 1u];
    }
    barrier();
    if (lane == 0u) {
        histogram.bins[0] = halves[0] + halves[1];
    }
}
