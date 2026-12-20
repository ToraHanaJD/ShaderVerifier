// TSL workgroup pass for eight luminance samples.
@group(0) @binding(0) var<storage, read_write> bins: array<u32, 8>;
var<workgroup> tile: array<u32, 8>;

@compute @workgroup_size(8)
fn exposure(@builtin(local_invocation_index) lane: u32) {
    tile[lane] = bins[lane];
    workgroupBarrier();
    bins[lane] = (tile[lane] + tile[lane ^ 1u]) >> 1u;
}
