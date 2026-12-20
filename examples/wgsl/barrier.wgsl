var<workgroup> tile: array<u32, 8>;
@group(0) @binding(0) var<storage, read_write> output: array<u32, 8>;

@compute @workgroup_size(8)
fn exchange(@builtin(local_invocation_index) i: u32) {
    tile[i] = i;
    if (i < 4u) {
        workgroupBarrier();
    }
    output[i] = tile[7u - i];
}
