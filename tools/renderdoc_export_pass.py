"""Export static D3D12 buffer views for one event from RenderDoc replay."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys


STAGES = {
    "cs": ("Compute",), "ps": ("Pixel",), "vs": ("Vertex",), "ms": ("Mesh",),
    "as": ("Task",), "lib": ("RayGen", "Intersection", "AnyHit", "ClosestHit", "Miss", "Callable"),
}


def build_renderdoc_capture_payload(static_buffers=(), *, pass_name=None, event_id=None,
                                   resource_heap=None, sampler_heap=None, raytracing=None):
    """Assemble normalized views and optional host snapshots without loading the replay module."""
    payload = {"schema_version": "renderdoc_pass_capture.v1", "static_buffers": list(static_buffers)}
    for key, value in (("pass_name", pass_name), ("event_id", event_id), ("resource_heap", resource_heap),
                       ("sampler_heap", sampler_heap), ("raytracing", raytracing)):
        if value is not None:
            payload[key] = value
    if not (payload["static_buffers"] or resource_heap or sampler_heap or raytracing):
        raise ValueError("No static buffers or host snapshots were available for this event and stage")
    return payload


def buffer_view(kind, reflection, descriptor, length, raw):
    """Keep resource identity separate from the shader's reflected binding name."""
    base, size = descriptor.byteOffset, descriptor.byteSize
    if not (0 <= base < base + size <= length < 1 << 64 and base % 4 == 0):
        raise ValueError(f"Invalid buffer range for {reflection.name!r}")
    stride = descriptor.elementByteSize
    if raw:
        if stride not in (1, 4):
            raise ValueError("Incompatible raw buffer stride")
    elif not 0 < stride < 1 << 32:
        raise ValueError("Missing structured buffer stride")
    return {"view_kind": kind, "space": reflection.fixedBindSetOrSpace,
            "register": reflection.fixedBindNumber, "name": reflection.name,
            "allocation_id": str(descriptor.resource), "format": "raw" if raw else "structured",
            "element_stride": stride, "base_offset_bytes": base, "byte_length": base + size}


def event_buffers(controller, rd, stage):
    """Read UsedDescriptor entries and resolve their indices through stage reflection."""
    if controller.GetAPIProperties().pipelineType != rd.GraphicsAPI.D3D12:
        raise ValueError("A D3D12 capture is required")
    pipe = controller.GetPipelineState()
    resources = {str(r.resourceId) for r in controller.GetResources()}
    lookup = getattr(controller, "GetBufferDescriptor", None)
    lengths = {} if lookup else {str(b.resourceId): b.length for b in controller.GetBuffers()}
    views = {}
    for label in STAGES[stage]:
        shader_stage = getattr(rd.ShaderStage, label)
        shader = pipe.GetShaderReflection(shader_stage)
        if shader is None:
            continue
        for kind, reflected, bound in (
                ("SRV", shader.readOnlyResources, pipe.GetReadOnlyResources(shader_stage)),
                ("UAV", shader.readWriteResources, pipe.GetReadWriteResources(shader_stage))):
            for used in bound:
                access, descriptor = used.access, used.descriptor
                if access.index == rd.DescriptorAccess.NoShaderBinding:
                    raise ValueError("Direct indexing needs a host descriptor heap snapshot")
                if not 0 <= access.index < len(reflected):
                    raise ValueError("Descriptor has no matching shader reflection entry")
                ref = reflected[access.index]
                if ref.isTexture or ref.descriptorType == rd.DescriptorType.AccelerationStructure:
                    continue
                if ref.descriptorType not in (rd.DescriptorType.Buffer, rd.DescriptorType.ReadWriteBuffer):
                    raise ValueError("Only raw and structured buffers can be exported")
                if access.arrayElement or ref.bindArraySize != 1:
                    raise ValueError("A static buffer must have a single reflected binding")
                rid = descriptor.resource
                key = str(rid)
                if key not in resources:
                    raise ValueError(f"Unbound buffer {ref.name!r}")
                if key not in lengths and lookup:
                    lengths[key] = lookup(rid).length
                if key not in lengths:
                    raise ValueError(f"Missing backing buffer length for {ref.name!r}")
                raw = bool(descriptor.flags & rd.DescriptorFlags.RawBuffer) or ref.variableType.name == "byte"
                row = buffer_view(kind, ref, descriptor, lengths[key], raw)
                binding = (kind, row["space"], row["register"])
                if binding in views and views[binding] != row:
                    raise ValueError(f"Conflicting views for {binding}")
                views[binding] = row
    return list(views.values())


def capture_from_controller(controller, rd, event_id, stage):
    """Run on the replay thread. In the UI pass the currently selected event ID."""
    pending = list(controller.GetRootActions())
    while pending:
        action = pending.pop()
        if action.eventId == event_id:
            break
        pending.extend(action.children)
    else:
        raise ValueError(f"No action for event {event_id}")
    controller.SetFrameEvent(event_id, True)
    check_status(rd, controller.GetFatalErrorStatus(), "SetFrameEvent")
    views = event_buffers(controller, rd, stage)
    return build_renderdoc_capture_payload(views, pass_name=f"{stage}_pass", event_id=event_id)


def check_status(rd, status, operation):
    if status != rd.ResultCode.Succeeded:
        raise ValueError(f"{operation} failed ({status})")


def replay(rd, path, event_id, stage):
    with ExitStack() as cleanup:
        rd.InitialiseReplay(rd.GlobalEnvironment(), [])
        cleanup.callback(rd.ShutdownReplay)
        capture = rd.OpenCaptureFile()
        cleanup.callback(capture.Shutdown)
        check_status(rd, capture.OpenFile(str(path), "", None), "OpenFile")
        if capture.LocalReplaySupport() == rd.ReplaySupport.Unsupported:
            raise ValueError("Local replay unavailable for this capture")
        status, controller = capture.OpenCapture(rd.ReplayOptions(), None)
        check_status(rd, status, "OpenCapture")
        cleanup.callback(controller.Shutdown)
        return capture_from_controller(controller, rd, event_id, stage)


def write_capture(path, payload):
    path = Path(path)
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
    path.write_bytes((text + "\n").encode())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--rdc", type=Path, required=True)
    parser.add_argument("--event", type=int, required=True)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        import renderdoc as rd
    except (ImportError, OSError):
        print("The renderdoc module is unavailable. Run this script with RenderDoc's Python environment "
              "or call capture_from_controller on the replay thread in the RenderDoc Python shell.",
              file=sys.stderr)
        return 3
    try:
        if not 0 <= args.event < 1 << 32:
            raise ValueError("Invalid event ID")
        if args.rdc.resolve() == args.out.resolve() or (args.out.exists() and args.out.samefile(args.rdc)):
            raise ValueError("--out collides with --rdc")
        write_capture(args.out, replay(rd, args.rdc, args.event, args.stage))
        return 0
    except (OSError, ValueError, RuntimeError, TypeError, AttributeError, OverflowError) as exc:
        print(f"RenderDoc pass export failed: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
