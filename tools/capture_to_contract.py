"""Convert one normalized RenderDoc or PIX pass snapshot to domain_contract.v1."""
import argparse
from collections import Counter
import json
from math import prod
from pathlib import Path
import re
import sys

U32 = (1 << 32) - 1
U64 = (1 << 64) - 1
SCHEMAS = {"renderdoc": "renderdoc_pass_capture.v1", "pix": "pix_pass_capture.v1"}
HEAPS = ("resource_heap", "sampler_heap")
FORMATS = {"raw": "raw", "byteaddressbuffer": "raw",
           "structured": "structured", "structuredbuffer": "structured"}
HEAP_FIELDS = "generation valid_length direct_indexing_enabled slots"
SLOT_FIELDS = "slot initialized view_kind format element_stride base_offset_bytes writable allocation_id"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        check(key not in result, f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def reject_number(value):
    raise ValueError(f"invalid JSON number {value}")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object,
                      parse_constant=reject_number)


def fields(obj, where, required="", optional=""):
    check(isinstance(obj, dict), f"{where} must be an object")
    missing = set(required.split()) - obj.keys()
    unknown = obj.keys() - set((required + " " + optional).split())
    check(not missing, f"{where} missing fields {sorted(missing)}")
    check(not unknown, f"{where} unknown fields {sorted(unknown)}")
    return obj


def array(value, where):
    check(isinstance(value, list), f"{where} must be an array")
    return value


def uint(value, where, maximum=U32, minimum=0):
    check(type(value) is int and minimum <= value <= maximum,
          f"{where} must be an integer in [{minimum}, {maximum}]")
    return value


def string(value, where, allow_empty=False):
    check(isinstance(value, str) and (allow_empty or value.strip()), f"invalid {where} string")
    value.encode("utf-8")  # Reject unpaired surrogates in escaped JSON strings.
    return value


def boolean(value, where):
    check(type(value) is bool, f"{where} must be a boolean")
    return value


def binding(obj, kind):
    return kind, uint(obj["space"], "space"), uint(obj["register"], "register")


def capture_format(capture, requested):
    check(isinstance(capture, dict), "capture must be an object")
    version = capture.get("schema_version")
    if "schema_version" not in capture and capture.keys() & {"pipeline_resources", "descriptor_heaps"}:
        version = SCHEMAS["pix"]
    fmt = next((key for key, value in SCHEMAS.items() if value == version), None)
    check(fmt and requested in ("auto", fmt), f"unknown or incompatible capture schema_version {version!r}")
    common = "schema_version pass_name event_id raytracing "
    extra = "pipeline_resources descriptor_heaps" if fmt == "pix" else "static_buffers resource_heap sampler_heap"
    fields(capture, "capture", optional=common + extra)
    if "event_id" in capture:
        uint(capture["event_id"], "event_id", U64)
    string(capture.get("pass_name", ""), "pass_name", allow_empty=True)
    return fmt


def pix_layout(view):
    raw = boolean(view.get("is_raw", False), "is_raw")
    check(raw or "structure_byte_stride" in view, "PIX requires is_raw=true or structure_byte_stride")
    stride = uint(view.get("structure_byte_stride", 0), "structure_byte_stride")
    raw = raw or stride == 0
    stride = 4 if raw else stride
    first = uint(view.get("first_element", 0), "first_element", U64)
    base = uint(first * stride, "PIX base_offset_bytes", U64)
    has_count = "num_elements" in view
    has_size = "size_in_bytes" in view
    check(has_count or has_size, "PIX needs num_elements or size_in_bytes")
    if has_count:
        count = uint(view["num_elements"], "num_elements", minimum=1)
        end = uint(base + count * stride, "PIX element range end", U64)
        if has_size:
            size = uint(view["size_in_bytes"], "size_in_bytes", U64)
            check(end <= size, "PIX first_element and num_elements exceed size_in_bytes")
        limit = end
    else:
        limit = uint(view["size_in_bytes"], "size_in_bytes", U64)
    return "raw" if raw else "structured", stride, base, limit


def check_extent(slot):
    base = uint(slot["base_offset_bytes"], "base_offset_bytes", U64)
    check(base % 4 == 0, "base_offset_bytes must be a multiple of 4")
    check(uint(slot.get("byte_length"), "byte_length", U64) > base,
          "byte_length must exceed base_offset_bytes")
    fmt, stride = slot["format"].lower(), slot["element_stride"]
    if fmt in ("raw", "byteaddressbuffer", "byteaddress", "r32_typeless"):
        check(stride in (1, 4), "raw element_stride must be 1 or 4")


def static_view(view, fmt):
    selectors = "space register name "
    if fmt == "pix":
        fields(view, "pipeline_resources[]", "view_kind resource_id",
               selectors + "is_raw structure_byte_stride first_element num_elements size_in_bytes")
        layout, stride, base, size = pix_layout(view)
        allocation = string(view["resource_id"], "resource_id")
    else:
        fields(view, "static_buffers[]", "view_kind allocation_id format element_stride base_offset_bytes byte_length",
               selectors + "slot")
        layout = string(view["format"], "format")
        check(layout in FORMATS, f"unsupported static buffer format {layout!r}")
        stride = uint(view["element_stride"], "element_stride", minimum=1)
        base, size = view["base_offset_bytes"], view["byte_length"]
        allocation = string(view["allocation_id"], "allocation_id")
        if "slot" in view:
            uint(view["slot"], "slot")
    kind = view["view_kind"]
    check(kind in ("SRV", "UAV"), "expected SRV or UAV")
    check(("space" in view) == ("register" in view), "space and register must be supplied together")
    name = string(view.get("name", ""), "name", allow_empty=True)
    key = binding(view, kind) if "space" in view else None
    check(key or name.strip(), "static buffer requires space and register or a unique name")
    slot = dict(initialized=True, view_kind=kind, writable=kind == "UAV", format=layout,
                element_stride=stride, base_offset_bytes=base, byte_length=size, allocation_id=allocation)
    check_extent(slot)
    return slot, key, name


def descriptor_heap(heap, name):
    fields(heap, name, HEAP_FIELDS, "synchronized async_replacement")
    uint(heap["generation"], "generation", U64)
    length = uint(heap["valid_length"], "valid_length")
    boolean(heap["direct_indexing_enabled"], "direct_indexing_enabled")
    check(boolean(heap.get("synchronized", True), "synchronized") and
          not boolean(heap.get("async_replacement", False), "async_replacement"),
          f"{name} requires a synchronized, stable snapshot")
    slots = []
    used = set()
    for obj in array(heap["slots"], f"{name}.slots"):
        fields(obj, f"{name}.slots[]", SLOT_FIELDS, "byte_length static_resource_id resource_name")
        index = uint(obj["slot"], "slot")
        check(index < length and index not in used, f"duplicate or out of range {name} slot {index}")
        used.add(index)
        kind = obj["view_kind"]
        sampler = name == "sampler_heap"
        check(kind in (("Sampler",) if sampler else ("SRV", "UAV", "CBV")), f"wrong view_kind for {name}")
        initialized = boolean(obj["initialized"], "initialized")
        check(not boolean(obj["writable"], "writable") or kind == "UAV", "only UAVs may be writable")
        fmt = string(obj["format"], "format", allow_empty=not initialized)
        string(obj["allocation_id"], "allocation_id", allow_empty=not initialized)
        uint(obj["element_stride"], "element_stride", minimum=1 if fmt.lower().startswith("structured") else 0)
        uint(obj["base_offset_bytes"], "base_offset_bytes", U64)
        if "byte_length" in obj:
            uint(obj["byte_length"], "byte_length", 0 if sampler else U64)
        if initialized and not sampler:
            check_extent(obj)
        for selector in ("static_resource_id", "resource_name"):
            if selector in obj:
                check(initialized and kind in ("SRV", "UAV"), "invalid static selector")
                string(obj[selector], selector)
        slots.append(obj.copy())
    return dict(heap, slots=slots, synchronized=True, async_replacement=False)


def shader_record(record, hit_group, stride):
    if hit_group:
        keys = ("closest_hit", "any_hit", "intersection")
        fields(record, "hit group", optional="closest_hit any_hit intersection local_root")
        names = [record[key] for key in keys if record.get(key) is not None]
        check(names, "empty hit group")
        for name in names:
            string(name, "hit group export")
    else:
        fields(record, "shader record", "export", "local_root")
        string(record["export"], "export")
    offsets, bindings = set(), set()
    for root in array(record.get("local_root", []), "local_root"):
        fields(root, "local_root[]", "binding offset_bytes size_bytes")
        ref = fields(root["binding"], "binding", "class space register")
        check(ref["class"] in ("SRV", "UAV", "CBV"), "invalid local root class")
        key = binding(ref, ref["class"])
        off = uint(root["offset_bytes"], "offset_bytes")
        check(uint(root["size_bytes"], "size_bytes") == 8 and off >= 32 and off % 8 == 0
              and off + 8 <= stride and off not in offsets and key not in bindings, "invalid local root layout")
        offsets.add(off)
        bindings.add(key)


def shader_tables(tables):
    fields(tables, "shader_table", "raygen miss_records hit_groups callable_records")
    ranges = []
    for name, table in tables.items():
        fields(table, name, "base_address stride_bytes byte_length records")
        base = uint(table["base_address"], "base_address", U64)
        size = uint(table["byte_length"], "byte_length", U64)
        stride = uint(table["stride_bytes"], "stride_bytes", 4096, 32)
        records = array(table["records"], "records")
        check(base % 64 == 0 and stride % 32 == 0 and len(records) <= 65536, f"invalid {name} layout")
        check(name != "raygen" or len(records) == 1, "one raygen record required")
        if records:
            check(base and all(base >= hi or base + size <= lo for lo, hi in ranges),
                  "missing shader table address or overlapping tables")
            ranges.append((base, base + size))
        for record in records:
            shader_record(record, name == "hit_groups", stride)


def raytracing(rt, full):
    fields(rt, "raytracing", "max_payload_bytes max_attribute_bytes max_recursion_depth dispatch_dimensions uavs",
           "acceleration_structure shader_table")
    for field, limit in (("max_payload_bytes", 4096), ("max_attribute_bytes", 32)):
        check(uint(rt[field], field, limit) % 4 == 0, f"unaligned {field}")
    uint(rt["max_recursion_depth"], "max_recursion_depth", 31, 1)
    dims = array(rt["dispatch_dimensions"], "dispatch_dimensions")
    check(len(dims) == 3 and prod(uint(d, "dimension", minimum=1) for d in dims) <= 1 << 30,
          "invalid dispatch_dimensions")
    used = set()
    for uav in array(rt["uavs"], "uavs"):
        fields(uav, "uavs[]", "space register byte_length")
        key = binding(uav, "UAV")
        check(key not in used, "duplicate raytracing UAV")
        used.add(key)
        uint(uav["byte_length"], "UAV byte_length", U64, 1)
    if full:
        check("acceleration_structure" in rt and "shader_table" in rt,
              "full DXR requires acceleration_structure and shader_table")
    if "acceleration_structure" in rt:
        acc = fields(rt["acceleration_structure"], "acceleration_structure",
                     "space register base_address byte_length geometry_count instance_contribution instance_mask max_candidates")
        binding(acc, "SRV")
        acc_base = uint(acc["base_address"], "base_address", U64)
        acc_size = uint(acc["byte_length"], "byte_length", U64, 1)
        uint(acc_base + acc_size, "acceleration_structure range end", U64)
        uint(acc["geometry_count"], "geometry_count", 1 << 24)
        uint(acc["instance_contribution"], "instance_contribution", (1 << 24) - 1)
        uint(acc["instance_mask"], "instance_mask", 255)
        uint(acc["max_candidates"], "max_candidates")
    if "shader_table" in rt:
        shader_tables(rt["shader_table"])
    return rt


def reflection_rows(req, section):
    rows = {}
    for row in array(req.get(section, []), section):
        fields(row, section, "class space register", "name range_size kind stride static_resource_id")
        kind = row["class"]
        check(kind in ("SRV", "UAV", "Sampler", "CBV"), "invalid binding class")
        key = binding(row, kind)
        check(key not in rows, f"ambiguous {section} binding {key}")
        if row.get("name", "") != "":
            string(row["name"], "reflected name")
        for attr in ("kind", "range_size"):
            if attr in row:
                uint(row[attr], attr)
        if row.get("stride") is not None:
            uint(row["stride"], "stride")
        if "static_resource_id" in row or section == "static_resources":
            string(row.get("static_resource_id"), "static_resource_id")
        rows[key] = row
    return rows


class Reflection:
    """Index both inventories once. Only template selectors identify mandatory static extents."""

    def __init__(self, req):
        fields(req, "requirements", "schema_version",
               "artifact_sha256 stage required_features wave_size output_signatures shader_model scope "
               "required_sections missing_sections heap_sites annotations bindings exports work_graph_nodes "
               "host_fields template static_resources export_analysis standalone_eligible")
        check(req["schema_version"] == "host_requirements.v1", "expected host_requirements.v1")
        self.sections = array(req.get("required_sections", []), "required_sections")
        check(all(s in (*HEAPS, "raytracing") for s in self.sections), "unknown required section")
        self.full = not boolean(req.get("standalone_eligible", True), "standalone_eligible")
        self.direct = {}
        for site in array(req.get("heap_sites", []), "heap_sites"):
            fields(site, "heap_sites[]", "heap", "function block instruction handle index_id literal_slot non_uniform")
            heap = site["heap"]
            check(heap in HEAPS, f"unresolved heap site {heap!r}")
            required = self.direct.setdefault(heap, set())
            if site.get("literal_slot") is not None:
                required.add(uint(site["literal_slot"], "literal_slot"))

        rows = reflection_rows(req, "bindings")
        self.by_binding, self.by_name, self.by_id = {}, {}, {}
        for key, resource in reflection_rows(req, "static_resources").items():
            check(key[0] in ("SRV", "UAV"), f"invalid static class {key}")
            check("bindings" not in req or key in rows, f"binding missing for {key}")
            other = rows.get(key, {})
            for attr in resource.keys() & other.keys():
                if attr == "name" and not (resource[attr] and other[attr]):
                    continue
                check(resource[attr] == other[attr], f"{attr} mismatch between requirements inventories for {key}")
            row = {**other, **resource}
            row["name"] = resource.get("name") or other.get("name", "")
            rid = row["static_resource_id"]
            check(rid not in self.by_id, f"duplicate static_resource_id {rid}")
            self.by_id[rid] = self.by_binding[key] = rows[key] = row
            if row["name"]:
                self.by_name[row["name"]] = row
        self.counts = Counter(r["name"] for r in rows.values() if r.get("name"))
        self.required_ids = set()
        template = req.get("template")
        if template is not None:
            fields(template, "template", optional="schema_version contract_set_id resource_heap sampler_heap raytracing")
            for name in HEAPS:
                if name not in template:
                    continue
                heap = fields(template[name], name, "slots", HEAP_FIELDS + " synchronized async_replacement")
                for slot in array(heap["slots"], "template slots"):
                    fields(slot, "template slot", optional=SLOT_FIELDS + " byte_length resource_name static_resource_id")
                    if "static_resource_id" in slot:
                        rid = string(slot["static_resource_id"], "template static_resource_id")
                        check(rid in self.by_id, "unknown template static_resource_id")
                        if "resource_name" in slot:
                            check(slot["resource_name"] == self.by_id[rid]["name"], "template name mismatch")
                        self.required_ids.add(rid)

    def resolve(self, slot, key=None, name=""):
        # Never fall back to a different register after a coordinate mismatch.
        rid = slot.get("static_resource_id")
        if key is not None:
            row = self.by_binding.get(key)
        elif rid:
            row = self.by_id.get(rid)
        else:
            row = self.by_name.get(name)
        check(row, f"no static resource for {key or rid or name!r}")
        check(row["class"] == slot["view_kind"] and row.get("range_size", 1) == 1,
              "incompatible static resource class or array")
        check(slot["writable"] == (row["class"] == "UAV"), "incompatible static writability")
        reflected = row["name"]
        if reflected:
            check(self.counts[reflected] == 1, f"ambiguous reflected name {reflected!r}")
            check(not name or name == reflected, f"name mismatch for {key or rid}: {name!r} vs {reflected!r}")
            slot["resource_name"] = reflected
        else:
            check("resource_name" not in slot, "no reflected name for this slot")
        fmt = FORMATS.get(slot["format"].lower())
        check(fmt, "unsupported static buffer format")
        if "kind" in row:
            check(row["kind"] == (11 if fmt == "raw" else 12), "static buffer format mismatch")
        if fmt == "structured" and "stride" in row:
            check(row["stride"] == slot["element_stride"], "structured stride mismatch")
        slot["static_resource_id"] = row["static_resource_id"]

    def resolve_heaps(self, heaps):
        for name in self.direct:
            check(heaps.get(name, {}).get("slots"), f"missing {name} slots for direct indexing")
        for name, heap in heaps.items():
            heap["direct_indexing_enabled"] = name in self.direct
            for slot in heap["slots"]:
                if "resource_name" in slot or "static_resource_id" in slot:
                    self.resolve(slot, name=slot.get("resource_name", ""))

    def check_coverage(self, result):
        for section in self.sections:
            check(section in result, f"missing required section {section}")
        check(not self.full or "raytracing" in result, "full DXR requires raytracing")
        for name, required in self.direct.items():
            available = {s["slot"] for s in result[name]["slots"] if s["initialized"]}
            check(available and required <= available, f"missing {name} slots for direct indexing")
        slots = result.get("resource_heap", {}).get("slots", [])
        missing = self.required_ids - {s.get("static_resource_id") for s in slots}
        check(not missing, f"missing static extents for {sorted(missing)}")


def merge_static(heaps, views, fmt, reflection):
    if not views:
        return
    heap = heaps.setdefault("resource_heap", dict(generation=0, valid_length=0, direct_indexing_enabled=False,
                                                  synchronized=True, async_replacement=False, slots=[]))
    direct = heap["direct_indexing_enabled"]
    used = {s["slot"] for s in heap["slots"]}
    bindings = set()
    next_index = 0
    for view in views:
        slot, key, name = static_view(view, fmt)
        if key is not None:
            check(key not in bindings, f"duplicate static binding {key}")
            bindings.add(key)
        if reflection:
            reflection.resolve(slot, key, name)
        else:
            check(key, "name-only matching requires --requirements")
            # Without reflection, an unnamed view carries no static selector.
            # A DXIL register number cannot determine a resource's local ID.
            if name:
                slot["resource_name"] = string(name, "resource_name")
        if direct:
            check("slot" in view, "static buffers in a directly indexed heap require explicit slot indices")
            index = view["slot"]
            check(index < heap["valid_length"], "static slot outside captured heap")
        else:
            while next_index in used:
                next_index += 1
            index = next_index
            heap["valid_length"] = max(heap["valid_length"], index + 1)
        check(index not in used, f"static slot collision at {index}")
        used.add(index)
        heap["slots"].append(dict(slot, slot=index))


def symbolic_extents(contract, slots):
    witnesses = {}
    suffixes = {}
    for slot in slots:
        if not slot["initialized"] or slot["view_kind"] == "Sampler":
            continue
        size = slot.pop("byte_length")
        check(size <= U32, f"slot {slot['slot']} byte_length exceeds u32::MAX for --symbolic-lengths")
        label = slot.get("resource_name") or slot.get("static_resource_id") or slot["allocation_id"]
        stem = re.sub(r"[^a-zA-Z0-9_]", "_", label)
        # The fixed suffix excludes every SMT-LIB reserved word, including '_'.
        if stem[0].isdigit() or (stem.lower() + "_").startswith(("ubo_", "cb_")):
            stem = "buf_" + stem
        symbol = f"{stem}_bytes"
        suffix = suffixes.get(stem, 2)
        while symbol in witnesses:
            symbol = f"{stem}_{suffix}_bytes"
            suffix += 1
        suffixes[stem] = suffix
        slot["byte_length_symbol"] = symbol
        witnesses[symbol] = size
    if witnesses:
        contract["symbols"] = [{"name": name, "ty": "u32"} for name in witnesses]
        contract["contracts"] = [{"contract_id": f"extent_{name}", "expression": f"{name} >= {size}"}
                                 for name, size in witnesses.items()]
        contract["vacuity_guard"] = {"canonical_witness": witnesses}


def capture_to_contract(capture, requirements=None, *, format="auto", contract_set_id=None,
                        symbolic_lengths=False, disjoint_static_srv_uav=False):
    fmt = capture_format(capture, format)
    reflection = Reflection(requirements) if requirements is not None else None
    if contract_set_id is None:
        contract_set_id = capture.get("pass_name", "").strip() or "capture"
        if "event_id" in capture:
            contract_set_id += f"_event_{capture['event_id']}"
    result = {"schema_version": "domain_contract.v1", "contract_set_id": string(contract_set_id, "contract_set_id")}
    if disjoint_static_srv_uav:
        result["disjoint_static_srv_uav"] = True
    if fmt == "pix":
        source = fields(capture.get("descriptor_heaps", {}), "descriptor_heaps", optional="resource_heap sampler_heap")
        views = "pipeline_resources"
    else:
        source, views = capture, "static_buffers"
    heaps = {name: descriptor_heap(source[name], name) for name in HEAPS if name in source}
    if reflection:
        reflection.resolve_heaps(heaps)
    merge_static(heaps, array(capture.get(views, []), views), fmt, reflection)
    result.update(heaps)
    if "raytracing" in capture:
        result["raytracing"] = raytracing(capture["raytracing"], reflection is not None and reflection.full)
    if reflection:
        reflection.check_coverage(result)
    check(heaps or "raytracing" in result, "capture has no buffer, heap or raytracing data")
    slots = heaps.get("resource_heap", {}).get("slots", [])
    for heap in heaps.values():
        heap["slots"].sort(key=lambda slot: slot["slot"])
        check(heap["slots"], "empty descriptor heap")
    for key in ("static_resource_id", "resource_name"):
        selectors = [s[key] for s in slots if key in s]
        check(len(selectors) == len(set(selectors)), f"duplicate {key}")
    if symbolic_lengths:
        symbolic_extents(result, slots)
    return result


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(3, f"{self.prog}: {message}\n")


def main(argv=None):
    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", type=Path, required=True, help="Normalized pass capture JSON")
    parser.add_argument("--format", choices=("auto", *SCHEMAS), default="auto")
    parser.add_argument("--requirements", type=Path, help="host_requirements.v1 from contract-template --dxil")
    parser.add_argument("--contract-set-id", help="Override the ID derived from pass_name and event_id")
    parser.add_argument("--symbolic-lengths", action="store_true",
                        help="Use captured byte limits as u32 lower bounds and witness values")
    parser.add_argument("--disjoint-static-srv-uav", action="store_true",
                        help="Assert the host guarantees disjoint static SRV and UAV storage")
    parser.add_argument("--out", type=Path, help="Write canonical UTF-8 JSON here instead of stdout")
    args = parser.parse_args(argv)
    try:
        if args.out:
            for source in (args.input, args.requirements):
                if source:
                    check(args.out.resolve() != source.resolve() and
                          not (args.out.exists() and args.out.samefile(source)), "--out collides with an input")
        req = None
        if args.requirements:
            req = load_json(args.requirements)
            check(isinstance(req, dict), "requirements must be an object")
        result = capture_to_contract(load_json(args.input), req, format=args.format,
                                     contract_set_id=args.contract_set_id, symbolic_lengths=args.symbolic_lengths,
                                     disjoint_static_srv_uav=args.disjoint_static_srv_uav)
        data = (json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
        if args.out:
            args.out.write_bytes(data)
        else:
            sys.stdout.buffer.write(data)
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
