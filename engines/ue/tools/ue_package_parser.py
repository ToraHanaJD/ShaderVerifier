"""General read-only UE 4 / UE 5.5–5.9 .uasset & .umap binary parser.

Reads project packages without modifying the source files.
Handles:
- FPackageFileSummary (UE4 + UE5.0..5.5, including SoftObjectPathsCount/Offset & LocalizationId)
- Name table (ANSI & UTF-16LE FStrings)
- Import table (FObjectImport, dynamic version-aware fields)
- Export table (FObjectExport, dynamic version-aware fields, accurate primary asset selection)
- Tagged UObject properties (both pre-5.4 LoadPropertyTagNoFullType and 5.4/5.5 CompleteTypeName)
- Material, MaterialInstanceConstant, Texture2D, MaterialFunction, and Map reference extraction
- Transitive /Game/ package import closure computation (for isolated physical staging)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import struct
import sys
from typing import Any

sys.dont_write_bytecode = True

PACKAGE_FILE_TAG = 0x9E2A83C1
PKG_UNVERSIONED_PROPERTIES = 0x00002000
PKG_FILTER_EDITOR_ONLY = 0x80000000

# Binary-serialized native UE structs (not tagged property lists)
_NATIVE_STRUCT_SIZES: dict[str, str] = {
    "LinearColor": "<4f",
    "Color": "<4B",
    "Vector": "<3d",      # UE5 LWC FVector3d (fallback <3f if size==12)
    "Vector3f": "<3f",
    "Vector2D": "<2d",    # UE5 LWC FVector2d (fallback <2f if size==8)
    "Vector2f": "<2f",
    "Vector4": "<4d",     # UE5 LWC FVector4d (fallback <4f if size==16)
    "Vector4f": "<4f",
    "Guid": "<4I",
    "IntPoint": "<2i",
    "IntVector": "<3i",
}


class BinaryReader:
    __slots__ = ("data", "pos", "end")

    def __init__(self, data: bytes, pos: int = 0, end: int | None = None) -> None:
        self.data = data
        self.pos = pos
        self.end = len(data) if end is None else end

    def tell(self) -> int:
        return self.pos

    def seek(self, pos: int) -> None:
        if pos < 0 or pos > self.end:
            raise ValueError(f"Seek out of bounds: {pos} not in [0, {self.end}]")
        self.pos = pos

    def remaining(self) -> int:
        return self.end - self.pos

    def read(self, n: int) -> bytes:
        if n < 0 or self.pos + n > self.end:
            raise ValueError(f"Read overflow: pos={self.pos}, n={n}, end={self.end}")
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out

    def unpack(self, fmt: str) -> tuple[Any, ...]:
        sz = struct.calcsize(fmt)
        if self.pos + sz > self.end:
            raise ValueError(f"Unpack overflow for {fmt}: pos={self.pos}, sz={sz}, end={self.end}")
        vals = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += sz
        return vals

    def u8(self) -> int:
        return self.unpack("<B")[0]

    def i32(self) -> int:
        return self.unpack("<i")[0]

    def u32(self) -> int:
        return self.unpack("<I")[0]

    def i64(self) -> int:
        return self.unpack("<q")[0]

    def f32(self) -> float:
        return self.unpack("<f")[0]

    def f64(self) -> float:
        return self.unpack("<d")[0]

    def fstring(self) -> str:
        length = self.i32()
        if length == 0:
            return ""
        if length > 0:
            if length > 1048576:
                raise ValueError(f"Implausible ANSI FString length: {length}")
            raw = self.read(length)
            return raw[:-1].decode("utf-8", errors="replace") if raw.endswith(b"\x00") else raw.decode("utf-8", errors="replace")
        else:
            count = -length
            if count > 1048576:
                raise ValueError(f"Implausible UTF-16 FString length: {count}")
            raw = self.read(count * 2)
            s = raw.decode("utf-16-le", errors="replace")
            return s[:-1] if s.endswith("\x00") else s

    def guid(self) -> str:
        a, b, c, d = self.unpack("<4I")
        return f"{a:08x}{b:08x}{c:08x}{d:08x}"


@dataclass
class UEImport:
    index: int  # negative 1-based FPackageIndex (-1, -2, ...)
    class_package: str
    class_name: str
    outer_index: int
    object_name: str
    package_name: str = ""
    is_optional: bool = False


@dataclass
class UEExport:
    index: int  # positive 1-based FPackageIndex (1, 2, ...)
    class_index: int
    super_index: int
    template_index: int
    outer_index: int
    object_name: str
    object_flags: int
    serial_size: int
    serial_offset: int
    b_is_asset: bool
    class_name: str = ""


@dataclass
class UEPackage:
    path: Path
    game_path: str
    sha256: str
    file_version_ue4: int
    file_version_ue5: int
    package_flags: int
    names: list[str]
    imports: list[UEImport]
    exports: list[UEExport]
    raw: bytes = field(repr=False)

    def read_fname(self, r: BinaryReader) -> tuple[str, int]:
        idx, num = r.unpack("<II")
        if idx >= len(self.names):
            raise ValueError(f"Invalid FName index {idx} (table size {len(self.names)}) in {self.path.name}")
        return self.names[idx], num

    def fname_str(self, r: BinaryReader) -> str:
        name, num = self.read_fname(r)
        return name if num == 0 else f"{name}_{num - 1}"

    def resolve_index_name(self, idx: int) -> str:
        if idx == 0:
            return ""
        if idx < 0:
            pos = -idx - 1
            if 0 <= pos < len(self.imports):
                return self.imports[pos].object_name
            return f"<invalid_import:{idx}>"
        pos = idx - 1
        if 0 <= pos < len(self.exports):
            return self.exports[pos].object_name
        return f"<invalid_export:{idx}>"

    def resolve_import_object_path(self, idx: int) -> tuple[str, str, str]:
        """Return (package_path, object_name, class_name) for a negative import index."""
        if idx >= 0 or (-idx - 1) >= len(self.imports):
            return ("", "", "")
        imp = self.imports[-idx - 1]
        cur = imp
        chain = [cur.object_name]
        pkg = cur.package_name if cur.package_name and cur.package_name != "None" else ""
        guard = 0
        while cur.outer_index < 0 and guard < 16:
            guard += 1
            parent = self.imports[-cur.outer_index - 1]
            if parent.class_name == "Package":
                pkg = parent.object_name
                break
            chain.append(parent.object_name)
            cur = parent
        if not pkg and imp.class_name == "Package":
            pkg = imp.object_name
        return (pkg, ".".join(reversed(chain)), imp.class_name)

    def primary_export(self) -> UEExport | None:
        """Select the real primary asset export (never MetaData or *EditorOnlyData)."""
        stem_cf = self.path.stem.casefold()
        top_level = [
            e for e in self.exports
            if e.outer_index == 0
            and e.class_name not in ("MetaData", "PackageMetaData")
            and not e.class_name.endswith("EditorOnlyData")
            and not e.object_name.endswith("EditorOnlyData")
        ]
        if not top_level:
            return None
        # Priority 1: bIsAsset AND exact short name match
        for e in top_level:
            if e.b_is_asset and e.object_name.casefold() == stem_cf:
                return e
        # Priority 2: exact short name match
        for e in top_level:
            if e.object_name.casefold() == stem_cf:
                return e
        # Priority 3: bIsAsset
        for e in top_level:
            if e.b_is_asset:
                return e
        return top_level[0]

    def imported_game_packages(self) -> list[str]:
        """Return sorted unique /Game/... package paths imported by this asset."""
        pkgs: set[str] = set()
        for imp in self.imports:
            if imp.class_name == "Package" and imp.object_name.startswith("/Game/"):
                pkgs.add(imp.object_name)
            elif imp.package_name and imp.package_name.startswith("/Game/"):
                pkgs.add(imp.package_name)
        return sorted(pkgs)

    def imported_objects_by_class(self, class_names: set[str]) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        seen: set[tuple[str, str, str]] = set()
        for imp in self.imports:
            if imp.class_name in class_names:
                pkg, obj, cls = self.resolve_import_object_path(imp.index)
                key = (pkg, obj, cls)
                if key not in seen:
                    seen.add(key)
                    out.append({"package": pkg, "object": obj, "class": cls})
        return out

    def parse_export_properties(self, exp: UEExport) -> dict[str, Any]:
        """Parse the tagged property block of an export (best-effort, strictly bounded)."""
        if self.package_flags & PKG_UNVERSIONED_PROPERTIES:
            return {}
        if exp.serial_offset <= 0 or exp.serial_size <= 0:
            return {}
        end = min(len(self.raw), exp.serial_offset + exp.serial_size)
        if exp.serial_offset >= end:
            return {}
        r = BinaryReader(self.raw, exp.serial_offset, end)
        # UE 5.4+ (ver_ue5 >= 1011, PROPERTY_TAG_EXTENSION_AND_OVERRIDABLE_SERIALIZATION)
        # writes a 1-byte EObjectSerializationControlExtension header on UObject exports.
        if self.file_version_ue5 >= 1011 and r.remaining() >= 1:
            ctrl = r.u8()
            if ctrl & 0x02:  # OverridableSerialization
                return {}
        props = self._read_tagged_properties(r)
        return props

    def _read_property_type_name(self, r: BinaryReader) -> tuple[str, list[Any]]:
        name, _ = self.read_fname(r)
        num_params = r.i32()
        if num_params < 0 or num_params > 16:
            raise ValueError(f"Implausible FPropertyTypeName num_params={num_params}")
        params = [self._read_property_type_name(r) for _ in range(num_params)]
        return (name, params)

    def _read_property_tag(self, r: BinaryReader) -> dict[str, Any] | None:
        if r.remaining() < 8:
            return None
        name, num = self.read_fname(r)
        if name == "None":
            return None
        full_name = name if num == 0 else f"{name}_{num - 1}"

        if self.file_version_ue5 >= 1012:  # PROPERTY_TAG_COMPLETE_TYPE_NAME
            type_tree = self._read_property_type_name(r)
            prop_type = type_tree[0]
            size = r.i32()
            flags = r.u8()
            array_index = r.i32() if (flags & 0x01) else 0
            if flags & 0x02:
                r.read(16)  # PropertyGuid
            if flags & 0x04:
                ext = r.u8()
                if ext & 0x02:
                    r.u8()   # OverrideOperation
                    r.u32()  # bExperimentalOverridableLogic
            bool_val = bool(flags & 0x10)
            skipped = bool(flags & 0x20)
            struct_name = ""
            inner_type = ""
            inner_struct = ""
            enum_name = ""
            if prop_type == "StructProperty" and type_tree[1]:
                struct_name = type_tree[1][0][0]
            elif prop_type in ("ByteProperty", "EnumProperty") and type_tree[1]:
                enum_name = type_tree[1][0][0]
            elif prop_type in ("ArrayProperty", "SetProperty", "OptionalProperty") and type_tree[1]:
                inner_type = type_tree[1][0][0]
                if inner_type == "StructProperty" and type_tree[1][0][1]:
                    inner_struct = type_tree[1][0][1][0][0]
            return {
                "name": full_name,
                "type": prop_type,
                "size": size,
                "array_index": array_index,
                "bool_val": bool_val,
                "skipped": skipped,
                "struct_name": struct_name,
                "enum_name": enum_name,
                "inner_type": inner_type,
                "inner_struct": inner_struct,
                "complete_type": True,
            }
        else:
            prop_type, _ = self.read_fname(r)
            size = r.i32()
            array_index = r.i32()
            bool_val = False
            struct_name = ""
            enum_name = ""
            inner_type = ""
            if prop_type == "StructProperty":
                struct_name, _ = self.read_fname(r)
                if self.file_version_ue4 >= 441:
                    r.read(16)  # StructGuid
            elif prop_type == "BoolProperty":
                bool_val = bool(r.u8())
            elif prop_type in ("ByteProperty", "EnumProperty"):
                enum_name, _ = self.read_fname(r)
            elif prop_type in ("ArrayProperty", "SetProperty", "OptionalProperty"):
                if prop_type != "ArrayProperty" or self.file_version_ue4 >= 496:
                    inner_type, _ = self.read_fname(r)
            elif prop_type == "MapProperty":
                self.read_fname(r)
                self.read_fname(r)
            if self.file_version_ue4 >= 503:
                has_guid = r.u8()
                if has_guid:
                    r.read(16)
            if self.file_version_ue5 >= 1011:  # PROPERTY_TAG_EXTENSION_AND_OVERRIDABLE_SERIALIZATION
                ext = r.u8()
                if ext & 0x02:
                    r.u8()
                    r.u32()
            return {
                "name": full_name,
                "type": prop_type,
                "size": size,
                "array_index": array_index,
                "bool_val": bool_val,
                "skipped": False,
                "struct_name": struct_name,
                "enum_name": enum_name,
                "inner_type": inner_type,
                "inner_struct": "",
                "complete_type": False,
            }

    def _read_tagged_properties(self, r: BinaryReader, depth: int = 0) -> dict[str, Any]:
        if depth > 12:
            return {}
        result: dict[str, Any] = {}
        while r.remaining() >= 8:
            try:
                tag = self._read_property_tag(r)
            except Exception:
                break
            if tag is None:
                break
            size = tag["size"]
            if size < 0 or size > r.remaining():
                break
            val_start = r.tell()
            val_end = val_start + size
            sub = BinaryReader(self.raw, val_start, val_end)
            try:
                val = self._decode_property_value(tag, sub, depth)
            except Exception:
                val = None
            r.seek(val_end)
            name = tag["name"]
            if tag["array_index"] > 0 or name in result:
                existing = result.get(name)
                if isinstance(existing, dict) and "__indexed__" in existing:
                    existing[tag["array_index"]] = val
                elif name in result:
                    result[name] = {"__indexed__": True, 0: existing, tag["array_index"]: val}
                else:
                    result[name] = {"__indexed__": True, tag["array_index"]: val}
            else:
                result[name] = val
        return result

    def _decode_struct(self, struct_name: str, sub: BinaryReader, depth: int) -> Any:
        rem = sub.remaining()
        if struct_name == "LinearColor" and rem == 16:
            return list(sub.unpack("<4f"))
        if struct_name == "Color" and rem == 4:
            return list(sub.unpack("<4B"))
        if struct_name == "Guid" and rem == 16:
            return sub.guid()
        if struct_name in ("Vector", "Vector3f"):
            if rem == 24:
                return list(sub.unpack("<3d"))
            if rem == 12:
                return list(sub.unpack("<3f"))
        if struct_name in ("Vector2D", "Vector2f"):
            if rem == 16:
                return list(sub.unpack("<2d"))
            if rem == 8:
                return list(sub.unpack("<2f"))
        if struct_name in ("Vector4", "Vector4f"):
            if rem == 32:
                return list(sub.unpack("<4d"))
            if rem == 16:
                return list(sub.unpack("<4f"))
        if struct_name == "IntPoint" and rem == 8:
            return list(sub.unpack("<2i"))
        if struct_name == "IntVector" and rem == 12:
            return list(sub.unpack("<3i"))
        # FExpressionInput / FColorMaterialInput / FScalarMaterialInput / FVectorMaterialInput etc.
        if struct_name.endswith("MaterialInput") or struct_name == "ExpressionInput":
            return self._decode_expression_input(struct_name, sub)
        return self._read_tagged_properties(sub, depth + 1)

    def _decode_expression_input(self, struct_name: str, sub: BinaryReader) -> dict[str, Any]:
        """Decode FExpressionInput / FMaterialInput<T> (native or tagged)."""
        if sub.remaining() < 8:
            return {"connected": False, "raw_size": sub.remaining()}
        start = sub.tell()
        # Check tagged format first (older assets where ExpressionInput was tagged)
        idx0, num0 = struct.unpack_from("<II", sub.data, start)
        if idx0 < len(self.names) and num0 == 0 and self.names[idx0] in (
            "Expression", "OutputIndex", "InputName", "Mask", "UseConstant", "Constant", "None"
        ):
            tp = self._read_tagged_properties(sub, 1)
            expr_ref = tp.get("Expression")
            connected = isinstance(expr_ref, dict) and expr_ref.get("index", 0) != 0
            tp["connected"] = connected
            return tp
        # Native FExpressionInput::Serialize (editor assets):
        #   int32 Expression (FPackageIndex, 0 if unconnected), int32 OutputIndex, ...
        expr_idx, out_idx = struct.unpack_from("<ii", sub.data, start)
        valid_ref = (expr_idx > 0 and expr_idx <= len(self.exports)) or (expr_idx < 0 and (-expr_idx) <= len(self.imports))
        return {
            "connected": bool(expr_idx != 0 and valid_ref),
            "expression_index": expr_idx if valid_ref else 0,
            "expression_name": self.resolve_index_name(expr_idx) if valid_ref else "",
            "output_index": out_idx,
            "raw_size": sub.remaining(),
        }

    def _decode_property_value(self, tag: dict[str, Any], sub: BinaryReader, depth: int) -> Any:
        pt = tag["type"]
        if tag["skipped"]:
            return None
        if pt == "BoolProperty":
            return tag["bool_val"]
        if pt == "FloatProperty" and sub.remaining() >= 4:
            return sub.f32()
        if pt == "DoubleProperty" and sub.remaining() >= 8:
            return sub.f64()
        if pt == "IntProperty" and sub.remaining() >= 4:
            return sub.i32()
        if pt == "UInt32Property" and sub.remaining() >= 4:
            return sub.u32()
        if pt == "Int64Property" and sub.remaining() >= 8:
            return sub.i64()
        if pt == "ByteProperty":
            if tag["enum_name"] and tag["enum_name"] != "None" and sub.remaining() == 8:
                return self.fname_str(sub)
            if sub.remaining() >= 1:
                return sub.u8()
            return None
        if pt == "EnumProperty":
            if sub.remaining() == 8:
                return self.fname_str(sub)
            if sub.remaining() == 1:
                return sub.u8()
            return None
        if pt == "NameProperty" and sub.remaining() == 8:
            return self.fname_str(sub)
        if pt == "StrProperty" and sub.remaining() >= 4:
            return sub.fstring()
        if pt == "ObjectProperty" and sub.remaining() == 4:
            idx = sub.i32()
            if idx < 0:
                pkg, obj, cls = self.resolve_import_object_path(idx)
                return {"ref_kind": "import", "index": idx, "package": pkg, "object": obj, "class": cls}
            elif idx > 0:
                return {"ref_kind": "export", "index": idx, "object": self.resolve_index_name(idx)}
            return None
        if pt == "SoftObjectProperty" and sub.remaining() >= 8:
            # UE5 FSoftObjectPath: PackageName(FName), AssetName(FName), SubPathString(FString)
            if self.file_version_ue5 >= 1007 and sub.remaining() >= 20:
                pkg_n = self.fname_str(sub)
                asset_n = self.fname_str(sub)
                sub_s = sub.fstring() if sub.remaining() >= 4 else ""
                return {"package": pkg_n, "asset": asset_n, "sub_path": sub_s}
            return None
        if pt == "StructProperty":
            return self._decode_struct(tag["struct_name"], sub, depth)
        if pt == "ArrayProperty":
            if sub.remaining() < 4:
                return []
            count = sub.i32()
            if count < 0 or count > 65536:
                return []
            inner = tag["inner_type"]
            if inner == "StructProperty":
                elem_struct = tag["inner_struct"]
                if not tag["complete_type"]:
                    # Pre-5.4 stores an inner FPropertyTag describing the struct array
                    inner_tag = self._read_property_tag(sub)
                    if inner_tag is None:
                        return []
                    elem_struct = inner_tag["struct_name"]
                items: list[Any] = []
                for _ in range(count):
                    if sub.remaining() <= 0:
                        break
                    if elem_struct in _NATIVE_STRUCT_SIZES:
                        fmt = _NATIVE_STRUCT_SIZES[elem_struct]
                        sz = struct.calcsize(fmt)
                        if sub.remaining() < sz:
                            break
                        items.append(list(sub.unpack(fmt)) if elem_struct != "Guid" else sub.guid())
                    else:
                        items.append(self._read_tagged_properties(sub, depth + 1))
                return items
            elif inner == "ObjectProperty":
                items = []
                for _ in range(count):
                    if sub.remaining() < 4:
                        break
                    idx = sub.i32()
                    if idx < 0:
                        pkg, obj, cls = self.resolve_import_object_path(idx)
                        items.append({"ref_kind": "import", "index": idx, "package": pkg, "object": obj, "class": cls})
                    elif idx > 0:
                        items.append({"ref_kind": "export", "index": idx, "object": self.resolve_index_name(idx)})
                    else:
                        items.append(None)
                return items
            elif inner == "NameProperty":
                return [self.fname_str(sub) for _ in range(count) if sub.remaining() >= 8]
            elif inner == "FloatProperty":
                return [sub.f32() for _ in range(count) if sub.remaining() >= 4]
            elif inner == "IntProperty":
                return [sub.i32() for _ in range(count) if sub.remaining() >= 4]
            elif inner == "ByteProperty":
                return list(sub.read(min(count, sub.remaining())))
            return []
        return None


def game_path_for_uasset(uasset_path: Path, content_root: Path) -> str:
    rel = uasset_path.resolve().relative_to(content_root.resolve())
    return "/Game/" + rel.with_suffix("").as_posix()


def uasset_path_for_game_path(game_path: str, content_root: Path) -> Path | None:
    if not game_path.startswith("/Game/"):
        return None
    rel = game_path[len("/Game/"):]
    if any(part in ("", ".", "..") for part in rel.split("/")) or any(ch in rel for ch in ("\\", ":")):
        raise ValueError(f"Invalid game package {game_path!r}")
    for ext in (".uasset", ".umap"):
        cand = content_root / (rel + ext)
        if cand.is_file():
            if not cand.resolve().is_relative_to(content_root.resolve()):
                raise ValueError(f"Package outside Content: {game_path}")
            return cand
    return None


def parse_ue_package(uasset_path: Path, content_root: Path | None = None, *, compute_sha: bool = True) -> UEPackage:
    """Parse a UE 4 / UE 5.5–5.9 .uasset or .umap file strictly read-only."""
    raw = uasset_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest() if compute_sha else ""
    r = BinaryReader(raw)
    tag = r.u32()
    if tag != PACKAGE_FILE_TAG:
        raise ValueError(f"Not a UE package (magic=0x{tag:08x}): {uasset_path}")
    legacy_ver = r.i32()
    if legacy_ver != -4:
        _legacy_ue3 = r.i32()
    ver_ue4 = r.i32()
    ver_ue5 = r.i32() if legacy_ver <= -8 else 0
    _ver_licensee = r.i32()
    if ver_ue5 >= 1016:  # PACKAGE_SAVED_HASH moves TotalHeaderSize before custom versions
        r.read(20)  # SavedHash
        _total_header_size = r.i32()
    if legacy_ver <= -2:
        cv_count = r.i32()
        if cv_count < 0 or cv_count > 4096:
            raise ValueError(f"Implausible CustomVersionCount={cv_count} in {uasset_path}")
        r.read(cv_count * 20)  # FGuid(16) + int32(4)
    if ver_ue5 < 1016:
        _total_header_size = r.i32()
    _package_name = r.fstring()
    package_flags = r.u32()
    name_count = r.i32()
    name_offset = r.i32()
    if ver_ue5 >= 1008:  # ADD_SOFTOBJECTPATH_LIST
        _soft_count = r.i32()
        _soft_offset = r.i32()
    if not (package_flags & PKG_FILTER_EDITOR_ONLY) and ver_ue4 >= 516:
        _localization_id = r.fstring()
    if ver_ue4 >= 459:
        _gather_count = r.i32()
        _gather_offset = r.i32()
    export_count = r.i32()
    export_offset = r.i32()
    import_count = r.i32()
    import_offset = r.i32()

    # Name table
    r.seek(name_offset)
    names: list[str] = []
    for _ in range(name_count):
        s = r.fstring()
        if ver_ue4 >= 504:
            r.u32()  # NonCasePreservingHash + CasePreservingHash (2 x uint16)
        names.append(s)

    def _fname() -> str:
        idx, num = r.unpack("<II")
        if idx >= len(names):
            raise ValueError(f"Invalid FName idx={idx} in {uasset_path.name}")
        return names[idx] if num == 0 else f"{names[idx]}_{num - 1}"

    # Import table
    r.seek(import_offset)
    imports: list[UEImport] = []
    filter_ed = bool(package_flags & PKG_FILTER_EDITOR_ONLY)
    for i in range(import_count):
        cls_pkg = _fname()
        cls_name = _fname()
        outer_idx = r.i32()
        obj_name = _fname()
        pkg_name = ""
        if ver_ue4 >= 520 and not filter_ed:
            pkg_name = _fname()
        is_opt = False
        if ver_ue5 >= 1003:
            is_opt = bool(r.i32())
        imports.append(
            UEImport(
                index=-(i + 1),
                class_package=cls_pkg,
                class_name=cls_name,
                outer_index=outer_idx,
                object_name=obj_name,
                package_name=pkg_name,
                is_optional=is_opt,
            )
        )

    # Export table
    r.seek(export_offset)
    exports: list[UEExport] = []
    unversioned = bool(package_flags & PKG_UNVERSIONED_PROPERTIES)
    for i in range(export_count):
        class_idx = r.i32()
        super_idx = r.i32()
        template_idx = r.i32() if ver_ue4 >= 508 else 0
        outer_idx = r.i32()
        obj_name = _fname()
        obj_flags = r.u32()
        if ver_ue4 < 511:
            serial_size = r.i32()
            serial_offset = r.i32()
        else:
            serial_size = r.i64()
            serial_offset = r.i64()
        _b_forced = r.i32()
        _b_not_client = r.i32()
        _b_not_server = r.i32()
        if ver_ue5 < 1005:  # REMOVE_OBJECT_EXPORT_PACKAGE_GUID
            r.read(16)
        if ver_ue5 >= 1006:  # TRACK_OBJECT_EXPORT_IS_INHERITED
            _b_inherited = r.i32()
        _exp_pkg_flags = r.u32()
        if ver_ue4 >= 365:
            _b_not_always = r.i32()
        b_is_asset = bool(r.i32()) if ver_ue4 >= 485 else False
        if ver_ue5 >= 1003:
            _b_pub_hash = r.i32()
        if ver_ue4 >= 507:
            r.read(20)  # 5 preload dependency int32s
        if (not unversioned) and ver_ue5 >= 1010:
            _script_start = r.i64()
            _script_end = r.i64()
        exports.append(
            UEExport(
                index=i + 1,
                class_index=class_idx,
                super_index=super_idx,
                template_index=template_idx,
                outer_index=outer_idx,
                object_name=obj_name,
                object_flags=obj_flags,
                serial_size=serial_size,
                serial_offset=serial_offset,
                b_is_asset=b_is_asset,
            )
        )

    gpath = game_path_for_uasset(uasset_path, content_root) if content_root is not None else uasset_path.stem
    pkg = UEPackage(
        path=uasset_path,
        game_path=gpath,
        sha256=sha,
        file_version_ue4=ver_ue4,
        file_version_ue5=ver_ue5,
        package_flags=package_flags,
        names=names,
        imports=imports,
        exports=exports,
        raw=raw,
    )
    for e in pkg.exports:
        e.class_name = pkg.resolve_index_name(e.class_index)
    return pkg


def extract_material_metadata(pkg: UEPackage) -> dict[str, Any]:
    """Extract structured material / material-instance / texture / redirector metadata from a UEPackage."""
    prim = pkg.primary_export()
    if prim is None:
        return {
            "game_path": pkg.game_path,
            "file_path": str(pkg.path),
            "sha256": pkg.sha256,
            "asset_class": "Unknown",
            "primary_name": pkg.path.stem,
        }

    cls = prim.class_name
    props = pkg.parse_export_properties(prim)

    info: dict[str, Any] = {
        "game_path": pkg.game_path,
        "file_path": str(pkg.path),
        "sha256": pkg.sha256,
        "asset_class": cls,
        "primary_name": prim.object_name,
        "file_version_ue4": pkg.file_version_ue4,
        "file_version_ue5": pkg.file_version_ue5,
    }

    if cls == "ObjectRedirector":
        # Redirector stores destination FPackageIndex right after properties
        targets = [
            imp for imp in pkg.imports
            if imp.class_name in ("Material", "MaterialInstanceConstant", "MaterialFunction", "Texture2D")
        ]
        info["redirect_targets"] = [
            {"package": pkg.resolve_import_object_path(t.index)[0], "object": t.object_name, "class": t.class_name}
            for t in targets
        ]
        return info

    if cls == "Texture2D":
        srgb = props.get("SRGB")
        comp = props.get("CompressionSettings")
        if isinstance(comp, str) and "::" in comp:
            comp = comp.split("::")[-1]
        info.update(
            {
                "srgb": True if srgb is None else bool(srgb),
                "compression_settings": comp or "TC_Default",
                "flip_green_channel": bool(props.get("bFlipGreenChannel", False)),
                "virtual_texture_streaming": bool(props.get("VirtualTextureStreaming", False)),
                "address_x": props.get("AddressX", "TA_Wrap"),
                "address_y": props.get("AddressY", "TA_Wrap"),
                "lod_group": props.get("LODGroup", "TEXTUREGROUP_World"),
            }
        )
        return info

    if cls == "Material":
        blend_raw = props.get("BlendMode", "BLEND_Opaque")
        if isinstance(blend_raw, str) and "::" in blend_raw:
            blend_raw = blend_raw.split("::")[-1]
        if isinstance(blend_raw, int):
            blend_raw = {
                0: "BLEND_Opaque", 1: "BLEND_Masked", 2: "BLEND_Translucent",
                3: "BLEND_Additive", 4: "BLEND_Modulate", 5: "BLEND_AlphaComposite",
                6: "BLEND_AlphaHoldout",
            }.get(blend_raw, f"BLEND_{blend_raw}")

        sm_raw = props.get("ShadingModel", "MSM_DefaultLit")
        if isinstance(sm_raw, str) and "::" in sm_raw:
            sm_raw = sm_raw.split("::")[-1]
        if isinstance(sm_raw, int):
            sm_raw = {
                0: "MSM_Unlit", 1: "MSM_DefaultLit", 2: "MSM_Subsurface",
                3: "MSM_PreintegratedSkin", 4: "MSM_ClearCoat", 5: "MSM_SubsurfaceProfile",
                6: "MSM_TwoSidedFoliage", 7: "MSM_Hair", 8: "MSM_Cloth", 9: "MSM_Eye",
            }.get(sm_raw, f"MSM_{sm_raw}")

        dom_raw = props.get("MaterialDomain", "MD_Surface")
        if isinstance(dom_raw, str) and "::" in dom_raw:
            dom_raw = dom_raw.split("::")[-1]
        if isinstance(dom_raw, int):
            dom_raw = {
                0: "MD_Surface", 1: "MD_DeferredDecal", 2: "MD_LightFunction",
                3: "MD_Volume", 4: "MD_PostProcess", 5: "MD_UI", 6: "MD_RuntimeVirtualTexture",
            }.get(dom_raw, f"MD_{dom_raw}")

        # Inspect MaterialExpression exports for parameters, switches, UVs, and unsupported nodes
        expr_classes = sorted({e.class_name for e in pkg.exports if e.class_name.startswith("MaterialExpression")})
        scalar_params: dict[str, float] = {}
        vector_params: dict[str, list[float]] = {}
        texture_params: dict[str, dict[str, Any]] = {}
        static_switches: dict[str, bool] = {}
        uv_indices: set[int] = set()
        uses_vt = False
        uses_scene_depth = False
        uses_dither_taa = False
        uses_time = False
        uses_world_normal = False
        uses_world_pos = False
        uses_vertex_color = False

        for e in pkg.exports:
            ec = e.class_name
            if not ec.startswith("MaterialExpression"):
                continue
            if "VirtualTexture" in ec:
                uses_vt = True
            if ec in ("MaterialExpressionSceneDepth", "MaterialExpressionSceneTexture", "MaterialExpressionSceneColor", "MaterialExpressionDepthFade"):
                uses_scene_depth = True
            if "Dither" in ec or ec == "MaterialExpressionTemporalAA":
                uses_dither_taa = True
            if ec in ("MaterialExpressionTime", "MaterialExpressionDeltaTime"):
                uses_time = True
            if ec in ("MaterialExpressionVertexNormalWS", "MaterialExpressionPixelNormalWS", "MaterialExpressionTransform"):
                uses_world_normal = True
            if ec in ("MaterialExpressionWorldPosition", "MaterialExpressionObjectPositionWS", "MaterialExpressionActorPositionWS"):
                uses_world_pos = True
            if ec == "MaterialExpressionVertexColor":
                uses_vertex_color = True
            if ec in (
                "MaterialExpressionScalarParameter",
                "MaterialExpressionVectorParameter",
                "MaterialExpressionTextureSampleParameter2D",
                "MaterialExpressionTextureObjectParameter",
                "MaterialExpressionStaticBoolParameter",
                "MaterialExpressionStaticSwitchParameter",
                "MaterialExpressionTextureCoordinate",
                "MaterialExpressionTextureSample",
            ):
                ep = pkg.parse_export_properties(e)
                if ec == "MaterialExpressionScalarParameter":
                    pname = ep.get("ParameterName")
                    if isinstance(pname, str):
                        scalar_params[pname] = float(ep.get("DefaultValue", 0.0))
                elif ec == "MaterialExpressionVectorParameter":
                    pname = ep.get("ParameterName")
                    if isinstance(pname, str):
                        dv = ep.get("DefaultValue")
                        vector_params[pname] = [float(x) for x in dv] if isinstance(dv, list) and len(dv) == 4 else [0.0, 0.0, 0.0, 1.0]
                elif ec in ("MaterialExpressionTextureSampleParameter2D", "MaterialExpressionTextureObjectParameter"):
                    pname = ep.get("ParameterName")
                    if isinstance(pname, str):
                        tex_ref = ep.get("Texture")
                        sampler_type = ep.get("SamplerType", "SAMPLERTYPE_Color")
                        if isinstance(sampler_type, str) and "::" in sampler_type:
                            sampler_type = sampler_type.split("::")[-1]
                        if isinstance(sampler_type, str) and "Virtual" in sampler_type:
                            uses_vt = True
                        texture_params[pname] = {
                            "texture_package": tex_ref["package"] if isinstance(tex_ref, dict) else "",
                            "texture_object": tex_ref["object"] if isinstance(tex_ref, dict) else "",
                            "sampler_type": sampler_type,
                            "sampler_source": ep.get("SamplerSource", "SSM_FromTextureAsset"),
                        }
                elif ec in ("MaterialExpressionStaticBoolParameter", "MaterialExpressionStaticSwitchParameter"):
                    pname = ep.get("ParameterName")
                    if isinstance(pname, str):
                        static_switches[pname] = bool(ep.get("DefaultValue", False))
                elif ec == "MaterialExpressionTextureCoordinate":
                    uv_indices.add(int(ep.get("CoordinateIndex", 0)))
                elif ec == "MaterialExpressionTextureSample":
                    sampler_type = ep.get("SamplerType", "")
                    if isinstance(sampler_type, str) and "Virtual" in sampler_type:
                        uses_vt = True

        # Check EditorOnlyData export for WPO / Refraction / CustomizedUVs connections
        wpo_connected = False
        refraction_connected = False
        num_customized_uvs = int(props.get("NumCustomizedUVs", 0) or 0)
        for e in pkg.exports:
            if e.class_name == "MaterialEditorOnlyData":
                edp = pkg.parse_export_properties(e)
                wpo_v = edp.get("WorldPositionOffset")
                if isinstance(wpo_v, dict) and wpo_v.get("connected"):
                    wpo_connected = True
                ref_v = edp.get("Refraction")
                if isinstance(ref_v, dict) and ref_v.get("connected"):
                    refraction_connected = True
        wpo_p = props.get("WorldPositionOffset")
        if isinstance(wpo_p, dict) and wpo_p.get("connected"):
            wpo_connected = True
        ref_p = props.get("Refraction")
        if isinstance(ref_p, dict) and ref_p.get("connected"):
            refraction_connected = True

        # Also check imported MaterialFunctions for VT / Dither / SceneDepth / WPO hints
        imported_funcs = pkg.imported_objects_by_class({"MaterialFunction"})
        for fn in imported_funcs:
            fn_name = fn["object"].casefold()
            if "dither" in fn_name:
                uses_dither_taa = True

        info.update(
            {
                "material_domain": dom_raw,
                "blend_mode": blend_raw,
                "shading_model": sm_raw,
                "two_sided": bool(props.get("TwoSided", False)),
                "opacity_mask_clip_value": float(props.get("OpacityMaskClipValue", 0.3333)),
                "dither_opacity_mask": bool(props.get("DitherOpacityMask", False)),
                "num_customized_uvs": num_customized_uvs,
                "wpo_connected": wpo_connected,
                "refraction_connected": refraction_connected,
                "used_with_skeletal_mesh": bool(props.get("bUsedWithSkeletalMesh", False)),
                "uses_vt": uses_vt,
                "uses_scene_depth": uses_scene_depth,
                "uses_dither_taa": uses_dither_taa or bool(props.get("DitherOpacityMask", False)),
                "uses_time": uses_time,
                "uses_world_normal": uses_world_normal,
                "uses_world_pos": uses_world_pos,
                "uses_vertex_color": uses_vertex_color,
                "uv_indices": sorted(uv_indices),
                "scalar_parameters": scalar_params,
                "vector_parameters": vector_params,
                "texture_parameters": texture_params,
                "static_switch_defaults": static_switches,
                "imported_textures": pkg.imported_objects_by_class({"Texture2D", "TextureCube", "RuntimeVirtualTexture"}),
                "imported_functions": imported_funcs,
                "expression_classes": expr_classes,
            }
        )
        return info

    if cls == "MaterialInstanceConstant":
        parent_ref = props.get("Parent")
        parent_pkg = parent_ref["package"] if isinstance(parent_ref, dict) else ""
        parent_obj = parent_ref["object"] if isinstance(parent_ref, dict) else ""

        overrides = props.get("BasePropertyOverrides") or {}
        if not isinstance(overrides, dict):
            overrides = {}

        def _param_name(entry: Any) -> str | None:
            if not isinstance(entry, dict):
                return None
            pi = entry.get("ParameterInfo")
            if isinstance(pi, dict) and isinstance(pi.get("Name"), str):
                return pi["Name"]
            if isinstance(entry.get("ParameterName"), str):
                return entry["ParameterName"]
            return None

        scalar_ov: dict[str, float] = {}
        for item in props.get("ScalarParameterValues") or []:
            pn = _param_name(item)
            if pn is not None and "ParameterValue" in item and item["ParameterValue"] is not None:
                scalar_ov[pn] = float(item["ParameterValue"])

        vector_ov: dict[str, list[float]] = {}
        for item in props.get("VectorParameterValues") or []:
            pn = _param_name(item)
            pv = item.get("ParameterValue") if isinstance(item, dict) else None
            if pn is not None and isinstance(pv, list) and len(pv) == 4:
                vector_ov[pn] = [float(x) for x in pv]

        texture_ov: dict[str, dict[str, str]] = {}
        for item in props.get("TextureParameterValues") or []:
            pn = _param_name(item)
            pv = item.get("ParameterValue") if isinstance(item, dict) else None
            if pn is not None and isinstance(pv, dict):
                texture_ov[pn] = {
                    "texture_package": pv.get("package", ""),
                    "texture_object": pv.get("object", ""),
                    "texture_class": pv.get("class", ""),
                }

        static_switches_ov: dict[str, bool] = {}
        for sp_key in ("StaticParametersRuntime", "StaticParameters"):
            sp = props.get(sp_key)
            if isinstance(sp, dict):
                for sw in sp.get("StaticSwitchParameters") or []:
                    pn = _param_name(sw)
                    if pn is not None and sw.get("bOverride", True):
                        static_switches_ov[pn] = bool(sw.get("Value", False))
        # Also inspect MaterialInstanceEditorOnlyData if present
        for e in pkg.exports:
            if e.class_name == "MaterialInstanceEditorOnlyData":
                edp = pkg.parse_export_properties(e)
                sp = edp.get("StaticParameters")
                if isinstance(sp, dict):
                    for sw in sp.get("StaticSwitchParameters") or []:
                        pn = _param_name(sw)
                        if pn is not None and sw.get("bOverride", True):
                            static_switches_ov[pn] = bool(sw.get("Value", False))

        ov_blend = None
        if overrides.get("bOverride_BlendMode"):
            ov_blend = overrides.get("BlendMode", "BLEND_Opaque")
            if isinstance(ov_blend, int):
                ov_blend = {
                    0: "BLEND_Opaque", 1: "BLEND_Masked", 2: "BLEND_Translucent",
                    3: "BLEND_Additive", 4: "BLEND_Modulate", 5: "BLEND_AlphaComposite",
                    6: "BLEND_AlphaHoldout",
                }.get(ov_blend, f"BLEND_{ov_blend}")
            elif isinstance(ov_blend, str) and "::" in ov_blend:
                ov_blend = ov_blend.split("::")[-1]
        ov_sm = None
        if overrides.get("bOverride_ShadingModel"):
            ov_sm = overrides.get("ShadingModel", "MSM_Unlit")
            if isinstance(ov_sm, int):
                ov_sm = {
                    0: "MSM_Unlit", 1: "MSM_DefaultLit", 2: "MSM_Subsurface",
                    3: "MSM_PreintegratedSkin", 4: "MSM_ClearCoat", 5: "MSM_SubsurfaceProfile",
                    6: "MSM_TwoSidedFoliage", 7: "MSM_Hair", 8: "MSM_Cloth", 9: "MSM_Eye",
                }.get(ov_sm, f"MSM_{ov_sm}")
            elif isinstance(ov_sm, str) and "::" in ov_sm:
                ov_sm = ov_sm.split("::")[-1]
        ov_twosided = bool(overrides.get("TwoSided", False)) if overrides.get("bOverride_TwoSided") else None
        ov_clip = float(overrides["OpacityMaskClipValue"]) if overrides.get("bOverride_OpacityMaskClipValue") and "OpacityMaskClipValue" in overrides else None

        info.update(
            {
                "parent_package": parent_pkg,
                "parent_object": parent_obj,
                "override_blend_mode": ov_blend,
                "override_shading_model": ov_sm,
                "override_two_sided": ov_twosided,
                "override_opacity_mask_clip_value": ov_clip,
                "scalar_overrides": scalar_ov,
                "vector_overrides": vector_ov,
                "texture_overrides": texture_ov,
                "static_switch_overrides": static_switches_ov,
                "imported_textures": pkg.imported_objects_by_class({"Texture2D", "TextureCube", "RuntimeVirtualTexture"}),
            }
        )
        return info

    return info


def compute_transitive_game_closure(
    seed_game_paths: list[str],
    content_root: Path,
    *, strict: bool = False,
) -> tuple[list[Path], list[str]]:
    """Compute transitive /Game/ import closure (strictly read-only) for physical staging.

    Returns (existing_files_sorted, missing_game_paths_sorted).
    """
    visited: set[str] = set()
    queue = deque(dict.fromkeys(seed_game_paths))
    files: dict[str, Path] = {}
    missing: set[str] = set()

    while queue:
        gp = queue.popleft()
        if gp in visited:
            continue
        visited.add(gp)
        p = uasset_path_for_game_path(gp, content_root)
        if p is None:
            missing.add(gp)
            continue
        files[gp] = p
        try:
            pkg = parse_ue_package(p, content_root, compute_sha=False)
            for dep in pkg.imported_game_packages():
                if dep not in visited:
                    queue.append(dep)
        except (ValueError, OSError, struct.error, IndexError) as exc:
            if strict:
                raise ValueError(f"Cannot read dependency closure for {gp}: {exc}") from exc
            # Inspection can still report the package itself for unknown versions.

    return sorted(files.values()), sorted(missing)
