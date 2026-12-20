#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wincrypt.h>
#pragma comment(lib, "crypt32.lib")
#include <d3d11.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "dx12_fence.h"

using Microsoft::WRL::ComPtr;

struct GpuMutexGuard {
    HANDLE h = nullptr;
    GpuMutexGuard() {
        h = CreateMutexW(nullptr, FALSE, L"Local\\ShaderVerifier_GpuReadback_Lock");
        if (!h) throw std::runtime_error("cannot create GPU readback mutex");
        DWORD result = WaitForSingleObject(h, 30000);
        if (result != WAIT_OBJECT_0 && result != WAIT_ABANDONED) {
            CloseHandle(h);
            throw std::runtime_error("could not acquire GPU readback mutex");
        }
    }
    ~GpuMutexGuard() {
        if (h) {
            ReleaseMutex(h);
            CloseHandle(h);
        }
    }
};

struct AdapterMeta {
    std::string adapter_name;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    std::string driver_version;
    unsigned long long adapter_luid = 0;
    std::string device_kind; // "HW_GPU" | "WARP"
    bool d3d11_ok = false;
    bool d3d12_ok = false;
};

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

static std::string wide_to_utf8(const wchar_t* w) {
    if (!w) return {};
    int needed = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) return {};
    std::string out(static_cast<size_t>(needed), '\0');
    if (!WideCharToMultiByte(CP_UTF8, 0, w, -1, out.data(), needed, nullptr, nullptr)) return {};
    out.pop_back();
    return out;
}

static std::string format_driver_version(LARGE_INTEGER umd) {
    uint64_t v = static_cast<uint64_t>(umd.QuadPart);
    uint32_t p1 = static_cast<uint32_t>((v >> 48) & 0xFFFF);
    uint32_t p2 = static_cast<uint32_t>((v >> 32) & 0xFFFF);
    uint32_t p3 = static_cast<uint32_t>((v >> 16) & 0xFFFF);
    uint32_t p4 = static_cast<uint32_t>(v & 0xFFFF);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%u.%u.%u.%u", p1, p2, p3, p4);
    return std::string(buf);
}

static std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("cannot open file: " + path);
    }
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)),
                                std::istreambuf_iterator<char>());
}

static void write_file_bytes(const std::string& path, const uint8_t* data, size_t len) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        throw std::runtime_error("cannot write file: " + path);
    }
    if (len > 0) {
        ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
    }
    if (!ofs) {
        throw std::runtime_error("write error: " + path);
    }
}

static ComPtr<IDXGIAdapter1> select_adapter(bool allow_warp, AdapterMeta& meta) {
    ComPtr<IDXGIFactory4> factory;
    HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&factory));
    if (FAILED(hr)) {
        throw std::runtime_error("CreateDXGIFactory1 failed");
    }
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> adapter;
        hr = factory->EnumAdapters1(i, &adapter);
        if (hr == DXGI_ERROR_NOT_FOUND) break;
        if (FAILED(hr)) throw std::runtime_error("EnumAdapters1 failed");
        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(adapter->GetDesc1(&desc))) throw std::runtime_error("GetDesc1 failed");
        if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0) continue;
        ComPtr<ID3D12Device> test12;
        if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&test12)))) {
            meta.adapter_name = wide_to_utf8(desc.Description);
            meta.vendor_id = desc.VendorId;
            meta.device_id = desc.DeviceId;
            meta.adapter_luid = (static_cast<uint64_t>(static_cast<uint32_t>(desc.AdapterLuid.HighPart)) << 32) | desc.AdapterLuid.LowPart;
            meta.device_kind = "HW_GPU";
            LARGE_INTEGER umd{};
            if (SUCCEEDED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd))) {
                meta.driver_version = format_driver_version(umd);
            } else {
                meta.driver_version = "0.0.0.0";
            }
            meta.d3d12_ok = true;
            ComPtr<ID3D11Device> test11;
            D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
            meta.d3d11_ok = SUCCEEDED(D3D11CreateDevice(
                adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0,
                &fl, 1, D3D11_SDK_VERSION, &test11, nullptr, nullptr));
            return adapter;
        }
    }
    if (allow_warp) {
        ComPtr<IDXGIAdapter1> warp;
        hr = factory->EnumWarpAdapter(IID_PPV_ARGS(&warp));
        if (SUCCEEDED(hr)) {
            DXGI_ADAPTER_DESC1 desc{};
            if (FAILED(warp->GetDesc1(&desc))) throw std::runtime_error("GetDesc1 failed");
            meta.adapter_name = wide_to_utf8(desc.Description);
            meta.vendor_id = desc.VendorId;
            meta.device_id = desc.DeviceId;
            meta.adapter_luid = (static_cast<uint64_t>(static_cast<uint32_t>(desc.AdapterLuid.HighPart)) << 32) | desc.AdapterLuid.LowPart;
            meta.device_kind = "WARP";
            meta.driver_version = "warp";
            meta.d3d11_ok = true;
            meta.d3d12_ok = true;
            return warp;
        }
    }
    throw std::runtime_error("no hardware D3D12 GPU adapter available");
}

static uint32_t align_up(size_t v, uint32_t a) {
    if (v > UINT32_MAX - (a - 1)) throw std::runtime_error("GPU buffer size overflow");
    return (static_cast<uint32_t>(v) + a - 1) & ~(a - 1);
}

static ComPtr<ID3D12Resource> create_d3d12_buffer(
    ID3D12Device* dev,
    uint64_t size,
    D3D12_HEAP_TYPE heap_type,
    D3D12_RESOURCE_FLAGS flags,
    D3D12_RESOURCE_STATES initial_state) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = heap_type;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = std::max<uint64_t>(size, 256);
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;
    ComPtr<ID3D12Resource> res;
    HRESULT hr = dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initial_state, nullptr, IID_PPV_ARGS(&res));
    if (FAILED(hr)) {
        throw std::runtime_error("CreateCommittedResource(buffer) failed");
    }
    return res;
}

static void transition_barrier(
    ID3D12GraphicsCommandList* cmd,
    ID3D12Resource* res,
    D3D12_RESOURCE_STATES before,
    D3D12_RESOURCE_STATES after) {
    if (before == after) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    cmd->ResourceBarrier(1, &b);
}

static void run_dx11_compute(
    IDXGIAdapter1* adapter,
    const std::vector<uint8_t>& shader_bytes,
    uint32_t out_bytes,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t sentinel_u32,
    const std::string& input_path,
    const std::string& cbv_path,
    const std::string& out_path) {
    if (out_bytes == 0 || (out_bytes % 4) != 0) {
        throw std::runtime_error("output-bytes must be positive multiple of 4");
    }
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
    HRESULT hr = D3D11CreateDevice(
        adapter, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0,
        &fl, 1, D3D11_SDK_VERSION, &dev, nullptr, &ctx);
    if (FAILED(hr)) throw std::runtime_error("D3D11CreateDevice failed");

    ComPtr<ID3D11ComputeShader> cs;
    hr = dev->CreateComputeShader(shader_bytes.data(), shader_bytes.size(), nullptr, &cs);
    if (FAILED(hr)) throw std::runtime_error("CreateComputeShader failed");

    // Pre-fill UAV buffer directly from sentinel-initialized data BEFORE Dispatch!
    std::vector<uint32_t> sentinel_buf(out_bytes / 4, sentinel_u32);
    D3D11_BUFFER_DESC uav_desc{};
    uav_desc.ByteWidth = out_bytes;
    uav_desc.Usage = D3D11_USAGE_DEFAULT;
    uav_desc.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    uav_desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    uav_desc.StructureByteStride = 4;
    D3D11_SUBRESOURCE_DATA init_data{};
    init_data.pSysMem = sentinel_buf.data();
    ComPtr<ID3D11Buffer> uav_buf;
    hr = dev->CreateBuffer(&uav_desc, &init_data, &uav_buf);
    if (FAILED(hr)) throw std::runtime_error("D3D11 CreateBuffer(UAV) failed");

    D3D11_UNORDERED_ACCESS_VIEW_DESC uav_view_desc{};
    uav_view_desc.Format = DXGI_FORMAT_UNKNOWN;
    uav_view_desc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    uav_view_desc.Buffer.FirstElement = 0;
    uav_view_desc.Buffer.NumElements = out_bytes / 4;
    ComPtr<ID3D11UnorderedAccessView> uav;
    hr = dev->CreateUnorderedAccessView(uav_buf.Get(), &uav_view_desc, &uav);
    if (FAILED(hr)) throw std::runtime_error("D3D11 CreateUnorderedAccessView failed");

    // Optional SRV t0
    ComPtr<ID3D11Buffer> srv_buf;
    ComPtr<ID3D11ShaderResourceView> srv;
    if (!input_path.empty()) {
        auto in_bytes = read_file_bytes(input_path);
        if (in_bytes.empty() || in_bytes.size() % 4 != 0 || in_bytes.size() > UINT32_MAX)
            throw std::runtime_error("invalid SRV t0 byte length");
        {
            D3D11_BUFFER_DESC sd{};
            sd.ByteWidth = static_cast<UINT>(in_bytes.size());
            sd.Usage = D3D11_USAGE_IMMUTABLE;
            sd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            sd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
            sd.StructureByteStride = 4;
            D3D11_SUBRESOURCE_DATA sinit{ in_bytes.data(), 0, 0 };
            hr = dev->CreateBuffer(&sd, &sinit, &srv_buf);
            if (FAILED(hr)) throw std::runtime_error("D3D11 CreateBuffer(SRV) failed");
            D3D11_SHADER_RESOURCE_VIEW_DESC svd{};
            svd.Format = DXGI_FORMAT_UNKNOWN;
            svd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
            svd.Buffer.FirstElement = 0;
            svd.Buffer.NumElements = static_cast<UINT>(in_bytes.size() / 4);
            hr = dev->CreateShaderResourceView(srv_buf.Get(), &svd, &srv);
            if (FAILED(hr)) throw std::runtime_error("D3D11 CreateSRV failed");
        }
    }

    // Optional CBV b0
    ComPtr<ID3D11Buffer> cb_buf;
    if (!cbv_path.empty()) {
        auto cb_bytes = read_file_bytes(cbv_path);
        if (cb_bytes.empty() || cb_bytes.size() > 65536) throw std::runtime_error("invalid CBV b0 byte length");
        {
            uint32_t aligned = align_up(cb_bytes.size(), 16);
            cb_bytes.resize(aligned, 0);
            D3D11_BUFFER_DESC cd{};
            cd.ByteWidth = aligned;
            cd.Usage = D3D11_USAGE_IMMUTABLE;
            cd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
            D3D11_SUBRESOURCE_DATA cinit{ cb_bytes.data(), 0, 0 };
            hr = dev->CreateBuffer(&cd, &cinit, &cb_buf);
            if (FAILED(hr)) throw std::runtime_error("D3D11 CreateBuffer(CBV) failed");
        }
    }

    ctx->CSSetShader(cs.Get(), nullptr, 0);
    ID3D11UnorderedAccessView* uavs[] = { uav.Get() };
    ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
    if (srv) {
        ID3D11ShaderResourceView* srvs[] = { srv.Get() };
        ctx->CSSetShaderResources(0, 1, srvs);
    }
    if (cb_buf) {
        ID3D11Buffer* cbs[] = { cb_buf.Get() };
        ctx->CSSetConstantBuffers(0, 1, cbs);
    }
    ctx->Dispatch(gx, gy, gz);

    D3D11_BUFFER_DESC stg_desc{};
    stg_desc.ByteWidth = out_bytes;
    stg_desc.Usage = D3D11_USAGE_STAGING;
    stg_desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Buffer> staging;
    hr = dev->CreateBuffer(&stg_desc, nullptr, &staging);
    if (FAILED(hr)) throw std::runtime_error("D3D11 CreateBuffer(staging) failed");
    ctx->CopyResource(staging.Get(), uav_buf.Get());
    ctx->Flush();

    D3D11_MAPPED_SUBRESOURCE mapped{};
    hr = ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped);
    if (FAILED(hr)) throw std::runtime_error("D3D11 Map(staging) failed");
    write_file_bytes(out_path, reinterpret_cast<const uint8_t*>(mapped.pData), out_bytes);
    ctx->Unmap(staging.Get(), 0);
}

static void run_dx12_compute(
    IDXGIAdapter1* adapter,
    const std::vector<uint8_t>& shader_bytes,
    uint32_t out_bytes,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t sentinel_u32,
    const std::string& input_path,
    const std::string& cbv_path,
    const std::string& out_path) {
    if (out_bytes == 0 || (out_bytes % 4) != 0) {
        throw std::runtime_error("output-bytes must be positive multiple of 4");
    }
    ComPtr<ID3D12Device> dev;
    HRESULT hr = D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev));
    if (FAILED(hr)) throw std::runtime_error("D3D12CreateDevice failed");

    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> queue;
    hr = dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue));
    if (FAILED(hr)) throw std::runtime_error("CreateCommandQueue failed");

    ComPtr<ID3D12CommandAllocator> alloc;
    hr = dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc));
    if (FAILED(hr)) throw std::runtime_error("CreateCommandAllocator failed");

    ComPtr<ID3D12GraphicsCommandList> cmd;
    hr = dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&cmd));
    if (FAILED(hr)) throw std::runtime_error("CreateCommandList failed");

    // Root signature: param 0 = UAV u0, param 1 = SRV t0, param 2 = CBV b0
    D3D12_ROOT_PARAMETER params[3]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    params[0].Descriptor.ShaderRegister = 0;
    params[0].Descriptor.RegisterSpace = 0;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    params[1].Descriptor.ShaderRegister = 0;
    params[1].Descriptor.RegisterSpace = 0;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[2].Descriptor.ShaderRegister = 0;
    params[2].Descriptor.RegisterSpace = 0;
    params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rsd{};
    rsd.NumParameters = 3;
    rsd.pParameters = params;
    ComPtr<ID3DBlob> sig_blob, err_blob;
    hr = D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig_blob, &err_blob);
    if (FAILED(hr)) throw std::runtime_error("D3D12SerializeRootSignature failed");
    ComPtr<ID3D12RootSignature> root_sig;
    hr = dev->CreateRootSignature(0, sig_blob->GetBufferPointer(), sig_blob->GetBufferSize(), IID_PPV_ARGS(&root_sig));
    if (FAILED(hr)) throw std::runtime_error("CreateRootSignature failed");

    D3D12_COMPUTE_PIPELINE_STATE_DESC pso_desc{};
    pso_desc.pRootSignature = root_sig.Get();
    pso_desc.CS.pShaderBytecode = shader_bytes.data();
    pso_desc.CS.BytecodeLength = shader_bytes.size();
    ComPtr<ID3D12PipelineState> pso;
    hr = dev->CreateComputePipelineState(&pso_desc, IID_PPV_ARGS(&pso));
    if (FAILED(hr)) throw std::runtime_error("CreateComputePipelineState failed");

    uint64_t buf_sz = align_up(out_bytes, 256);
    auto uav_buf = create_d3d12_buffer(dev.Get(), buf_sz, D3D12_HEAP_TYPE_DEFAULT,
                                       D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
    auto upload_sent = create_d3d12_buffer(dev.Get(), buf_sz, D3D12_HEAP_TYPE_UPLOAD,
                                           D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    auto readback_buf = create_d3d12_buffer(dev.Get(), buf_sz, D3D12_HEAP_TYPE_READBACK,
                                            D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

    // Fill upload buffer with exact 32-bit sentinel bit-pattern!
    void* up_ptr = nullptr;
    hr = upload_sent->Map(0, nullptr, &up_ptr);
    if (FAILED(hr)) throw std::runtime_error("Map(upload_sentinel) failed");
    uint32_t* up_u32 = reinterpret_cast<uint32_t*>(up_ptr);
    for (uint64_t i = 0; i < buf_sz / 4; ++i) up_u32[i] = sentinel_u32;
    upload_sent->Unmap(0, nullptr);

    // Dummy or real SRV t0 & CBV b0
    std::vector<uint8_t> in_bytes = input_path.empty() ? std::vector<uint8_t>(256, 0) : read_file_bytes(input_path);
    if (in_bytes.empty() || in_bytes.size() % 4 != 0) throw std::runtime_error("invalid SRV t0 byte length");
    in_bytes.resize(align_up(in_bytes.size(), 256), 0);
    auto srv_buf = create_d3d12_buffer(dev.Get(), align_up(in_bytes.size(), 256),
                                       D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* sp = nullptr;
    if (FAILED(srv_buf->Map(0, nullptr, &sp))) throw std::runtime_error("D3D12 resource Map failed");
    std::memcpy(sp, in_bytes.data(), in_bytes.size());
    srv_buf->Unmap(0, nullptr);

    std::vector<uint8_t> cb_bytes = cbv_path.empty() ? std::vector<uint8_t>(256, 0) : read_file_bytes(cbv_path);
    if (cb_bytes.empty() || cb_bytes.size() > 65536) throw std::runtime_error("invalid CBV b0 byte length");
    cb_bytes.resize(align_up(cb_bytes.size(), 256), 0);
    auto cbv_buf = create_d3d12_buffer(dev.Get(), align_up(cb_bytes.size(), 256),
                                       D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* cp = nullptr;
    if (FAILED(cbv_buf->Map(0, nullptr, &cp))) throw std::runtime_error("D3D12 resource Map failed");
    std::memcpy(cp, cb_bytes.data(), cb_bytes.size());
    cbv_buf->Unmap(0, nullptr);

    // Mandatory raw GPU upload sentinel copy BEFORE Dispatch!
    cmd->CopyBufferRegion(uav_buf.Get(), 0, upload_sent.Get(), 0, buf_sz);
    transition_barrier(cmd.Get(), uav_buf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    cmd->SetComputeRootSignature(root_sig.Get());
    cmd->SetPipelineState(pso.Get());
    cmd->SetComputeRootUnorderedAccessView(0, uav_buf->GetGPUVirtualAddress());
    cmd->SetComputeRootShaderResourceView(1, srv_buf->GetGPUVirtualAddress());
    cmd->SetComputeRootConstantBufferView(2, cbv_buf->GetGPUVirtualAddress());
    cmd->Dispatch(gx, gy, gz);

    transition_barrier(cmd.Get(), uav_buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd->CopyBufferRegion(readback_buf.Get(), 0, uav_buf.Get(), 0, out_bytes);
    hr = cmd->Close();
    if (FAILED(hr)) throw std::runtime_error("CommandList::Close failed");

    ID3D12CommandList* lists[] = { cmd.Get() };
    queue->ExecuteCommandLists(1, lists);
    Dx12FenceWaiter waiter(dev.Get());
    waiter.wait(queue.Get());

    void* rb_ptr = nullptr;
    D3D12_RANGE rr{ 0, out_bytes };
    hr = readback_buf->Map(0, &rr, &rb_ptr);
    if (FAILED(hr)) throw std::runtime_error("Map(readback) failed");
    write_file_bytes(out_path, reinterpret_cast<const uint8_t*>(rb_ptr), out_bytes);
    D3D12_RANGE wr{ 0, 0 };
    readback_buf->Unmap(0, &wr);
}

static std::string payload_sha256(const std::vector<uint8_t>& bytes) {
    BYTE digest[32];
    DWORD size = sizeof(digest);
    if (bytes.size() > MAXDWORD || !CryptHashCertificate2(L"SHA256", 0, nullptr, bytes.data(),
            static_cast<DWORD>(bytes.size()), digest, &size) || size != sizeof(digest)) {
        throw std::runtime_error("could not hash shader bytecode");
    }
    static constexpr char digits[] = "0123456789abcdef";
    std::string hex;
    hex.reserve(64);
    for (BYTE value : digest) {
        hex.push_back(digits[value >> 4]);
        hex.push_back(digits[value & 15]);
    }
    return hex;
}

static void run_dx12_mrt4(
    IDXGIAdapter1* adapter,
    const std::vector<uint8_t>& ps_bytes,
    const std::string& vs_shader_path,
    std::string& vs_sha256,
    uint32_t width, uint32_t height,
    uint32_t sentinel_u32,
    float depth_sentinel,
    const std::string& cbv_path,
    const std::string& out_path) {
    if (width == 0 || height == 0 || width > 256 || height > 256) {
        throw std::runtime_error("dx12_mrt4 dimensions must be in 1..=256");
    }
    ComPtr<ID3D12Device> dev;
    HRESULT hr = D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev));
    if (FAILED(hr)) throw std::runtime_error("D3D12CreateDevice failed");

    std::vector<uint8_t> vs_bytes;
    ComPtr<ID3DBlob> vs_blob, vs_err;
    if (!vs_shader_path.empty()) {
        vs_bytes = read_file_bytes(vs_shader_path);
    } else {
        // Compile built-in fullscreen triangle VS (Z = 0.5f, UV in [0..2]) using D3DCompile (vs_5_0)
        const char* vs_hlsl =
            "struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };\n"
            "VSOut main(uint id : SV_VertexID) {\n"
            "  VSOut o;\n"
            "  float2 p = float2((id == 1) ? 3.0 : -1.0, (id == 2) ? 3.0 : -1.0);\n"
            "  o.pos = float4(p, 0.5, 1.0);\n"
            "  o.uv = p * 0.5 + 0.5;\n"
            "  return o;\n"
            "}\n";
        hr = D3DCompile(vs_hlsl, std::strlen(vs_hlsl), "fs_vs.hlsl", nullptr, nullptr,
                        "main", "vs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &vs_blob, &vs_err);
        if (FAILED(hr)) throw std::runtime_error("D3DCompile(VS) failed");
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(vs_blob->GetBufferPointer());
        vs_bytes.assign(bp, bp + vs_blob->GetBufferSize());
    }
    vs_sha256 = payload_sha256(vs_bytes);

    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> queue;
    hr = dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue));
    if (FAILED(hr)) throw std::runtime_error("CreateCommandQueue failed");
    ComPtr<ID3D12CommandAllocator> alloc;
    hr = dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc));
    if (FAILED(hr)) throw std::runtime_error("CreateCommandAllocator failed");
    ComPtr<ID3D12GraphicsCommandList> cmd;
    hr = dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&cmd));
    if (FAILED(hr)) throw std::runtime_error("CreateCommandList failed");

    // Root signature with 1 CBV b0
    D3D12_ROOT_PARAMETER rp{};
    rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    rp.Descriptor.ShaderRegister = 0;
    rp.Descriptor.RegisterSpace = 0;
    rp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC rsd{};
    rsd.NumParameters = 1;
    rsd.pParameters = &rp;
    ComPtr<ID3DBlob> sig_blob, err_blob;
    hr = D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig_blob, &err_blob);
    if (FAILED(hr)) throw std::runtime_error("SerializeRootSignature(MRT4) failed");
    ComPtr<ID3D12RootSignature> root_sig;
    hr = dev->CreateRootSignature(0, sig_blob->GetBufferPointer(), sig_blob->GetBufferSize(), IID_PPV_ARGS(&root_sig));
    if (FAILED(hr)) throw std::runtime_error("CreateRootSignature(MRT4) failed");

    D3D12_GRAPHICS_PIPELINE_STATE_DESC pso_desc{};
    pso_desc.pRootSignature = root_sig.Get();
    pso_desc.VS = { vs_bytes.data(), vs_bytes.size() };
    pso_desc.PS = { ps_bytes.data(), ps_bytes.size() };
    pso_desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    pso_desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    pso_desc.RasterizerState.DepthClipEnable = TRUE;
    pso_desc.BlendState.AlphaToCoverageEnable = FALSE;
    pso_desc.BlendState.IndependentBlendEnable = FALSE;
    for (int i = 0; i < 4; ++i) {
        pso_desc.BlendState.RenderTarget[i].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        pso_desc.RTVFormats[i] = DXGI_FORMAT_R32G32B32A32_FLOAT;
    }
    pso_desc.NumRenderTargets = 4;
    pso_desc.DSVFormat = DXGI_FORMAT_D32_FLOAT;
    pso_desc.DepthStencilState.DepthEnable = TRUE;
    pso_desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    pso_desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    pso_desc.SampleMask = UINT_MAX;
    pso_desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pso_desc.SampleDesc.Count = 1;
    ComPtr<ID3D12PipelineState> pso;
    hr = dev->CreateGraphicsPipelineState(&pso_desc, IID_PPV_ARGS(&pso));
    if (FAILED(hr)) throw std::runtime_error("CreateGraphicsPipelineState(MRT4) failed");

    // Descriptor heaps for 4 RTV + 1 DSV
    D3D12_DESCRIPTOR_HEAP_DESC rtv_hd{};
    rtv_hd.NumDescriptors = 4;
    rtv_hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    ComPtr<ID3D12DescriptorHeap> rtv_heap;
    dev->CreateDescriptorHeap(&rtv_hd, IID_PPV_ARGS(&rtv_heap));
    UINT rtv_inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);

    D3D12_DESCRIPTOR_HEAP_DESC dsv_hd{};
    dsv_hd.NumDescriptors = 1;
    dsv_hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
    ComPtr<ID3D12DescriptorHeap> dsv_heap;
    dev->CreateDescriptorHeap(&dsv_hd, IID_PPV_ARGS(&dsv_heap));

    D3D12_HEAP_PROPERTIES hp_def{};
    hp_def.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rtv_rd{};
    rtv_rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rtv_rd.Width = width;
    rtv_rd.Height = height;
    rtv_rd.DepthOrArraySize = 1;
    rtv_rd.MipLevels = 1;
    rtv_rd.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    rtv_rd.SampleDesc.Count = 1;
    rtv_rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;

    const uint32_t rtv_row_pitch = align_up(width * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    const uint32_t rtv_slice_sz = rtv_row_pitch * height;
    auto sent_upload = create_d3d12_buffer(dev.Get(), rtv_slice_sz, D3D12_HEAP_TYPE_UPLOAD,
                                           D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    {
        void* sp = nullptr;
        if (FAILED(sent_upload->Map(0, nullptr, &sp))) throw std::runtime_error("D3D12 resource Map failed");
        uint32_t* u = reinterpret_cast<uint32_t*>(sp);
        for (uint32_t i = 0; i < rtv_slice_sz / 4; ++i) u[i] = sentinel_u32;
        sent_upload->Unmap(0, nullptr);
    }

    ComPtr<ID3D12Resource> rtv_tex[4];
    ComPtr<ID3D12Resource> rtv_rb[4];
    D3D12_CPU_DESCRIPTOR_HANDLE rtv_handles[4];
    for (int i = 0; i < 4; ++i) {
        hr = dev->CreateCommittedResource(&hp_def, D3D12_HEAP_FLAG_NONE, &rtv_rd,
                                          D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rtv_tex[i]));
        if (FAILED(hr)) throw std::runtime_error("CreateCommittedResource(RTV) failed");
        rtv_handles[i] = rtv_heap->GetCPUDescriptorHandleForHeapStart();
        rtv_handles[i].ptr += static_cast<SIZE_T>(i) * rtv_inc;
        dev->CreateRenderTargetView(rtv_tex[i].Get(), nullptr, rtv_handles[i]);

        // Raw GPU upload sentinel pre-fill for every RTV texture (NEVER ClearRenderTargetView)!
        D3D12_TEXTURE_COPY_LOCATION dst_loc{};
        dst_loc.pResource = rtv_tex[i].Get();
        dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        D3D12_TEXTURE_COPY_LOCATION src_loc{};
        src_loc.pResource = sent_upload.Get();
        src_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        src_loc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        src_loc.PlacedFootprint.Footprint.Width = width;
        src_loc.PlacedFootprint.Footprint.Height = height;
        src_loc.PlacedFootprint.Footprint.Depth = 1;
        src_loc.PlacedFootprint.Footprint.RowPitch = rtv_row_pitch;
        cmd->CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, nullptr);
        transition_barrier(cmd.Get(), rtv_tex[i].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET);

        rtv_rb[i] = create_d3d12_buffer(dev.Get(), rtv_slice_sz, D3D12_HEAP_TYPE_READBACK,
                                        D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    }

    // D32_FLOAT Depth texture pre-filled with depth_sentinel (1.0f in pass 1, 0.875f in pass 2)
    D3D12_RESOURCE_DESC dsv_rd{};
    dsv_rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    dsv_rd.Width = width;
    dsv_rd.Height = height;
    dsv_rd.DepthOrArraySize = 1;
    dsv_rd.MipLevels = 1;
    dsv_rd.Format = DXGI_FORMAT_D32_FLOAT;
    dsv_rd.SampleDesc.Count = 1;
    dsv_rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    D3D12_CLEAR_VALUE dsv_cv{};
    dsv_cv.Format = DXGI_FORMAT_D32_FLOAT;
    dsv_cv.DepthStencil.Depth = depth_sentinel;
    ComPtr<ID3D12Resource> dsv_tex;
    hr = dev->CreateCommittedResource(&hp_def, D3D12_HEAP_FLAG_NONE, &dsv_rd,
                                      D3D12_RESOURCE_STATE_COPY_DEST, &dsv_cv, IID_PPV_ARGS(&dsv_tex));
    if (FAILED(hr)) throw std::runtime_error("CreateCommittedResource(DSV) failed");
    auto dsv_handle = dsv_heap->GetCPUDescriptorHandleForHeapStart();
    dev->CreateDepthStencilView(dsv_tex.Get(), nullptr, dsv_handle);

    const uint32_t dsv_row_pitch = align_up(width * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    const uint32_t dsv_slice_sz = dsv_row_pitch * height;
    auto depth_upload = create_d3d12_buffer(dev.Get(), dsv_slice_sz, D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* depth_data = nullptr;
    if (FAILED(depth_upload->Map(0, nullptr, &depth_data))) throw std::runtime_error("Map depth sentinel failed");
    std::fill_n(static_cast<float*>(depth_data), dsv_slice_sz / sizeof(float), depth_sentinel);
    depth_upload->Unmap(0, nullptr);
    D3D12_TEXTURE_COPY_LOCATION depth_src{};
    depth_src.pResource = depth_upload.Get();
    depth_src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    depth_src.PlacedFootprint.Footprint = { DXGI_FORMAT_R32_FLOAT, width, height, 1, dsv_row_pitch };
    D3D12_TEXTURE_COPY_LOCATION depth_dst{};
    depth_dst.pResource = dsv_tex.Get();
    depth_dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    cmd->CopyTextureRegion(&depth_dst, 0, 0, 0, &depth_src, nullptr);
    transition_barrier(cmd.Get(), dsv_tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    auto dsv_rb = create_d3d12_buffer(dev.Get(), dsv_slice_sz, D3D12_HEAP_TYPE_READBACK,
                                      D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

    std::vector<uint8_t> cb_bytes = cbv_path.empty() ? std::vector<uint8_t>(256, 0) : read_file_bytes(cbv_path);
    if (cb_bytes.empty() || cb_bytes.size() > 65536) throw std::runtime_error("invalid CBV b0 byte length");
    cb_bytes.resize(align_up(cb_bytes.size(), 256), 0);
    auto cbv_buf = create_d3d12_buffer(dev.Get(), align_up(cb_bytes.size(), 256),
                                       D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    {
        void* cp = nullptr;
        if (FAILED(cbv_buf->Map(0, nullptr, &cp))) throw std::runtime_error("D3D12 resource Map failed");
        std::memcpy(cp, cb_bytes.data(), cb_bytes.size());
        cbv_buf->Unmap(0, nullptr);
    }

    D3D12_VIEWPORT vp{ 0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f };
    D3D12_RECT sc{ 0, 0, static_cast<LONG>(width), static_cast<LONG>(height) };
    cmd->SetGraphicsRootSignature(root_sig.Get());
    cmd->SetPipelineState(pso.Get());
    cmd->SetGraphicsRootConstantBufferView(0, cbv_buf->GetGPUVirtualAddress());
    cmd->RSSetViewports(1, &vp);
    cmd->RSSetScissorRects(1, &sc);
    cmd->OMSetRenderTargets(4, rtv_handles, FALSE, &dsv_handle);
    cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    cmd->DrawInstanced(3, 1, 0, 0);

    // Copy 4 RTVs + DSV to readback buffers
    for (int i = 0; i < 4; ++i) {
        transition_barrier(cmd.Get(), rtv_tex[i].Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION src_loc{};
        src_loc.pResource = rtv_tex[i].Get();
        src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        D3D12_TEXTURE_COPY_LOCATION dst_loc{};
        dst_loc.pResource = rtv_rb[i].Get();
        dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst_loc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        dst_loc.PlacedFootprint.Footprint.Width = width;
        dst_loc.PlacedFootprint.Footprint.Height = height;
        dst_loc.PlacedFootprint.Footprint.Depth = 1;
        dst_loc.PlacedFootprint.Footprint.RowPitch = rtv_row_pitch;
        cmd->CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, nullptr);
    }
    transition_barrier(cmd.Get(), dsv_tex.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COPY_SOURCE);
    {
        D3D12_TEXTURE_COPY_LOCATION src_loc{};
        src_loc.pResource = dsv_tex.Get();
        src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        D3D12_TEXTURE_COPY_LOCATION dst_loc{};
        dst_loc.pResource = dsv_rb.Get();
        dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst_loc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R32_FLOAT;
        dst_loc.PlacedFootprint.Footprint.Width = width;
        dst_loc.PlacedFootprint.Footprint.Height = height;
        dst_loc.PlacedFootprint.Footprint.Depth = 1;
        dst_loc.PlacedFootprint.Footprint.RowPitch = dsv_row_pitch;
        cmd->CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, nullptr);
    }

    hr = cmd->Close();
    if (FAILED(hr)) throw std::runtime_error("CommandList::Close(MRT4) failed");
    ID3D12CommandList* lists[] = { cmd.Get() };
    queue->ExecuteCommandLists(1, lists);
    Dx12FenceWaiter waiter(dev.Get());
    waiter.wait(queue.Get());

    // Pack tightly: [RTV0, RTV1, RTV2, RTV3, DSV] without row-pitch padding
    std::vector<uint8_t> packed;
    packed.reserve(static_cast<size_t>(width) * height * (4 * 16 + 4));
    for (int i = 0; i < 4; ++i) {
        void* p = nullptr;
        D3D12_RANGE rr{ 0, rtv_slice_sz };
        if (FAILED(rtv_rb[i]->Map(0, &rr, &p))) throw std::runtime_error("D3D12 resource Map failed");
        const uint8_t* base = reinterpret_cast<const uint8_t*>(p);
        for (uint32_t y = 0; y < height; ++y) {
            packed.insert(packed.end(), base + y * rtv_row_pitch, base + y * rtv_row_pitch + width * 16);
        }
        D3D12_RANGE wr{ 0, 0 };
        rtv_rb[i]->Unmap(0, &wr);
    }
    {
        void* p = nullptr;
        D3D12_RANGE rr{ 0, dsv_slice_sz };
        if (FAILED(dsv_rb->Map(0, &rr, &p))) throw std::runtime_error("D3D12 resource Map failed");
        const uint8_t* base = reinterpret_cast<const uint8_t*>(p);
        for (uint32_t y = 0; y < height; ++y) {
            packed.insert(packed.end(), base + y * dsv_row_pitch, base + y * dsv_row_pitch + width * 4);
        }
        D3D12_RANGE wr{ 0, 0 };
        dsv_rb->Unmap(0, &wr);
    }
    write_file_bytes(out_path, packed.data(), packed.size());
}

int main(int argc, char** argv) {
    try {
        std::string mode;
        std::string shader_path;
        std::string vs_shader_path;
        std::string input_path;
        std::string cbv_path;
        std::string out_path;
        uint32_t out_bytes = 64;
        uint32_t gx = 1, gy = 1, gz = 1;
        uint32_t width = 8, height = 8;
        uint32_t sentinel_u32 = 0xDEADBEEFu;
        float depth_sentinel = 1.0f;
        bool allow_warp = false;
        bool probe = false;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next_arg = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
                return argv[++i];
            };
            if (a == "--probe") probe = true;
            else if (a == "--allow-warp") allow_warp = true;
            else if (a == "--mode") mode = next_arg();
            else if (a == "--shader") shader_path = next_arg();
            else if (a == "--vs-shader") vs_shader_path = next_arg();
            else if (a == "--input-bin") input_path = next_arg();
            else if (a == "--cbv-bin") cbv_path = next_arg();
            else if (a == "--out-bin") out_path = next_arg();
            else if (a == "--output-bytes") out_bytes = static_cast<uint32_t>(std::stoul(next_arg()));
            else if (a == "--width") width = static_cast<uint32_t>(std::stoul(next_arg()));
            else if (a == "--height") height = static_cast<uint32_t>(std::stoul(next_arg()));
            else if (a == "--sentinel-u32") sentinel_u32 = static_cast<uint32_t>(std::stoul(next_arg(), nullptr, 0));
            else if (a == "--depth-sentinel") depth_sentinel = std::stof(next_arg());
            else if (a == "--dispatch") {
                std::string d = next_arg();
                std::sscanf(d.c_str(), "%u,%u,%u", &gx, &gy, &gz);
            }
        }

        GpuMutexGuard lock;
        AdapterMeta meta;
        auto adapter = select_adapter(allow_warp, meta);

        if (probe) {
            std::printf(
                "{\"ok\":true,\"adapter_name\":\"%s\",\"vendor_id\":%u,\"device_id\":%u,"
                "\"adapter_luid\":\"%016llx\",\"driver_version\":\"%s\",\"device_kind\":\"%s\",\"d3d11_available\":%s,\"d3d12_available\":%s}\n",
                json_escape(meta.adapter_name).c_str(),
                meta.vendor_id,
                meta.device_id, meta.adapter_luid,
                json_escape(meta.driver_version).c_str(),
                meta.device_kind.c_str(),
                meta.d3d11_ok ? "true" : "false",
                meta.d3d12_ok ? "true" : "false");
            return 0;
        }

        if (shader_path.empty() || out_path.empty()) {
            throw std::runtime_error("missing --shader or --out-bin");
        }
        auto shader_bytes = read_file_bytes(shader_path);
        const std::string shader_sha256 = payload_sha256(shader_bytes);
        std::string vs_sha256;
        auto t0 = std::chrono::steady_clock::now();
        if (mode == "dx11_compute") {
            run_dx11_compute(adapter.Get(), shader_bytes, out_bytes, gx, gy, gz, sentinel_u32, input_path, cbv_path, out_path);
        } else if (mode == "dx12_compute") {
            run_dx12_compute(adapter.Get(), shader_bytes, out_bytes, gx, gy, gz, sentinel_u32, input_path, cbv_path, out_path);
        } else if (mode == "dx12_mrt4") {
            run_dx12_mrt4(adapter.Get(), shader_bytes, vs_shader_path, vs_sha256, width, height, sentinel_u32, depth_sentinel, cbv_path, out_path);
            out_bytes = width * height * (4 * 16 + 4);
        } else {
            throw std::runtime_error("unknown --mode: " + mode);
        }
        auto t1 = std::chrono::steady_clock::now();
        long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
        std::printf(
            "{\"ok\":true,\"mode\":\"%s\",\"adapter_name\":\"%s\",\"vendor_id\":%u,\"device_id\":%u,"
            "\"adapter_luid\":\"%016llx\",\"driver_version\":\"%s\",\"device_kind\":\"%s\",\"elapsed_ms\":%lld,\"output_bytes\":%u,\"sentinel_u32\":\"0x%08x\",\"shader_sha256\":\"%s\",\"vs_sha256\":\"%s\"}\n",
            json_escape(mode).c_str(),
            json_escape(meta.adapter_name).c_str(),
            meta.vendor_id,
            meta.device_id, meta.adapter_luid,
            json_escape(meta.driver_version).c_str(),
            meta.device_kind.c_str(),
            ms,
            out_bytes,
            sentinel_u32, shader_sha256.c_str(), vs_sha256.c_str());
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"%s\"}\n", json_escape(ex.what()).c_str());
        return 2;
    }
}
