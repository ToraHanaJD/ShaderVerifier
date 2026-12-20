#pragma once
#include <d3d12.h>
#include <wrl/client.h>
#include <cstdint>
#include <stdexcept>
#include <string>

struct Dx12FenceWaiter {
    Microsoft::WRL::ComPtr<ID3D12Fence> fence;
    HANDLE event_handle = nullptr;
    uint64_t next_value = 1;

    explicit Dx12FenceWaiter(ID3D12Device* dev) {
        HRESULT hr = dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
        if (FAILED(hr)) {
            throw std::runtime_error("CreateFence failed");
        }
        event_handle = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!event_handle) {
            throw std::runtime_error("CreateEventW failed");
        }
    }

    ~Dx12FenceWaiter() {
        if (event_handle) {
            CloseHandle(event_handle);
            event_handle = nullptr;
        }
    }

    Dx12FenceWaiter(const Dx12FenceWaiter&) = delete;
    Dx12FenceWaiter& operator=(const Dx12FenceWaiter&) = delete;

    void wait(ID3D12CommandQueue* queue, DWORD timeout_ms = 15000) {
        const uint64_t v = next_value++;
        HRESULT hr = queue->Signal(fence.Get(), v);
        if (FAILED(hr)) {
            throw std::runtime_error("CommandQueue::Signal failed");
        }
        if (fence->GetCompletedValue() < v) {
            hr = fence->SetEventOnCompletion(v, event_handle);
            if (FAILED(hr)) {
                throw std::runtime_error("Fence::SetEventOnCompletion failed");
            }
            DWORD wr = WaitForSingleObject(event_handle, timeout_ms);
            if (wr != WAIT_OBJECT_0) {
                throw std::runtime_error("GPU fence wait timed out or failed");
            }
        }
    }
};
