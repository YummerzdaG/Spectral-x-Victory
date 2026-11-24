//! DLSS on the host GPU, without a title: NGX init, the parameter layout
//! check, a 1280x720 -> 1920x1080 feature, one evaluation of a flat colour,
//! and the output read back.
//!
//! Needs an NVIDIA RTX GPU and a DLSS DLL you have:
//! `VICTORY_DLSS_DLL=<path to nvngx_dlss.dll> cargo test -p victory-gpu --test dlss -- --ignored`
#![cfg(windows)]

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

use victory_gpu::dlss::{Create, Evaluate, Ngx, flags_from_fsr};

fn texture(
    device: &ID3D12Device,
    (w, h): (u32, u32),
    format: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
    clear: Option<D3D12_CLEAR_VALUE>,
) -> ID3D12Resource {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(w),
        Height: h,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: flags,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: valid descriptions; `out` receives the resource.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                clear.as_ref().map(|c| c as *const _),
                &mut out,
            )
            .unwrap();
    }
    out.unwrap()
}

fn barrier(r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: borrowed for the barrier only.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

#[test]
#[ignore = "needs an NVIDIA RTX GPU and VICTORY_DLSS_DLL"]
fn dlss_upscales_a_flat_colour() {
    let dll = std::env::var_os("VICTORY_DLSS_DLL").map(std::path::PathBuf::from);
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: default adapter; `device` receives it.
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap() };
    let device = device.unwrap();
    let data = std::env::temp_dir().join("victory-ngx-test");
    let ngx = Ngx::new(&device, dll.as_deref(), &data).expect("NGX");

    // SAFETY: plain object creation and recording on our own device.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .unwrap();
        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .unwrap();

        let (render, output) = ((1280, 720), (1920, 1080));
        let rgba16 = DXGI_FORMAT_R16G16B16A16_FLOAT;
        let colour = [0.25f32, 0.5, 0.75, 1.0];
        let clear = D3D12_CLEAR_VALUE {
            Format: rgba16,
            Anonymous: D3D12_CLEAR_VALUE_0 { Color: colour },
        };
        let color = texture(&device, render, rgba16, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, Some(clear));
        let depth = texture(&device, render, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, None);
        let motion = texture(&device, render, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, None);
        let out = texture(&device, output, rgba16, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None);

        let rtv_heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                ..Default::default()
            })
            .unwrap();
        let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
        device.CreateRenderTargetView(&color, None, rtv);
        list.ClearRenderTargetView(rtv, &colour, None);
        list.ResourceBarrier(&[barrier(&color, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);

        // The title's FSR flags: HDR, inverted depth, auto exposure.
        let create = Create { render, output, flags: flags_from_fsr(0x29) };
        let feature = ngx.create(&list, &create).expect("create");
        for frame in 0..4 {
            let e = Evaluate {
                color: &color,
                depth: &depth,
                motion_vectors: &motion,
                exposure: None,
                reactive: None,
                output: &out,
                jitter: [0.0, 0.0],
                mv_scale: [1.0, 1.0],
                render,
                reset: frame == 0,
                frame_ms: 16.7,
                pre_exposure: 1.0,
            };
            ngx.evaluate(&list, &feature, &e).expect("evaluate");
        }

        // Read the output back.
        let row = (output.0 * 8).div_ceil(256) * 256;
        let size = u64::from(row) * u64::from(output.1);
        let mut readback: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_READBACK,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: size,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )
            .unwrap();
        let readback = readback.unwrap();
        list.ResourceBarrier(&[barrier(&out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&readback),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: rgba16,
                        Width: output.0,
                        Height: output.1,
                        Depth: 1,
                        RowPitch: row,
                    },
                },
            },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&out),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let event = CreateEventW(None, false, false, None).unwrap();
        queue.Signal(&fence, 1).unwrap();
        fence.SetEventOnCompletion(1, event).unwrap();
        WaitForSingleObject(event, INFINITE);
        device.GetDeviceRemovedReason().expect("device alive after DLSS");

        let mut p = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut p)).unwrap();
        let px = |x: u32, y: u32| {
            let at = p.cast::<u8>().add((y * row + x * 8) as usize).cast::<u16>();
            (0..4).map(|c| f16(at.add(c).read())).collect::<Vec<_>>()
        };
        let centre = px(960, 540);
        let corner = px(10, 10);
        readback.Unmap(0, None);
        ngx.release(feature);
        eprintln!("DLSS output centre {centre:?} corner {corner:?} (input {colour:?})");
        for (got, want) in centre.iter().zip(&colour[..3]) {
            assert!((got - want).abs() < 0.05, "centre {centre:?} vs {colour:?}");
        }
    }
}

/// IEEE half to f32.
fn f16(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((h >> 10) & 0x1f);
    let m = f32::from(h & 0x3ff);
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => f32::NAN,
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}
