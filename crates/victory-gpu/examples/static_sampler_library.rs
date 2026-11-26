//! Does a pipeline loaded from an `ID3D12PipelineLibrary` bind the static sampler its root signature declares when
//! the loading process made its static samplers in another order than the storing one? (lod-streaming 11-26: on
//! NVIDIA it does not; the title's flashback lens, pixel 5510a9fd27ceb4b1, sampled its clamped curve as if wrap when
//! its pipeline came from the host pipeline library. `crate::sampler_order` is the fix, VICTORY_SAMPLER_ORDER=1.)
//!
//! Two root signatures with one static sampler each, as the translated shaders get them (min/mag linear, mip point, LOD
//! 0..12, heaps directly indexed): W = wrap, C = clamp. The pipeline uses C and samples a two-texel curve [0, 1] at
//! u = saturate(-0.5), u = 1 and u = 0 into a float target: clamp gives (0, 1, 0), wrap (0.5, 0.5, 0.5); the bound
//! sampler heap holds point/wrap samplers only, (0, 0, 0). Each phase in a process of its own; on the RTX card
//! (11-26): store W,C then load C,W gives wrap, load W,C or compile afresh gives clamp; with the states registered
//! first in one order in both processes (the 4th argument sep, all or one) every load gives clamp.
//!
//! usage: static_sampler_library store <dir> [same|reverse] [none|sep|all|one]   made in that order, compiled, stored
//!        static_sampler_library load <dir> [same|reverse] [none|sep|all|one]    made in that order, loaded, drawn
//!        static_sampler_library fresh <dir> [same|reverse] [none|sep|all|one]   made in that order, compiled afresh
//! (same = W then C, reverse = C then W; sep/all/one = W and C registered first by root signatures of their own:
//! one each with pixel visibility, one each with visibility all, or both in one.) The two shaders are compiled at the
//! start with the PC's dxc (VICTORY_PC_DXC, else the one beside the validator, as the crate's tests find it).

use windows::Win32::Foundation::{CloseHandle, RECT};
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::{HSTRING, Interface, PCWSTR};

const PS_SOURCE: &str = include_str!("sampler_library/repro_ps.hlsl");
const VS_SOURCE: &str = include_str!("sampler_library/repro_vs.hlsl");

/// `source` compiled for `profile` by the PC's dxc.
fn compile(source: &str, profile: &str) -> Vec<u8> {
    let dxc = std::env::var_os("VICTORY_PC_DXC")
        .map(std::path::PathBuf::from)
        .or_else(|| victory_shader::emit::validator::Validator::default_path().map(|p| p.with_file_name("dxc.exe")))
        .filter(|p| p.exists())
        .expect("no dxc.exe: set VICTORY_PC_DXC");
    let dir = std::env::temp_dir().join(format!("static_sampler_library_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (hlsl, out) = (dir.join(format!("{profile}.hlsl")), dir.join(format!("{profile}.dxil")));
    std::fs::write(&hlsl, source).unwrap();
    let status = std::process::Command::new(dxc)
        .args(["-nologo", "-T", profile, "-E", "main", "-HV", "2021", "-Fo"])
        .arg(&out)
        .arg(&hlsl)
        .status()
        .unwrap();
    assert!(status.success(), "dxc failed for {profile}");
    let code = std::fs::read(&out).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    code
}

static PS: std::sync::LazyLock<Vec<u8>> = std::sync::LazyLock::new(|| compile(PS_SOURCE, "ps_6_6"));
static VS: std::sync::LazyLock<Vec<u8>> = std::sync::LazyLock::new(|| compile(VS_SOURCE, "vs_6_6"));

/// Root signatures made only to register static samplers, before the order-dependent ones (the fix under test):
/// "sep" one root signature per sampler (s0, pixel), wrap then clamp; "all" the same with visibility all; "one" a
/// single root signature holding both (s0 wrap, s1 clamp). Kept alive to the end.
fn preregister(device: &ID3D12Device, how: &str) -> Vec<ID3D12RootSignature> {
    let mut kept = Vec::new();
    match how {
        "sep" | "all" => {
            for a in [D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP] {
                let mut s = sampler(a);
                if how == "all" {
                    s.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
                }
                kept.push(root_with(device, &[s], 4));
            }
        }
        "one" => {
            let w = sampler(D3D12_TEXTURE_ADDRESS_MODE_WRAP);
            let mut c = sampler(D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
            c.ShaderRegister = 1;
            kept.push(root_with(device, &[w, c], 4));
        }
        _ => {}
    }
    kept
}

fn root_with(device: &ID3D12Device, samplers: &[D3D12_STATIC_SAMPLER_DESC], constants: u32) -> ID3D12RootSignature {
    let params = [D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: 0,
                Num32BitValues: constants,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
    }];
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: 1,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at live arrays.
    unsafe {
        let mut blob = None;
        let mut error = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)).unwrap();
        let blob: windows::Win32::Graphics::Direct3D::ID3DBlob = blob.unwrap();
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes).unwrap()
    }
}

fn sampler(address: D3D12_TEXTURE_ADDRESS_MODE) -> D3D12_STATIC_SAMPLER_DESC {
    D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(0x14),
        AddressU: address,
        AddressV: address,
        AddressW: address,
        MipLODBias: 0.0,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC(1),
        BorderColor: D3D12_STATIC_BORDER_COLOR(0),
        MinLOD: 0.0,
        MaxLOD: 12.0,
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
    }
}

fn root(device: &ID3D12Device, s: D3D12_STATIC_SAMPLER_DESC) -> ID3D12RootSignature {
    let params = [D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: 0,
                Num32BitValues: 12,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
    }];
    let samplers = [s];
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: 1,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 1,
                pStaticSamplers: samplers.as_ptr(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
                    | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at live arrays.
    unsafe {
        let mut blob = None;
        let mut error = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)).unwrap();
        let blob: windows::Win32::Graphics::Direct3D::ID3DBlob = blob.unwrap();
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes).unwrap()
    }
}

fn pso_desc(root: &ID3D12RootSignature) -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
    let mut formats = [DXGI_FORMAT_UNKNOWN; 8];
    formats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
    let write = D3D12_RENDER_TARGET_BLEND_DESC {
        RenderTargetWriteMask: 0xf,
        ..Default::default()
    };
    D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // SAFETY: a borrowed pointer the description never releases.
        pRootSignature: unsafe { std::mem::transmute_copy(root) },
        VS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: VS.as_ptr().cast(),
            BytecodeLength: VS.len(),
        },
        PS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: PS.as_ptr().cast(),
            BytecodeLength: PS.len(),
        },
        BlendState: D3D12_BLEND_DESC {
            RenderTarget: [write; 8],
            ..Default::default()
        },
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: true.into(),
            ..Default::default()
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        RTVFormats: formats,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    }
}

fn committed(device: &ID3D12Device, heap: D3D12_HEAP_TYPE, desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: valid descriptions.
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut out).unwrap() };
    out.unwrap()
}

fn buffer(size: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    }
}

fn transition(r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer the barrier never releases.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Draws once with `pso` under `root`; the four floats the target got.
fn draw(device: &ID3D12Device, root: &ID3D12RootSignature, pso: &ID3D12PipelineState) -> [f32; 4] {
    // SAFETY: plain object creation and recording on objects alive to the end of the function.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .unwrap();
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        // The curve: two texels, 0 and 255.
        let curve = committed(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D,
                Width: 2,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let upload = committed(device, D3D12_HEAP_TYPE_UPLOAD, &buffer(256), D3D12_RESOURCE_STATE_GENERIC_READ);
        let mut at = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut at)).unwrap();
        *(at as *mut [u8; 2]) = [0, 255];
        upload.Unmap(0, None);
        let target = committed(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 1,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let readback = committed(device, D3D12_HEAP_TYPE_READBACK, &buffer(256), D3D12_RESOURCE_STATE_COPY_DEST);
        let views: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 4,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .unwrap();
        let samplers: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                NumDescriptors: 16,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .unwrap();
        let rtvs: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .unwrap();
        device.CreateShaderResourceView(
            &curve,
            Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE1D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture1D: D3D12_TEX1D_SRV { MostDetailedMip: 0, MipLevels: 1, ResourceMinLODClamp: 0.0 },
                },
            }),
            views.GetCPUDescriptorHandleForHeapStart(),
        );
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as usize;
        for i in 0..16 {
            let mut h = samplers.GetCPUDescriptorHandleForHeapStart();
            h.ptr += i * step;
            device.CreateSampler(
                &D3D12_SAMPLER_DESC {
                    Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                    MaxAnisotropy: 1,
                    ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
                    MaxLOD: 12.0,
                    ..Default::default()
                },
                h,
            );
        }
        let rtv = rtvs.GetCPUDescriptorHandleForHeapStart();
        device.CreateRenderTargetView(&target, None, rtv);
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&curve),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&upload),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8_UNORM, Width: 2, Height: 1, Depth: 1, RowPitch: 256 },
                },
            },
        };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        list.ResourceBarrier(&[transition(&curve, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)]);
        list.SetDescriptorHeaps(&[Some(views.clone()), Some(samplers.clone())]);
        list.SetGraphicsRootSignature(root);
        list.SetPipelineState(pso);
        let mut ud = [0u32; 12];
        ud[0] = (-0.5f32).to_bits();
        ud[8] = 0;
        list.SetGraphicsRoot32BitConstants(0, 12, ud.as_ptr().cast(), 0);
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.RSSetViewports(&[D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: 1.0, Height: 1.0, MinDepth: 0.0, MaxDepth: 1.0 }]);
        list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: 1, bottom: 1 }]);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.DrawInstanced(3, 1, 0, 0);
        list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&readback),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        Width: 1,
                        Height: 1,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&target),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        let event = CreateEventW(None, false, false, None).unwrap();
        fence.SetEventOnCompletion(1, event).unwrap();
        WaitForSingleObject(event, INFINITE);
        let _ = CloseHandle(event);
        let mut at = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut at)).unwrap();
        let v = *(at as *const [f32; 4]);
        readback.Unmap(0, None);
        v
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (phase, dir, order) = (args[1].as_str(), std::path::PathBuf::from(&args[2]), args.get(3).map_or("same", |s| s.as_str()));
    let pre = args.get(4).map_or("none", |s| s.as_str());
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: plain device creation on the default adapter.
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap() };
    let device = device.unwrap();
    let _kept = preregister(&device, pre);
    let order = &format!("{order}, preregistered {pre}");
    let (w, c) = if order.starts_with("reverse") {
        let c = root(&device, sampler(D3D12_TEXTURE_ADDRESS_MODE_CLAMP));
        let w = root(&device, sampler(D3D12_TEXTURE_ADDRESS_MODE_WRAP));
        (w, c)
    } else {
        let w = root(&device, sampler(D3D12_TEXTURE_ADDRESS_MODE_WRAP));
        let c = root(&device, sampler(D3D12_TEXTURE_ADDRESS_MODE_CLAMP));
        (w, c)
    };
    let name = HSTRING::from("lens-like clamp pipeline");
    let desc = pso_desc(&c);
    let d1: ID3D12Device1 = device.cast().unwrap();
    match phase {
        "store" => {
            // SAFETY: an empty library; a live pipeline.
            unsafe {
                let pso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc).unwrap();
                println!("store ({order}): compiled, drawn: {:?}", draw(&device, &c, &pso));
                let library: ID3D12PipelineLibrary = d1.CreatePipelineLibrary(&[]).unwrap();
                library.StorePipeline(PCWSTR(name.as_ptr()), &pso).unwrap();
                let size = library.GetSerializedSize();
                let mut bytes = vec![0u8; size];
                library.Serialize(&mut bytes).unwrap();
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(dir.join("lib.bin"), &bytes).unwrap();
                println!("stored {size} bytes");
            }
        }
        "load" => {
            let bytes = std::fs::read(dir.join("lib.bin")).unwrap();
            // SAFETY: the bytes outlive the library.
            unsafe {
                let library: ID3D12PipelineLibrary = d1.CreatePipelineLibrary(&bytes).unwrap();
                let pso: ID3D12PipelineState = library.LoadGraphicsPipeline(PCWSTR(name.as_ptr()), &desc).unwrap();
                println!("load ({order}): from the library, drawn: {:?}", draw(&device, &c, &pso));
            }
        }
        "fresh" => {
            // SAFETY: a valid description.
            let pso: ID3D12PipelineState = unsafe { device.CreateGraphicsPipelineState(&desc).unwrap() };
            println!("fresh ({order}): compiled, drawn: {:?}", draw(&device, &c, &pso));
        }
        _ => panic!("store | load | fresh"),
    }
    let _ = w;
}
