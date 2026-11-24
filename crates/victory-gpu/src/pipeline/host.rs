//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`victory_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::ffi::{CStr, CString};
use std::sync::Arc;

use victory_shader::emit::{
    HostShader, ROOT_CBV_SPACE, SAMPLER_SPACE, STRIDE_SPACE, USER_DATA_SPACE,
};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::{Shader, Translated};
use crate::host::host;

/// Depth-stencil description including depth bounds testing and bounds range.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(non_snake_case)]
pub struct DepthStencilDesc {
    pub DepthEnable: windows::core::BOOL,
    pub DepthWriteMask: D3D12_DEPTH_WRITE_MASK,
    pub DepthFunc: D3D12_COMPARISON_FUNC,
    pub StencilEnable: windows::core::BOOL,
    pub StencilReadMask: u8,
    pub StencilWriteMask: u8,
    pub FrontFace: D3D12_DEPTH_STENCILOP_DESC,
    pub BackFace: D3D12_DEPTH_STENCILOP_DESC,
    pub DepthBoundsTestEnable: windows::core::BOOL,
    pub DepthBoundsMin: f32,
    pub DepthBoundsMax: f32,
}

impl Default for DepthStencilDesc {
    fn default() -> Self {
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        Self {
            DepthEnable: true.into(),
            DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
            DepthFunc: D3D12_COMPARISON_FUNC_LESS,
            StencilEnable: false.into(),
            StencilReadMask: 0xff,
            StencilWriteMask: 0xff,
            FrontFace: keep,
            BackFace: keep,
            DepthBoundsTestEnable: false.into(),
            DepthBoundsMin: 0.0,
            DepthBoundsMax: 1.0,
        }
    }
}

impl DepthStencilDesc {
    pub fn to_d3d12_desc(&self) -> D3D12_DEPTH_STENCIL_DESC {
        D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: self.DepthEnable,
            DepthWriteMask: self.DepthWriteMask,
            DepthFunc: self.DepthFunc,
            StencilEnable: self.StencilEnable,
            StencilReadMask: self.StencilReadMask,
            StencilWriteMask: self.StencilWriteMask,
            FrontFace: self.FrontFace,
            BackFace: self.BackFace,
        }
    }

    pub fn to_d3d12_desc1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: self.DepthEnable,
            DepthWriteMask: self.DepthWriteMask,
            DepthFunc: self.DepthFunc,
            StencilEnable: self.StencilEnable,
            StencilReadMask: self.StencilReadMask,
            StencilWriteMask: self.StencilWriteMask,
            FrontFace: self.FrontFace,
            BackFace: self.BackFace,
            DepthBoundsTestEnable: self.DepthBoundsTestEnable,
        }
    }
}

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    pub(crate) depth: D3D12_DEPTH_STENCIL_DESC,
    pub(crate) depth_bounds_enable: bool,
    pub(crate) depth_bounds_min: f32,
    pub(crate) depth_bounds_max: f32,
    /// Input elements, their names pointing into `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds_enable: false,
            depth_bounds_min: 0.0,
            depth_bounds_max: 1.0,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

/// Integer render target formats: D3D12 cannot blend into them.
fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// The title's blend state as the host takes it: blending off on integer
/// render targets. The console ignores blending there, and titles leave it
/// on (the world sets it on an `R8_UINT` target), but D3D12 does not allow
/// it: vkd3d-proton refuses such a pipeline with `E_INVALIDARG` ("using
/// integer format is not supported"), and its draws are lost. With one
/// description for every target, each target gets its own copy so the
/// others keep theirs.
fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let blends = |i: usize| {
        blend.RenderTarget[if per_target { i } else { 0 }]
            .BlendEnable
            .as_bool()
    };
    if !(0..count).any(|i| integer_format(targets.RTFormats[i]) && blends(i)) {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.IndependentBlendEnable = true.into();
        host.RenderTarget = [blend.RenderTarget[0]; 8];
    }
    for i in 0..count {
        if integer_format(targets.RTFormats[i]) {
            host.RenderTarget[i].BlendEnable = false.into();
        }
    }
    host
}

impl GraphicsState {
    #[allow(dead_code)]
    pub(crate) fn set_depth_bounds(&mut self, min: f32, max: f32) {
        self.depth_bounds_min = min;
        self.depth_bounds_max = max;
        self.depth_bounds_enable = true;
    }

    #[allow(dead_code)]
    pub(crate) fn depth_bounds(&self) -> (bool, f32, f32) {
        (self.depth_bounds_enable, self.depth_bounds_min, self.depth_bounds_max)
    }

    #[allow(dead_code)]
    pub(crate) fn depth_desc(&self) -> DepthStencilDesc {
        DepthStencilDesc {
            DepthEnable: self.depth.DepthEnable,
            DepthWriteMask: self.depth.DepthWriteMask,
            DepthFunc: self.depth.DepthFunc,
            StencilEnable: self.depth.StencilEnable,
            StencilReadMask: self.depth.StencilReadMask,
            StencilWriteMask: self.depth.StencilWriteMask,
            FrontFace: self.depth.FrontFace,
            BackFace: self.depth.BackFace,
            DepthBoundsTestEnable: self.depth_bounds_enable.into(),
            DepthBoundsMin: self.depth_bounds_min,
            DepthBoundsMax: self.depth_bounds_max,
        }
    }

    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers).
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds_enable = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                    self.depth_bounds_enable = d.DepthBoundsTestEnable.as_bool();
                    let min = data.add(52).cast::<f32>().read_unaligned();
                    let max = data.add(56).cast::<f32>().read_unaligned();
                    if min.is_finite() && max.is_finite() && (min != 0.0 || max != 0.0) {
                        self.depth_bounds_min = min;
                        self.depth_bounds_max = max;
                    } else {
                        self.depth_bounds_min = 0.0;
                        self.depth_bounds_max = 1.0;
                    }
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(f.0 as u32) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => {}
            }
        }
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// the library and of the key a title pipeline is started early by.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex,
                    e.Format.0,
                    e.InputSlot,
                    e.AlignedByteOffset,
                    e.InputSlotClass.0,
                    e.InstanceDataStepRate
                )
            })
            .collect();
        format!(
            "{:?} {} {:?} {:?} {inputs:?} {} {} {:?} {} {:?} {} {} {}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples,
            self.depth_bounds_enable,
            self.depth_bounds_min,
            self.depth_bounds_max,
        )
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                // An appended element starts at the next multiple of
                // min(4, its size) after the previous one, where D3D12 (and
                // vkd3d) place it; the host pipeline gets the title's
                // descriptions, so the offsets read here must match.
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                        .checked_next_multiple_of(bytes.clamp(1, 4))
                        .unwrap_or(u32::MAX)
                } else {
                    e.AlignedByteOffset
                };
                next[slot] = offset.saturating_add(bytes);
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// How a stage's user data (`b0, space 0`) is bound in the host root signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UserDataBind {
    Constants { param: u32, dwords: u32 },
    Cbv { param: u32, dwords: u32 },
}

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// How its user data is bound, if the shader reads any.
    pub(crate) user_data: Option<UserDataBind>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root parameter of the runtime stride table (`t0`, [`STRIDE_SPACE`]).
    pub(crate) stride_table: Option<u32>,
    /// Root parameters of the BVH window (`t0`, the range table, and the
    /// next one `t1`, the acceleration-structure address table, in
    /// `BVH_WINDOW_SPACE`).
    pub(crate) bvh_window: Option<u32>,
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        self.shader
            .translated()
            .expect("host pipelines are made from translated shaders")
    }
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// Index buffer strip-cut value for graphics pipelines.
    pub(crate) strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: String,
    pub(crate) depth_bounds: Option<(f32, f32)>,
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "no host pipeline: {reason} (logged once)");
    }
    None
}

impl HostPipeline {
    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<HostPipeline> {
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL)));
            stages
        };
        // Ray-tracing programs that read BVHs at addresses they compute
        // need the BVH window (PORTPort/DESIGN_raytracing.md, stage 2):
        // dropped when it is off.
        if !crate::bvh_window::enabled()
            && stages
                .iter()
                .any(|(sh, _)| sh.translated().is_some_and(|t| t.host.bvh_window))
        {
            return refuse("a BVH window (VICTORY_BVH_WINDOW=0)", shaders);
        }
        if mesh.is_some() && !host()?.mesh_shaders() {
            return refuse(
                "the host GPU has no mesh shaders (or no shader model 6.6)",
                shaders,
            );
        }
        for (s, _) in &stages {
            s.translated()?;
        }
        let host = host()?;
        let linked = match stages.as_slice() {
            [(ms, _), (ps, _)] if mesh.is_some() => linked(ms, ps, host.target()),
            _ => None,
        };

        // The root signature the translated shaders' bindings define.
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
        let mut samplers = Vec::new();
        let mut bound = Vec::new();
        for &(shader, visibility) in &stages {
            let t = &shader.translated()?.host;
            let mut stage = Stage {
                shader: shader.clone(),
                user_data: None,
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                stride_table: None,
                bvh_window: None,
            };
            let dwords = t.user_data_dwords();
            if dwords > 0 {
                stage.user_data = Some(UserDataBind::Constants {
                    param: params.len() as u32,
                    dwords,
                });
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: 0,
                            RegisterSpace: USER_DATA_SPACE,
                            Num32BitValues: dwords,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            for (slots, kind, out) in [
                (
                    &t.root_cbvs,
                    D3D12_ROOT_PARAMETER_TYPE_CBV,
                    &mut stage.root_cbvs,
                ),
                (
                    &t.root_srvs,
                    D3D12_ROOT_PARAMETER_TYPE_SRV,
                    &mut stage.root_srvs,
                ),
            ] {
                for &slot in slots {
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: u32::from(slot),
                                RegisterSpace: ROOT_CBV_SPACE,
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                }
            }
            if t.stride_table {
                stage.stride_table = Some(params.len() as u32);
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: 0,
                            RegisterSpace: STRIDE_SPACE,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            if t.bvh_window {
                stage.bvh_window = Some(params.len() as u32);
                for register in 0..2 {
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: register,
                                RegisterSpace: victory_shader::emit::BVH_WINDOW_SPACE,
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                }
            }
            for (n, s) in t.static_samplers.iter().enumerate() {
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(s.filter as i32),
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                    MipLODBias: s.mip_lod_bias,
                    MaxAnisotropy: s.max_anisotropy,
                    ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                    MinLOD: s.min_lod,
                    MaxLOD: s.max_lod,
                    ShaderRegister: n as u32,
                    RegisterSpace: SAMPLER_SPACE,
                    ShaderVisibility: visibility,
                });
            }
            bound.push(stage);
        }
        fit_root_signature(&mut params, &mut bound);
        let (root, root_blob) =
            match root_signature(&host.device, &params, &samplers, compute.is_some()) {
                Ok(root) => root,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host root signature refused");
                    return None;
                }
            };
        for (s, _) in &stages {
            if crate::breadcrumb::enabled() {
                crate::breadcrumb::note_stage(&s.container, &format!("{shaders:?}"));
            }
        }
        let code = |i: usize| {
            let linked = linked.as_ref().map(|(ms, ps)| if i == 0 { ms } else { ps });
            stages
                .get(i)
                .and_then(|(s, _)| s.translated())
                .map(|t| linked.unwrap_or(&t.host))
                .map_or(D3D12_SHADER_BYTECODE::default(), |h| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: h.dxil.as_ptr().cast(),
                    BytecodeLength: h.dxil.len(),
                })
        };
        if compute.is_some() {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: code(0),
                ..Default::default()
            };
            let name = super::library::name("compute", &root_blob, &[&code_bytes(&code(0))], "");
            let made = super::library::pipeline(
                &name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadComputePipeline(name, &desc) },
                // SAFETY: as above.
                || unsafe { host.device.CreateComputePipelineState(&desc) },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::info!(?shaders, "host pipeline");
            crate::host::name(&pso, || format!("{shaders:?}"));
            return Some(HostPipeline {
                compute: true,
                mesh: false,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
                depth_bounds: None,
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let state = g.describe();
        if mesh.is_some() {
            let name = super::library::name(
                "mesh",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1))],
                &state,
            );
            let pso = match mesh_pipeline(&host.device, &root, code(0), code(1), g, &name) {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::info!(?shaders, "host mesh pipeline");
            crate::host::name(&pso, || format!("{shaders:?}"));
            return Some(HostPipeline {
                compute: false,
                mesh: true,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
                depth_bounds: g.depth_bounds_enable.then_some((g.depth_bounds_min, g.depth_bounds_max)),
            });
        }

        let name = super::library::name(
            "graphics",
            &root_blob,
            &[&code_bytes(&code(0)), &code_bytes(&code(1))],
            &state,
        );
        if g.depth_bounds_enable {
            let pso = match graphics_stream_pipeline(&host.device, &root, code(0), code(1), g, &name) {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host stream pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::info!(?shaders, "host stream pipeline");
            crate::host::name(&pso, || format!("{shaders:?}"));
            return Some(HostPipeline {
                compute: false,
                mesh: false,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: g.slots(),
                inputs: g.elements(),
                strip_cut: g.strip_cut,
                depth_bounds: Some((g.depth_bounds_min, g.depth_bounds_max)),
            });
        }
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            BlendState: host_blend(&g.blend, &g.targets),
            SampleMask: g.sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: g.inputs.as_ptr(),
                NumElements: g.inputs.len() as u32,
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        let made = super::library::pipeline(
            &name,
            // SAFETY: the description points at live data.
            |library, name| unsafe { library.LoadGraphicsPipeline(name, &desc) },
            // SAFETY: as above.
            || unsafe { host.device.CreateGraphicsPipelineState(&desc) },
        );
        let pso = match made {
            Ok(pso) => pso,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline refused");
                host.log_messages();
                return None;
            }
        };
        tracing::info!(?shaders, "host pipeline");
        crate::host::name(&pso, || format!("{shaders:?}"));
        tracing::debug!(
            ?shaders,
            depth = ?g.depth,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host graphics state"
        );
        Some(HostPipeline {
            compute: false,
            mesh: false,
            pso,
            root,
            stages: bound,
            name: format!("{shaders:?}"),
            slots: g.slots(),
            inputs: g.elements(),
            strip_cut: g.strip_cut,
            depth_bounds: None,
        })
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout or topology).
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    /// A stream subobject: its type, then its description, pointer-aligned.
    #[repr(C, align(8))]
    struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct Stream1 {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    let device = device.cast::<ID3D12Device2>()?;
    if g.depth_bounds_enable {
        let depth1 = D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: g.depth.DepthEnable,
            DepthWriteMask: g.depth.DepthWriteMask,
            DepthFunc: g.depth.DepthFunc,
            StencilEnable: g.depth.StencilEnable,
            StencilReadMask: g.depth.StencilReadMask,
            StencilWriteMask: g.depth.StencilWriteMask,
            FrontFace: g.depth.FrontFace,
            BackFace: g.depth.BackFace,
            DepthBoundsTestEnable: true.into(),
        };
        let mut stream = Stream1 {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, g.blend),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, g.sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth1),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
        };
        let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
            SizeInBytes: size_of::<Stream1>(),
            pPipelineStateSubobjectStream: (&raw mut stream).cast(),
        };
        return super::library::pipeline(
            name,
            // SAFETY: the stream holds whole subobjects pointing at live data.
            |library, name| unsafe { library.LoadPipeline(name, &desc) },
            // SAFETY: as above.
            || unsafe { device.CreatePipelineState(&desc) },
        );
    }
    let mut stream = Stream {
        root: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
            root.as_raw(),
        ),
        ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
        mask: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK,
            g.sample_mask,
        ),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth),
        targets: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            g.targets,
        ),
        dsv: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
            g.depth_format,
        ),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
    };
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<Stream>(),
        pPipelineStateSubobjectStream: (&raw mut stream).cast(),
    };
    super::library::pipeline(
        name,
        // SAFETY: the stream holds whole subobjects pointing at live data.
        |library, name| unsafe { library.LoadPipeline(name, &desc) },
        // SAFETY: as above.
        || unsafe { device.CreatePipelineState(&desc) },
    )
}

/// A graphics pipeline from the title's graphics state created as a stream
/// to preserve extended pipeline state features such as depth bounds test.
fn graphics_stream_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    vs: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C, align(8))]
    struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);
    #[repr(C)]
    struct GraphicsStream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input_layout: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    let depth1 = D3D12_DEPTH_STENCIL_DESC1 {
        DepthEnable: g.depth.DepthEnable,
        DepthWriteMask: g.depth.DepthWriteMask,
        DepthFunc: g.depth.DepthFunc,
        StencilEnable: g.depth.StencilEnable,
        StencilReadMask: g.depth.StencilReadMask,
        StencilWriteMask: g.depth.StencilWriteMask,
        FrontFace: g.depth.FrontFace,
        BackFace: g.depth.BackFace,
        DepthBoundsTestEnable: true.into(),
    };
    let topology = match g.topology.0 {
        RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        _ => g.topology,
    };
    let mut stream = GraphicsStream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, vs),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, g.blend),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, g.sample_mask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth1),
        input_layout: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT,
            D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: g.inputs.as_ptr(),
                NumElements: g.inputs.len() as u32,
            },
        ),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, g.strip_cut),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, topology),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
    };
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<GraphicsStream>(),
        pPipelineStateSubobjectStream: (&raw mut stream).cast(),
    };
    let device = device.cast::<ID3D12Device2>()?;
    super::library::pipeline(
        name,
        // SAFETY: the stream holds whole subobjects pointing at live data.
        |library, name| unsafe { library.LoadPipeline(name, &desc) },
        // SAFETY: as above.
        || unsafe { device.CreatePipelineState(&desc) },
    )
}

/// The bytes of shader code (none for an absent stage).
/// A mesh program whose outputs pass D3D12's 32 KiB (the validator refuses
/// it; drivers may take it and misbehave) and its pixel program, re-emitted
/// for each other without the values the pixel program never reads
/// ([`victory_shader::emit::translate_linked`]). `None` when the mesh
/// program fits, or the pair cannot be linked with the bindings the root
/// signature is made from.
fn linked(
    ms: &Arc<Shader>,
    ps: &Arc<Shader>,
    target: victory_shader::emit::Target,
) -> Option<(HostShader, HostShader)> {
    let (m, p) = (&ms.translated()?.host, &ps.translated()?.host);
    let same = |a: &HostShader, b: &HostShader| {
        a.user_data == b.user_data
            && a.samplers == b.samplers
            && a.root_cbvs == b.root_cbvs
            && a.root_srvs == b.root_srvs
            && a.stride_table == b.stride_table
    };
    match victory_shader::emit::translate_linked(&ms.container, &ps.container, target, &p.dxil) {
        Ok(None) => None,
        Ok(Some((lm, lp))) if same(&lm, m) && same(&lp, p) => {
            tracing::info!(shaders = ?[ms, ps], "mesh outputs past 32 KiB: linked to the pixel shader");
            Some((lm, lp))
        }
        Ok(Some(_)) => {
            tracing::warn!(shaders = ?[ms, ps], "mesh outputs past 32 KiB: linked shaders bind differently, kept as they are");
            None
        }
        Err(e) => {
            tracing::warn!(shaders = ?[ms, ps], error = %e, "mesh outputs past 32 KiB: not linked");
            None
        }
    }
}

fn code_bytes(code: &D3D12_SHADER_BYTECODE) -> Vec<u8> {
    if code.pShaderBytecode.is_null() {
        return Vec::new();
    }
    // SAFETY: a translation's own bytes, alive while its shader is.
    unsafe { std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength) }
        .to_vec()
}

/// Maximum root-signature cost in 32-bit DWORDs allowed by D3D12.
const D3D12_MAX_ROOT_COST: u32 = 64;

fn root_param_cost(p: &D3D12_ROOT_PARAMETER1) -> u32 {
    match p.ParameterType {
        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
            // SAFETY: `ParameterType` selects the `Constants` union field.
            unsafe { p.Anonymous.Constants.Num32BitValues }
        }
        D3D12_ROOT_PARAMETER_TYPE_CBV
        | D3D12_ROOT_PARAMETER_TYPE_SRV
        | D3D12_ROOT_PARAMETER_TYPE_UAV => 2,
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => 1,
        _ => 0,
    }
}

pub(crate) fn root_signature_cost(params: &[D3D12_ROOT_PARAMETER1]) -> u32 {
    params.iter().map(root_param_cost).sum()
}

/// Fits `params` within D3D12's 64-DWORD root signature limit, updating
/// `stages`' bindings and parameter indices to match.
pub(crate) fn fit_root_signature(params: &mut Vec<D3D12_ROOT_PARAMETER1>, stages: &mut [Stage]) {
    // Phase 1: spill the largest root-constant user-data block (> 2 dwords)
    // to a root CBV (cost 2 dwords) until the signature fits.
    while root_signature_cost(params) > D3D12_MAX_ROOT_COST {
        let best = stages
            .iter()
            .enumerate()
            .filter_map(|(i, s)| match s.user_data {
                Some(UserDataBind::Constants { dwords, .. }) if dwords > 2 => Some((i, dwords)),
                _ => None,
            })
            .max_by_key(|&(i, dwords)| (dwords, std::cmp::Reverse(i)));
        let Some((si, _)) = best else {
            break;
        };
        let Some(UserDataBind::Constants { param, dwords }) = stages[si].user_data else {
            unreachable!();
        };
        let visibility = params[param as usize].ShaderVisibility;
        params[param as usize] = D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 0,
                    RegisterSpace: USER_DATA_SPACE,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC,
                },
            },
            ShaderVisibility: visibility,
        };
        stages[si].user_data = Some(UserDataBind::Cbv { param, dwords });
    }

    // Phase 2: if still over 64 DWORDs, deduplicate identical CBV/SRV/UAV
    // root descriptors across stages (excluding per-stage user-data CBVs at
    // `b0, space USER_DATA_SPACE`, descriptor tables, and 32-bit constants),
    // upgrading the kept parameter's visibility to ALL and remapping indices.
    if root_signature_cost(params) > D3D12_MAX_ROOT_COST {
        let mut new_params: Vec<D3D12_ROOT_PARAMETER1> = Vec::with_capacity(params.len());
        let mut seen: std::collections::HashMap<(i32, u32, u32), u32> =
            std::collections::HashMap::new();
        let mut remap: Vec<u32> = Vec::with_capacity(params.len());
        for &p in params.iter() {
            let dedup_key = match p.ParameterType {
                D3D12_ROOT_PARAMETER_TYPE_CBV
                | D3D12_ROOT_PARAMETER_TYPE_SRV
                | D3D12_ROOT_PARAMETER_TYPE_UAV => {
                    // SAFETY: `ParameterType` selects the `Descriptor` union field.
                    let d = unsafe { p.Anonymous.Descriptor };
                    let is_user_data = p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_CBV
                        && d.ShaderRegister == 0
                        && d.RegisterSpace == USER_DATA_SPACE;
                    (!is_user_data).then_some((
                        p.ParameterType.0,
                        d.ShaderRegister,
                        d.RegisterSpace,
                    ))
                }
                _ => None,
            };
            if let Some(key) = dedup_key {
                if let Some(&kept) = seen.get(&key) {
                    new_params[kept as usize].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
                    remap.push(kept);
                    continue;
                }
                let idx = new_params.len() as u32;
                seen.insert(key, idx);
                new_params.push(p);
                remap.push(idx);
            } else {
                let idx = new_params.len() as u32;
                new_params.push(p);
                remap.push(idx);
            }
        }
        *params = new_params;
        for stage in stages.iter_mut() {
            if let Some(UserDataBind::Constants { param, .. } | UserDataBind::Cbv { param, .. }) =
                &mut stage.user_data
            {
                *param = remap[*param as usize];
            }
            for (_, param) in &mut stage.root_cbvs {
                *param = remap[*param as usize];
            }
            for (_, param) in &mut stage.root_srvs {
                *param = remap[*param as usize];
            }
        }
    }
}

pub(crate) fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<(ID3D12RootSignature, Vec<u8>)> {
    let input = if compute {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: input
                    | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("root signature: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        Ok((device.CreateRootSignature(0, bytes)?, bytes.to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn element(format: DXGI_FORMAT, offset: u32) -> D3D12_INPUT_ELEMENT_DESC {
        D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(c"TEXCOORD".as_ptr().cast()),
            SemanticIndex: 0,
            Format: format,
            InputSlot: 0,
            AlignedByteOffset: offset,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        }
    }

    fn offsets(inputs: &[D3D12_INPUT_ELEMENT_DESC]) -> Vec<u32> {
        let state = GraphicsState {
            inputs: inputs.to_vec(),
            ..GraphicsState::default()
        };
        state.elements().iter().map(|e| e.offset).collect()
    }

    /// An appended element after one of 1 or 2 bytes started right after
    /// it; D3D12 aligns it to min(4, its size), so the rectangle expansion
    /// read its vertices from the wrong bytes.
    #[test]
    fn appended_elements_are_aligned() {
        const APPEND: u32 = D3D12_APPEND_ALIGNED_ELEMENT;
        // RG8 (2 bytes) then RG32 float: 4, not 2.
        let a = [
            element(DXGI_FORMAT_R8G8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&a), [0, 4]);
        // R8 then R16 float: 2, not 1; then R8 packs right after it.
        let b = [
            element(DXGI_FORMAT_R8_UNORM, 0),
            element(DXGI_FORMAT_R16_FLOAT, APPEND),
            element(DXGI_FORMAT_R8_UNORM, APPEND),
        ];
        assert_eq!(offsets(&b), [0, 2, 4]);
        // Already aligned layouts are unchanged.
        let c = [
            element(DXGI_FORMAT_R8G8B8A8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
            element(DXGI_FORMAT_R32G32B32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&c), [0, 4, 12]);
    }

    /// An explicit offset near 4 GiB overflowed the next appended offset
    /// (a panic in debug builds).
    #[test]
    fn a_huge_explicit_offset_does_not_overflow() {
        let inputs = [
            element(DXGI_FORMAT_R32G32B32A32_FLOAT, u32::MAX - 8),
            element(DXGI_FORMAT_R32_FLOAT, D3D12_APPEND_ALIGNED_ELEMENT),
        ];
        let _ = offsets(&inputs);
    }
}

pub(crate) fn test_shader(
    stage: &'static str,
    host: victory_shader::emit::HostShader,
) -> Arc<Shader> {
    Arc::new(Shader {
        stage,
        hash: "synthetic".to_owned(),
        container: Vec::new(),
        translated: std::sync::OnceLock::from(Some(Translated {
            host,
            used: Vec::new(),
        })),
    })
}

#[cfg(test)]
mod tests_pr644 {
    use super::*;

    fn dummy_shader(stage: &'static str) -> Arc<Shader> {
        Arc::new(Shader {
            stage,
            hash: String::new(),
            container: Vec::new(),
            translated: std::sync::OnceLock::new(),
        })
    }

    fn const_param(dwords: u32, vis: D3D12_SHADER_VISIBILITY) -> D3D12_ROOT_PARAMETER1 {
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: USER_DATA_SPACE,
                    Num32BitValues: dwords,
                },
            },
            ShaderVisibility: vis,
        }
    }

    fn view_param(
        kind: D3D12_ROOT_PARAMETER_TYPE,
        reg: u32,
        space: u32,
        vis: D3D12_SHADER_VISIBILITY,
    ) -> D3D12_ROOT_PARAMETER1 {
        D3D12_ROOT_PARAMETER1 {
            ParameterType: kind,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: reg,
                    RegisterSpace: space,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                },
            },
            ShaderVisibility: vis,
        }
    }

    fn add_stage(
        params: &mut Vec<D3D12_ROOT_PARAMETER1>,
        name: &'static str,
        vis: D3D12_SHADER_VISIBILITY,
        user_dwords: u32,
        cbv_slots: &[u8],
        srv_slots: &[u8],
    ) -> Stage {
        let user_data = (user_dwords > 0).then(|| {
            let param = params.len() as u32;
            params.push(const_param(user_dwords, vis));
            UserDataBind::Constants {
                param,
                dwords: user_dwords,
            }
        });
        let mut root_cbvs = Vec::new();
        for &slot in cbv_slots {
            root_cbvs.push((slot, params.len() as u32));
            params.push(view_param(
                D3D12_ROOT_PARAMETER_TYPE_CBV,
                u32::from(slot),
                ROOT_CBV_SPACE,
                vis,
            ));
        }
        let mut root_srvs = Vec::new();
        for &slot in srv_slots {
            root_srvs.push((slot, params.len() as u32));
            params.push(view_param(
                D3D12_ROOT_PARAMETER_TYPE_SRV,
                u32::from(slot),
                ROOT_CBV_SPACE,
                vis,
            ));
        }
        Stage {
            stride_table: None,
            bvh_window: None,
            shader: dummy_shader(name),
            user_data,
            root_cbvs,
            root_srvs,
        }
    }

    #[test]
    fn fit_keeps_constants_when_cost_at_most_64() {
        let mut params = Vec::new();
        let mut stages = vec![
            add_stage(
                &mut params,
                "vertex",
                D3D12_SHADER_VISIBILITY_VERTEX,
                32,
                &[],
                &[],
            ),
            add_stage(
                &mut params,
                "pixel",
                D3D12_SHADER_VISIBILITY_PIXEL,
                32,
                &[],
                &[],
            ),
        ];
        assert_eq!(root_signature_cost(&params), 64);
        fit_root_signature(&mut params, &mut stages);
        assert_eq!(root_signature_cost(&params), 64);
        assert_eq!(
            stages[0].user_data,
            Some(UserDataBind::Constants {
                param: 0,
                dwords: 32
            })
        );
        assert_eq!(
            stages[1].user_data,
            Some(UserDataBind::Constants {
                param: 1,
                dwords: 32
            })
        );
    }

    #[test]
    fn fit_spills_one_stage_when_slightly_over_64() {
        let mut params = Vec::new();
        let mut stages = vec![
            add_stage(
                &mut params,
                "vertex",
                D3D12_SHADER_VISIBILITY_VERTEX,
                32,
                &[],
                &[0],
            ),
            add_stage(
                &mut params,
                "pixel",
                D3D12_SHADER_VISIBILITY_PIXEL,
                32,
                &[],
                &[],
            ),
        ];
        assert_eq!(root_signature_cost(&params), 66);
        fit_root_signature(&mut params, &mut stages);
        assert_eq!(root_signature_cost(&params), 36);
        assert_eq!(
            stages[0].user_data,
            Some(UserDataBind::Cbv {
                param: 0,
                dwords: 32
            })
        );
        assert_eq!(
            stages[1].user_data,
            Some(UserDataBind::Constants {
                param: 2,
                dwords: 32
            })
        );
        assert_eq!(params[0].ParameterType, D3D12_ROOT_PARAMETER_TYPE_CBV);
        assert_eq!(params[0].ShaderVisibility, D3D12_SHADER_VISIBILITY_VERTEX);
        // SAFETY: `params[0]` was rewritten to `CBV` above.
        let desc = unsafe { params[0].Anonymous.Descriptor };
        assert_eq!(desc.ShaderRegister, 0);
        assert_eq!(desc.RegisterSpace, USER_DATA_SPACE);
        assert_eq!(desc.Flags, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC);
    }

    #[test]
    fn fit_spills_both_stages_with_heavy_root_views() {
        let mut params = Vec::new();
        let srvs: Vec<u8> = (0..18).collect();
        let mut stages = vec![
            add_stage(
                &mut params,
                "vertex",
                D3D12_SHADER_VISIBILITY_VERTEX,
                32,
                &[],
                &srvs,
            ),
            add_stage(
                &mut params,
                "pixel",
                D3D12_SHADER_VISIBILITY_PIXEL,
                32,
                &[],
                &[],
            ),
        ];
        assert_eq!(root_signature_cost(&params), 100);
        fit_root_signature(&mut params, &mut stages);
        assert_eq!(root_signature_cost(&params), 40);
        assert_eq!(
            stages[0].user_data,
            Some(UserDataBind::Cbv {
                param: 0,
                dwords: 32
            })
        );
        assert_eq!(
            stages[1].user_data,
            Some(UserDataBind::Cbv {
                param: 19,
                dwords: 32
            })
        );
        assert_eq!(params[0].ShaderVisibility, D3D12_SHADER_VISIBILITY_VERTEX);
        assert_eq!(params[19].ShaderVisibility, D3D12_SHADER_VISIBILITY_PIXEL);
    }

    #[test]
    fn fit_spills_single_stage_over_64_dwords() {
        let mut params = Vec::new();
        let mut stages = vec![add_stage(
            &mut params,
            "compute",
            D3D12_SHADER_VISIBILITY_ALL,
            72,
            &[],
            &[],
        )];
        assert_eq!(root_signature_cost(&params), 72);
        fit_root_signature(&mut params, &mut stages);
        assert_eq!(root_signature_cost(&params), 2);
        assert_eq!(
            stages[0].user_data,
            Some(UserDataBind::Cbv {
                param: 0,
                dwords: 72
            })
        );
        assert_eq!(params[0].ParameterType, D3D12_ROOT_PARAMETER_TYPE_CBV);
    }

    #[test]
    fn fit_phase2_deduplicates_shared_root_views_and_remaps() {
        let cbvs: Vec<u8> = (0..10).collect();
        let srvs: Vec<u8> = (0..10).collect();
        let mut params = Vec::new();
        let mut stages = vec![
            add_stage(
                &mut params,
                "vertex",
                D3D12_SHADER_VISIBILITY_VERTEX,
                32,
                &cbvs,
                &srvs,
            ),
            add_stage(
                &mut params,
                "pixel",
                D3D12_SHADER_VISIBILITY_PIXEL,
                32,
                &cbvs,
                &srvs,
            ),
        ];
        assert_eq!(root_signature_cost(&params), 144);
        fit_root_signature(&mut params, &mut stages);
        assert_eq!(params.len(), 22);
        assert_eq!(root_signature_cost(&params), 44);
        assert_eq!(
            stages[0].user_data,
            Some(UserDataBind::Cbv {
                param: 0,
                dwords: 32
            })
        );
        assert_eq!(
            stages[1].user_data,
            Some(UserDataBind::Cbv {
                param: 21,
                dwords: 32
            })
        );
        assert_eq!(params[0].ShaderVisibility, D3D12_SHADER_VISIBILITY_VERTEX);
        assert_eq!(params[21].ShaderVisibility, D3D12_SHADER_VISIBILITY_PIXEL);
        assert_eq!(stages[0].root_cbvs, stages[1].root_cbvs);
        assert_eq!(stages[0].root_srvs, stages[1].root_srvs);
        for (i, &(_, param)) in stages[0]
            .root_cbvs
            .iter()
            .chain(&stages[0].root_srvs)
            .enumerate()
        {
            assert_eq!(param as usize, i + 1);
            assert_eq!(
                params[param as usize].ShaderVisibility,
                D3D12_SHADER_VISIBILITY_ALL
            );
        }
    }

    #[test]
    fn fit_phase2_does_not_merge_tables_or_constants() {
        let ranges = [D3D12_DESCRIPTOR_RANGE1::default(); 1];
        let table = |vis| D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: ranges.as_ptr(),
                },
            },
            ShaderVisibility: vis,
        };
        let srvs: Vec<u8> = (0..18).collect();
        let mut params = Vec::new();
        let mut stages = vec![
            add_stage(
                &mut params,
                "vertex",
                D3D12_SHADER_VISIBILITY_VERTEX,
                2,
                &[],
                &srvs,
            ),
            add_stage(
                &mut params,
                "pixel",
                D3D12_SHADER_VISIBILITY_PIXEL,
                2,
                &[],
                &srvs,
            ),
        ];
        params.push(table(D3D12_SHADER_VISIBILITY_VERTEX));
        params.push(table(D3D12_SHADER_VISIBILITY_PIXEL));
        // 2 (vs const) + 36 (vs srvs) + 2 (ps const) + 36 (ps srvs) + 2 (tables) = 78
        assert_eq!(root_signature_cost(&params), 78);
        fit_root_signature(&mut params, &mut stages);
        // 18 SRVs merged -> 2 + 36 + 2 + 2 = 42 DWORDs; constants and tables kept separate.
        assert_eq!(root_signature_cost(&params), 42);
        assert_eq!(params.len(), 22);
        assert_eq!(
            stages[0].user_data,
            Some(UserDataBind::Constants {
                param: 0,
                dwords: 2
            })
        );
        assert_eq!(
            stages[1].user_data,
            Some(UserDataBind::Constants {
                param: 19,
                dwords: 2
            })
        );
        assert_eq!(
            params[20].ParameterType,
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE
        );
        assert_eq!(
            params[21].ParameterType,
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE
        );
    }

    #[test]
    fn host_oversized_graphics_root_signatures_serialize_after_fit() {
        let Some(host) = host() else {
            return;
        };
        let _ = host.log_messages();

        // Case 1: 66 DWORDs (Phase 1 spill only).
        let mut params = Vec::new();
        let mut stages = vec![
            add_stage(
                &mut params,
                "vertex",
                D3D12_SHADER_VISIBILITY_VERTEX,
                32,
                &[],
                &[0],
            ),
            add_stage(
                &mut params,
                "pixel",
                D3D12_SHADER_VISIBILITY_PIXEL,
                32,
                &[],
                &[],
            ),
        ];
        assert!(root_signature(&host.device, &params, &[], false).is_err());
        let _ = host.log_messages();
        fit_root_signature(&mut params, &mut stages);
        assert!(root_signature(&host.device, &params, &[], false).is_ok());
        assert_eq!(host.log_messages(), None);

        // Case 2: 144 DWORDs (Phase 1 spill + Phase 2 deduplication).
        let cbvs: Vec<u8> = (0..10).collect();
        let srvs: Vec<u8> = (0..10).collect();
        let mut params = Vec::new();
        let mut stages = vec![
            add_stage(
                &mut params,
                "vertex",
                D3D12_SHADER_VISIBILITY_VERTEX,
                32,
                &cbvs,
                &srvs,
            ),
            add_stage(
                &mut params,
                "pixel",
                D3D12_SHADER_VISIBILITY_PIXEL,
                32,
                &cbvs,
                &srvs,
            ),
        ];
        assert!(root_signature(&host.device, &params, &[], false).is_err());
        let _ = host.log_messages();
        fit_root_signature(&mut params, &mut stages);
        assert!(root_signature(&host.device, &params, &[], false).is_ok());
        assert_eq!(host.log_messages(), None);
    }

    fn targets(formats: &[DXGI_FORMAT]) -> D3D12_RT_FORMAT_ARRAY {
        let mut t = D3D12_RT_FORMAT_ARRAY {
            NumRenderTargets: formats.len() as u32,
            ..Default::default()
        };
        t.RTFormats[..formats.len()].copy_from_slice(formats);
        t
    }

    fn blending(independent: bool) -> D3D12_BLEND_DESC {
        let mut b = GraphicsState::default().blend;
        b.IndependentBlendEnable = independent.into();
        for t in &mut b.RenderTarget {
            t.BlendEnable = true.into();
            t.SrcBlend = D3D12_BLEND_SRC_ALPHA;
            t.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        }
        b
    }

    #[test]
    fn integer_targets_do_not_blend() {
        let t = targets(&[
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R8_UINT,
        ]);
        for independent in [false, true] {
            let host = host_blend(&blending(independent), &t);
            assert!(host.IndependentBlendEnable.as_bool());
            assert!(host.RenderTarget[0].BlendEnable.as_bool());
            assert!(host.RenderTarget[1].BlendEnable.as_bool());
            assert!(!host.RenderTarget[2].BlendEnable.as_bool());
            // The rest of the target's state is the title's.
            assert_eq!(host.RenderTarget[2].SrcBlend, D3D12_BLEND_SRC_ALPHA);
            assert_eq!(host.RenderTarget[0].DestBlend, D3D12_BLEND_INV_SRC_ALPHA);
        }
    }

    #[test]
    fn blend_states_without_integer_blending_are_kept() {
        // No integer target.
        let b = blending(false);
        let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R11G11B10_FLOAT]);
        assert_eq!(host_blend(&b, &t), b);
        // An integer target that does not blend.
        let mut b = blending(true);
        b.RenderTarget[1].BlendEnable = false.into();
        let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT]);
        assert_eq!(host_blend(&b, &t), b);
        // Integer formats past the targets in use.
        let mut t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM]);
        t.RTFormats[1] = DXGI_FORMAT_R8_UINT;
        assert_eq!(host_blend(&blending(false), &t), blending(false));
    }
}
