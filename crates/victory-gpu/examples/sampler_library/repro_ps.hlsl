// The pixel shader of examples/static_sampler_library.rs (lod-streaming 11-26). One static sampler s0, a Texture1D picked
// from the view heap by a root constant (as the title's translated shaders do), sampled at u = saturate(a runtime value),
// u = 1 and u = 0. A two-texel curve [0, 1]: clamp gives (0, 1, 0), wrap gives (0.5, 0.5, 0.5).
cbuffer UserData : register(b0, space0) { uint4 ud[3]; };
SamplerState s0 : register(s0, space0);

float4 main(float4 pos : SV_Position) : SV_Target {
    Texture1D<float4> curve = ResourceDescriptorHeap[ud[2].x];
    float u = saturate(asfloat(ud[0].x));
    return float4(curve.Sample(s0, u).x, curve.Sample(s0, 1.0).x, curve.Sample(s0, 0.0).x, 1.0);
}
