//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use windows::Win32::Graphics::Direct3D12::*;

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

/// Since the start: sampler descriptions turned into host ones
/// ([`Fields::host`]), and of them those with a field the host calls
/// invalid as it is passed on ([`Fields::invalid`]). Upstream VIctory
/// e6fe8ecb makes such fields valid; here they are counted first and passed
/// on as before.
pub(crate) static INVALID: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Fields {
    /// Whether a field is one the host calls invalid as [`Fields::host`]
    /// passes it on: an address mode outside 1..=5, a bias that is not a
    /// number or outside the host's range, a level-of-detail bound that is
    /// not a number, or (with a mip filter) the largest level under the
    /// smallest.
    fn invalid(&self) -> bool {
        self.address.iter().any(|a| !(1..=5).contains(a))
            || self.bias.is_nan()
            || !(D3D12_MIP_LOD_BIAS_MIN..=D3D12_MIP_LOD_BIAS_MAX).contains(&self.bias)
            || self.min_lod.is_nan()
            || (self.mip != 0 && (self.max_lod.is_nan() || self.max_lod < self.min_lod))
    }

    fn host(&self) -> D3D12_SAMPLER_DESC {
        INVALID[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if self.invalid() {
            INVALID[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        let aniso = self.mag >= 2 || self.min >= 2;
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers.
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            0x55
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(self.address[0] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(self.address[1] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(self.address[2] as i32),
            MipLODBias: self.bias,
            MaxAnisotropy: if aniso {
                self.anisotropy.clamp(1, 16)
            } else {
                1
            },
            ComparisonFunc: D3D12_COMPARISON_FUNC(self.compare.max(1) as i32),
            BorderColor: self.border,
            MinLOD: self.min_lod,
            // Without a mip filter the console samples mip 0 only.
            MaxLOD: if self.mip == 0 {
                self.min_lod
            } else {
                self.max_lod
            },
        }
    }
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    fields(words).host()
}

/// The description's fields.
fn fields(words: &[u32; 27]) -> Fields {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: f(11),
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn console_descriptions_decode() {
        let mut w = [0u32; 27];
        w[1] = 1; // bilinear magnification
        w[2] = 0; // point minification
        w[3] = 2; // linear mips
        w[6..9].copy_from_slice(&[3, 3, 3]);
        w[10] = 1000.0f32.to_bits();
        let d = console(&w);
        assert_eq!(d.Filter.0, 0x5, "min point, mag and mip linear");
        assert_eq!(d.AddressW, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
        assert_eq!(d.MaxLOD, 1000.0);
        // A less-or-equal test makes a comparison sampler; never does not.
        w[16] = 4;
        assert_eq!(console(&w).Filter.0, 0x85);
        assert_eq!(console(&w).ComparisonFunc, D3D12_COMPARISON_FUNC_LESS_EQUAL);
        w[16] = 1;
        assert_eq!(console(&w).Filter.0, 0x5);
    }

    /// The descriptions with a field the host calls invalid as we pass it
    /// on are told apart and counted; nothing about them is changed (the
    /// fields upstream VIctory e6fe8ecb makes valid: counted first).
    #[test]
    fn descriptions_with_a_field_the_host_calls_invalid_are_told_apart() {
        use std::sync::atomic::Ordering::Relaxed;
        let mut w = [0u32; 27];
        w[3] = 2; // linear mips
        w[6..9].copy_from_slice(&[3, 3, 3]);
        w[10] = 1000.0f32.to_bits();
        assert!(!fields(&w).invalid(), "clamp, linear mips, levels 0 to 1000, no bias");
        let with = |i: usize, v: u32| {
            let mut w = w;
            w[i] = v;
            fields(&w).invalid()
        };
        assert!(with(7, 0) && with(8, 6), "an address mode outside 1..=5");
        assert!(with(11, f32::NAN.to_bits()) && with(11, 32.0f32.to_bits()), "a bias that is no number, or too large");
        assert!(with(9, f32::NAN.to_bits()) && with(10, f32::NAN.to_bits()), "a level bound that is no number");
        assert!(with(9, 2000.0f32.to_bits()), "the largest level under the smallest");
        // An infinite largest level is the host's "no limit".
        assert!(!with(10, f32::INFINITY.to_bits()));
        // Without a mip filter the largest level is not passed on (the smallest is, twice).
        let mut none = w;
        none[3] = 0;
        none[9] = 4.0f32.to_bits();
        none[10] = 1.0f32.to_bits();
        assert!(!fields(&none).invalid());
        // Counted where the host description is made, and passed on as it is.
        let before = [0, 1].map(|i| INVALID[i].load(Relaxed));
        let mut bad = w;
        bad[7] = 0;
        assert_eq!(console(&bad).AddressV.0, 0, "not changed");
        assert!(INVALID[0].load(Relaxed) > before[0] && INVALID[1].load(Relaxed) > before[1]);
    }
}
