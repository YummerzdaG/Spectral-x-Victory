//! `VICTORY_SKIP_PASSES`: passes of the title that are left out by name, for
//! what they cost while their result is wasted (the ray-traced passes while
//! every ray misses, the stages that only feed them), and for finding out
//! which passes a picture does not need.
//!
//! The value is a list of parts separated by `;`. A part is a list of items
//! separated by `,`, with `@<frame>:` before it if it is to hold only from
//! that frame on (the frame numbers of `VICTORY_CAPTURE_FRAMES`); without,
//! it holds from the start. An item is
//! - a name, or a piece of one: a pipeline is named by it if the container
//!   of one of its shaders holds those bytes (a container holds its entry's
//!   name, `CS_TraceShadowRays_Checkerboard_<hash>_Wrapped`, not the file's);
//! - 8 to 16 hex digits: the start of a shader's hash as the log prints it
//!   (for passes whose name another effect's pass has too);
//! - `wasted`: the names of [`WASTED`].
//!
//! Every draw and dispatch of a pipeline a part names is dropped while the
//! part holds; nothing else changes (the pipeline is still made, so a part
//! that begins later costs nothing when it begins). Parts that begin at
//! different frames turn one run into several pictures of the same view,
//! each with a few more passes left out:
//! `VICTORY_SKIP_PASSES=@1140:CSComputeSkinning;@1180:CS_TraceShadowRays`.
//!
//! Off unless set. What a skipped pass would have written keeps what it
//! held, so a list is only right for as long as the picture shows it is.

use std::sync::OnceLock;

/// `wasted`: passes whose result nothing uses today. Each comes out again
/// when what it feeds works.
///
/// The ray-tracing structures' own vertex streams (skinned for the builder,
/// which is off: `bvh_skinning`, `bvh_skinning_smh`).
pub(crate) const WASTED: &[&str] = &[
    "CSComputeSkinning",
    "CSComputeCrossCardTree",
    "CSGenerateHairVB",
    "CSGenerateHairIB",
];

/// One item of a part.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Item {
    /// Bytes a shader's container holds.
    Name(Vec<u8>),
    /// The start of a shader's hash (lower-case hex).
    Hash(String),
}

/// A part: its items hold from `from` on.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Part {
    from: u64,
    items: Vec<Item>,
}

/// A parsed `VICTORY_SKIP_PASSES`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Plan {
    parts: Vec<Part>,
}

/// More parts than a mask has bits are not taken.
const MOST: usize = 64;

impl Plan {
    /// `value` as described above; what cannot be read is left out and
    /// named in `unread`.
    pub(crate) fn parse(value: &str, unread: &mut Vec<String>) -> Plan {
        let mut parts = Vec::new();
        for text in value.split(';').map(str::trim).filter(|t| !t.is_empty()) {
            let (from, list) = match text.strip_prefix('@').and_then(|t| t.split_once(':')) {
                Some((frame, list)) => match frame.trim().parse::<u64>() {
                    Ok(frame) => (frame, list),
                    Err(_) => {
                        unread.push(text.to_owned());
                        continue;
                    }
                },
                None if text.starts_with('@') => {
                    unread.push(text.to_owned());
                    continue;
                }
                None => (0, text),
            };
            let mut items = Vec::new();
            for item in list.split(',').map(str::trim).filter(|i| !i.is_empty()) {
                if item == "wasted" {
                    items.extend(WASTED.iter().map(|n| Item::Name(n.as_bytes().to_vec())));
                } else if (8..=16).contains(&item.len()) && item.bytes().all(|b| b.is_ascii_hexdigit()) {
                    items.push(Item::Hash(item.to_ascii_lowercase()));
                } else if item.len() >= 4 && item.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                    items.push(Item::Name(item.as_bytes().to_vec()));
                } else {
                    // (a name of under four letters would name half the title)
                    unread.push(item.to_owned());
                }
            }
            if items.is_empty() {
                continue;
            }
            if parts.len() == MOST {
                unread.push(text.to_owned());
                continue;
            }
            parts.push(Part { from, items });
        }
        Plan { parts }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// The parts that name a pipeline of these shaders (each by its hash and
    /// its container), one bit per part.
    pub(crate) fn naming<'a>(&self, shaders: impl Iterator<Item = (&'a str, &'a [u8])> + Clone) -> u64 {
        let mut mask = 0;
        for (k, part) in self.parts.iter().enumerate() {
            let named = part.items.iter().any(|item| {
                shaders.clone().any(|(hash, container)| match item {
                    Item::Name(name) => container.windows(name.len()).any(|w| w == &name[..]),
                    Item::Hash(start) => hash.starts_with(start.as_str()),
                })
            });
            if named {
                mask |= 1 << k;
            }
        }
        mask
    }

    /// The parts that hold at `frame`, one bit per part.
    pub(crate) fn holding(&self, frame: u64) -> u64 {
        self.parts
            .iter()
            .enumerate()
            .filter(|(_, part)| part.from <= frame)
            .fold(0, |mask, (k, _)| mask | 1 << k)
    }

    /// For the log: each part's first frame and item count.
    fn describe(&self) -> String {
        self.parts
            .iter()
            .map(|p| format!("from frame {}: {} names or hashes", p.from, p.items.len()))
            .collect::<Vec<_>>()
            .join("; ")
    }
}

/// The run's plan, if `VICTORY_SKIP_PASSES` names anything.
pub(crate) fn plan() -> Option<&'static Plan> {
    static PLAN: OnceLock<Plan> = OnceLock::new();
    let plan = PLAN.get_or_init(|| {
        let Ok(value) = std::env::var("VICTORY_SKIP_PASSES") else {
            return Plan::default();
        };
        let mut unread = Vec::new();
        let plan = Plan::parse(&value, &mut unread);
        if !unread.is_empty() {
            tracing::warn!(?unread, "VICTORY_SKIP_PASSES: not read (a name of 4 letters or more, 8 to 16 hex digits, `wasted`, `@<frame>:` before a part)");
        }
        if !plan.is_empty() {
            tracing::warn!(
                "VICTORY_SKIP_PASSES: the title's passes named there are dropped ({}); what they would have written keeps what it held",
                plan.describe()
            );
        }
        plan
    });
    (!plan.is_empty()).then_some(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(value: &str) -> (Plan, Vec<String>) {
        let mut unread = Vec::new();
        let plan = Plan::parse(value, &mut unread);
        (plan, unread)
    }

    #[test]
    fn names_hashes_and_the_preset_are_read_and_the_rest_is_named() {
        let (plan, unread) = parse("CS_TraceShadowRays, 559D9F01,wasted,ab,@x:CS_Foo,not a name");
        assert_eq!(unread, ["ab", "@x:CS_Foo", "not a name"]);
        assert_eq!(plan.parts.len(), 1);
        let items = &plan.parts[0].items;
        assert_eq!(items[0], Item::Name(b"CS_TraceShadowRays".to_vec()));
        assert_eq!(items[1], Item::Hash("559d9f01".to_owned()));
        assert_eq!(items.len(), 2 + WASTED.len());
        assert!(parse("").0.is_empty() && parse(" ; ,").0.is_empty());
    }

    #[test]
    fn a_pipeline_is_named_by_a_name_in_a_container_or_by_the_start_of_a_hash() {
        let (plan, unread) = parse("CS_TraceShadowRays;@1200:0ea6fac3,CS_RayMiss;@1300:MS_VS_Other");
        assert!(unread.is_empty());
        let trace = [("559d9f0112345678", &b"....CS_TraceShadowRays_Checkerboard_0123abcd_Wrapped.."[..])];
        let denoise = [("0ea6fac3aaaaaaaa", &b"..CS_DenoiseShadowMaskLDSPacked_.."[..])];
        let pair = [("1111111111111111", &b"MS_VS_Draw"[..]), ("2222222222222222", &b"..PS_Thing CS_RayMiss_x"[..])];
        assert_eq!(plan.naming(trace.iter().copied()), 0b001);
        assert_eq!(plan.naming(denoise.iter().copied()), 0b010);
        // (any shader of a pipeline will do)
        assert_eq!(plan.naming(pair.iter().copied()), 0b010);
        assert_eq!(plan.naming([("3333333333333333", &b"CS_Other"[..])].into_iter()), 0);
    }

    #[test]
    fn a_part_holds_from_its_frame_on() {
        let (plan, _) = parse("CS_Always;@1200:CS_Later;@1300:CS_Last");
        assert_eq!(plan.holding(0), 0b001);
        assert_eq!(plan.holding(1199), 0b001);
        assert_eq!(plan.holding(1200), 0b011);
        assert_eq!(plan.holding(5000), 0b111);
    }

    #[test]
    fn parts_past_the_mask_are_not_taken() {
        let value: Vec<String> = (0..70).map(|k| format!("@{k}:CS_Pass{k}")).collect();
        let (plan, unread) = parse(&value.join(";"));
        assert_eq!(plan.parts.len(), MOST);
        assert_eq!(unread.len(), 6);
    }
}
