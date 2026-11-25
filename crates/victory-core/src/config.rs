//! Where the user's files live.
//!
//! Resolution order for each value: environment variable, then the config
//! file (`VICTORY_CONFIG`, else `./victory.toml`), then the default.
//! See `victory.example.toml` at the repository root.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

use crate::policy::ensure_outside_repo;

#[derive(Debug, Default, Clone)]
pub struct Config {
    /// The user's dump of the title.
    pub game_dir: Option<PathBuf>,
    /// Root for all derived data. Always outside the repository.
    pub cache_dir: PathBuf,
    /// What titles write and must keep (persistent local storage). Never
    /// inside the cache, which may be deleted at any time.
    pub data_dir: PathBuf,
    /// Other titles used to exercise platform-level code.
    pub test_titles: Vec<PathBuf>,
    /// Graphics pacing and presentation settings.
    pub graphics: GraphicsConfig,
    /// A folder with the PC build of AMD FidelityFX (the SDK's signed
    /// DLLs), which then serves the title's FidelityFX calls on the host GPU.
    pub fidelityfx_dir: Option<PathBuf>,
    /// The config file that was read, if any.
    pub source: Option<PathBuf>,
    /// `[controls]`: keyboard and mouse bindings, read by `victory-hle`.
    pub controls: Option<toml::Table>,
}

/// Graphics pacing and presentation settings (`[graphics]` in `victory.toml`).
#[derive(Debug, Clone, PartialEq)]
pub struct GraphicsConfig {
    /// Target frame-rate cap in FPS (`None` = title default, `Some(0)` =
    /// uncapped, `Some(n)` = cap at `n` FPS).
    pub fps_limit: Option<u32>,
    /// Allow DXGI flip-model tearing when supported by the display and adapter.
    pub allow_tearing: bool,
    /// The console model the title sees; `None` leaves it to the command line
    /// (Series X unless told).
    pub console: Option<ConsoleModel>,
    /// How the title's window is shown.
    pub display_mode: DisplayMode,
    /// The display mode the title is told about (width, height); `None` is
    /// the console's 3840x2160.
    pub output: Option<(u32, u32)>,
    /// The share of the output size the title renders at, when it asks its
    /// upscaler for a render size; `None` keeps the title's choice.
    pub render_scale: Option<f32>,
    /// Who upscales the title's rendered image.
    pub upscaler: Upscaler,
    /// Wait for the display's vertical blank on present (no tearing).
    pub vsync: bool,
    /// High dynamic range output.
    pub hdr: Hdr,
    /// NVIDIA's DLSS runtime (`nvngx_dlss.dll`), supplied by the user; never
    /// shipped with Victory.
    pub dlss_dll: Option<PathBuf>,
}

impl Default for GraphicsConfig {
    fn default() -> Self {
        Self {
            fps_limit: None,
            allow_tearing: true,
            console: None,
            display_mode: DisplayMode::Windowed,
            output: None,
            render_scale: None,
            upscaler: Upscaler::Game,
            vsync: false,
            hdr: Hdr::Off,
            dlss_dll: None,
        }
    }
}

/// A console model, as `[graphics].console` names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsoleModel {
    SeriesX,
    SeriesS,
}

/// How the title's window is shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplayMode {
    /// A framed window, shrunk to fit the screen's work area.
    Windowed,
    /// A frameless window covering the whole monitor.
    Borderless,
    /// Full screen, shown as a borderless window on the monitor: a flip-model
    /// swap chain covering the monitor gets the display to itself (independent
    /// flip) without exclusive mode's mode switches and alt-tab problems.
    Fullscreen,
}

/// Who upscales the title's rendered image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Upscaler {
    /// The title's own AMD FidelityFX upscaler, run as title GPU work.
    Game,
    /// No upscaling: the title is asked to render at the output size.
    Native,
    /// NVIDIA DLSS on the host GPU, fed the inputs the title gives FidelityFX.
    Dlss,
}

/// High dynamic range output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hdr {
    /// The title renders SDR.
    Off,
    /// HDR when the host display is in HDR mode.
    Auto,
}

fn parse_choice<T: Copy>(key: &str, raw: &str, choices: &[(&str, T)]) -> Result<T> {
    let wanted = raw.trim().to_ascii_lowercase().replace('_', "-");
    choices
        .iter()
        .find(|(name, _)| *name == wanted)
        .map(|&(_, v)| v)
        .with_context(|| {
            let names: Vec<_> = choices.iter().map(|(n, _)| *n).collect();
            format!("{key} = {raw:?}: expected one of {}", names.join(", "))
        })
}

const CONSOLES: &[(&str, ConsoleModel)] = &[
    ("series-x", ConsoleModel::SeriesX),
    ("series-s", ConsoleModel::SeriesS),
];
const DISPLAY_MODES: &[(&str, DisplayMode)] = &[
    ("windowed", DisplayMode::Windowed),
    ("borderless", DisplayMode::Borderless),
    ("fullscreen", DisplayMode::Fullscreen),
];
const UPSCALERS: &[(&str, Upscaler)] = &[
    ("game", Upscaler::Game),
    ("fsr", Upscaler::Game),
    ("native", Upscaler::Native),
    ("dlss", Upscaler::Dlss),
];
const HDR_MODES: &[(&str, Hdr)] = &[("off", Hdr::Off), ("auto", Hdr::Auto)];

/// `WxH` (also `W*H`, `W,H`); `auto` is `None`.
fn parse_output(key: &str, raw: &str) -> Result<Option<(u32, u32)>> {
    let text = raw.trim().to_ascii_lowercase();
    if text == "auto" {
        return Ok(None);
    }
    let size = text
        .split_once(['x', '*', ','])
        .and_then(|(w, h)| Some((w.trim().parse().ok()?, h.trim().parse().ok()?)))
        .filter(|&(w, h): &(u32, u32)| (320..=16_384).contains(&w) && (200..=16_384).contains(&h));
    size.map(Some).with_context(|| {
        format!("{key} = {raw:?}: expected WIDTHxHEIGHT (e.g. 2560x1440) or auto")
    })
}

/// A share of the output size, 0.25 to 1.0 (`auto` is `None`).
fn parse_scale(key: &str, raw: &str) -> Result<Option<f32>> {
    let text = raw.trim().to_ascii_lowercase();
    if text == "auto" {
        return Ok(None);
    }
    let percent = text.ends_with('%');
    let value = text.trim_end_matches('%').trim().parse::<f32>().ok();
    let value = value.map(|v| if percent { v / 100.0 } else { v });
    value
        .filter(|v| (0.25..=1.0).contains(v))
        .map(Some)
        .with_context(|| format!("{key} = {raw:?}: expected 0.25 to 1.0 (or 25% to 100%) or auto"))
}

fn parse_bool(key: &str, raw: &str) -> Result<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => anyhow::bail!("{key} = {raw:?}: expected true/false or 1/0"),
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileConfig {
    #[serde(default)]
    paths: FilePaths,
    #[serde(default)]
    graphics: FileGraphics,
    controls: Option<toml::Table>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FilePaths {
    game_dir: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    data_dir: Option<PathBuf>,
    #[serde(default)]
    test_titles: Vec<PathBuf>,
    fidelityfx_dir: Option<PathBuf>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileGraphics {
    fps_limit: Option<u32>,
    allow_tearing: Option<bool>,
    console: Option<String>,
    window: Option<String>,
    output: Option<String>,
    render_scale: Option<toml::Value>,
    upscaler: Option<String>,
    vsync: Option<bool>,
    hdr: Option<String>,
    dlss_dll: Option<PathBuf>,
}

impl Config {
    /// Loads configuration from the environment and the config file.
    pub fn load() -> Result<Self> {
        let explicit = std::env::var_os("VICTORY_CONFIG").map(PathBuf::from);
        let path = explicit
            .clone()
            .unwrap_or_else(|| PathBuf::from("victory.toml"));
        let file = if path.is_file() {
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("reading {}", path.display()))?;
            Some((path, text))
        } else if let Some(p) = explicit {
            anyhow::bail!(
                "VICTORY_CONFIG points at {}, which does not exist",
                p.display()
            );
        } else {
            None
        };
        let (source, parsed) = match file {
            Some((path, text)) => {
                let parsed: FileConfig =
                    toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
                (Some(path), parsed)
            }
            None => (None, FileConfig::default()),
        };
        let mut parsed = parsed;
        let controls = parsed.controls.take();
        let mut cfg = Self::resolve(parsed, source, |k| std::env::var_os(k))?;
        cfg.controls = controls;
        Ok(cfg)
    }

    fn resolve(
        file: FileConfig,
        source: Option<PathBuf>,
        env: impl Fn(&str) -> Option<std::ffi::OsString>,
    ) -> Result<Self> {
        let env_path = |k: &str| env(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        let test_titles = match env("VICTORY_TEST_TITLES") {
            Some(v) if !v.is_empty() => std::env::split_paths(&v)
                .filter(|p| !p.as_os_str().is_empty())
                .collect(),
            _ => file.paths.test_titles,
        };
        let cache_dir = env_path("VICTORY_CACHE_DIR")
            .or(file.paths.cache_dir)
            .map_or_else(|| default_dir("cache"), Ok)?;
        let data_dir = env_path("VICTORY_DATA_DIR")
            .or(file.paths.data_dir)
            .map_or_else(|| default_dir("data"), Ok)?;
        let fps_limit = match env("VICTORY_FPS_LIMIT")
            .map(|v| v.to_string_lossy().trim().to_owned())
            .filter(|s| !s.is_empty())
        {
            Some(raw) => {
                let parsed = raw.parse::<u32>().with_context(|| {
                    format!(
                        "parsing VICTORY_FPS_LIMIT={raw:?} as a non-negative integer FPS limit (0 = uncapped)"
                    )
                })?;
                Some(parsed)
            }
            None => file.graphics.fps_limit,
        };
        let allow_tearing = match env("VICTORY_ALLOW_TEARING")
            .map(|v| v.to_string_lossy().trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
        {
            Some(raw) => match raw.as_str() {
                "1" | "true" | "yes" | "on" => true,
                "0" | "false" | "no" | "off" => false,
                _ => anyhow::bail!(
                    "parsing VICTORY_ALLOW_TEARING={raw:?} as a boolean (expected true/false or 1/0)"
                ),
            },
            None => file.graphics.allow_tearing.unwrap_or(true),
        };
        let graphics = resolve_graphics(fps_limit, allow_tearing, file.graphics, &env)?;
        Ok(Config {
            fidelityfx_dir: env_path("VICTORY_FIDELITYFX_DIR").or(file.paths.fidelityfx_dir),
            game_dir: env_path("VICTORY_GAME_DIR").or(file.paths.game_dir),
            cache_dir,
            data_dir,
            test_titles,
            graphics,
            source,
            controls: None,
        })
    }

    /// The game directory, or a helpful error if it is not configured.
    pub fn require_game_dir(&self) -> Result<&Path> {
        self.game_dir.as_deref().context(
            "no game directory configured: set VICTORY_GAME_DIR or [paths].game_dir in \
             victory.toml (see victory.example.toml)",
        )
    }

    /// Returns `<cache>/<sub>`, creating it, after checking the asset policy.
    pub fn cache_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.cache_dir, sub)
    }

    /// Returns `<data>/<sub>`, creating it, after checking the asset policy.
    pub fn data_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.data_dir, sub)
    }
}

/// The `[graphics]` keys past `fps_limit` and `allow_tearing`: environment
/// first (empty values ignored), then the file, then the default.
fn resolve_graphics(
    fps_limit: Option<u32>,
    allow_tearing: bool,
    file: FileGraphics,
    env: &impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Result<GraphicsConfig> {
    let env_text = |k: &str| {
        env(k)
            .map(|v| v.to_string_lossy().trim().to_owned())
            .filter(|s| !s.is_empty())
    };
    // (where the value came from, its text), for error messages.
    let pick = |env_key: &str, file_key: &str, from_file: Option<String>| {
        env_text(env_key)
            .map(|v| (env_key.to_owned(), v))
            .or(from_file.map(|v| (format!("[graphics].{file_key}"), v)))
    };
    let console = pick("VICTORY_CONSOLE", "console", file.console)
        .map(|(k, v)| parse_choice(&k, &v, CONSOLES))
        .transpose()?;
    let display_mode = pick("VICTORY_WINDOW", "window", file.window)
        .map(|(k, v)| parse_choice(&k, &v, DISPLAY_MODES))
        .transpose()?
        .unwrap_or(DisplayMode::Windowed);
    let output = match pick("VICTORY_OUTPUT", "output", file.output) {
        Some((k, v)) => parse_output(&k, &v)?,
        None => None,
    };
    let scale_text = file.render_scale.map(|v| match v {
        toml::Value::String(s) => s,
        other => other.to_string(),
    });
    let render_scale = match pick("VICTORY_RENDER_SCALE", "render_scale", scale_text) {
        Some((k, v)) => parse_scale(&k, &v)?,
        None => None,
    };
    let upscaler = pick("VICTORY_UPSCALER", "upscaler", file.upscaler)
        .map(|(k, v)| parse_choice(&k, &v, UPSCALERS))
        .transpose()?
        .unwrap_or(Upscaler::Game);
    let vsync = match env_text("VICTORY_VSYNC") {
        Some(v) => parse_bool("VICTORY_VSYNC", &v)?,
        None => file.vsync.unwrap_or(false),
    };
    let hdr = pick("VICTORY_HDR", "hdr", file.hdr)
        .map(|(k, v)| parse_choice(&k, &v, HDR_MODES))
        .transpose()?
        .unwrap_or(Hdr::Off);
    let dlss_dll = env_text("VICTORY_DLSS_DLL")
        .map(PathBuf::from)
        .or(file.dlss_dll);
    Ok(GraphicsConfig {
        fps_limit,
        allow_tearing,
        console,
        display_mode,
        output,
        render_scale,
        upscaler,
        vsync,
        hdr,
        dlss_dll,
    })
}

fn subdir(root: &Path, sub: &str) -> Result<PathBuf> {
    let dir = root.join(sub);
    ensure_outside_repo(&dir)?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    Ok(dir)
}

/// `%LOCALAPPDATA%/victory/<name>` (elsewhere the XDG or home cache).
fn default_dir(name: &str) -> Result<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA")
        .or_else(|| std::env::var_os("XDG_CACHE_HOME"))
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .context("cannot determine a user directory; set VICTORY_CACHE_DIR and VICTORY_DATA_DIR")?;
    Ok(base.join("victory").join(name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    #[test]
    fn environment_overrides_file() {
        let file = FileConfig {
            paths: FilePaths {
                game_dir: Some("from-file".into()),
                cache_dir: Some("cache-from-file".into()),
                ..Default::default()
            },
            ..Default::default()
        };
        let env = |k: &str| (k == "VICTORY_GAME_DIR").then(|| OsString::from("from-env"));
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.game_dir.unwrap(), PathBuf::from("from-env"));
        assert_eq!(cfg.cache_dir, PathBuf::from("cache-from-file"));
    }

    #[test]
    fn empty_env_values_are_ignored() {
        let file = FileConfig {
            paths: FilePaths {
                game_dir: Some("from-file".into()),
                ..Default::default()
            },
            graphics: FileGraphics {
                fps_limit: Some(120),
                allow_tearing: Some(false),
                ..Default::default()
            },
            ..Default::default()
        };
        let env = |k: &str| {
            matches!(
                k,
                "VICTORY_GAME_DIR" | "VICTORY_FPS_LIMIT" | "VICTORY_ALLOW_TEARING"
            )
            .then(OsString::new)
        };
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.game_dir.unwrap(), PathBuf::from("from-file"));
        assert_eq!(cfg.graphics.fps_limit, Some(120));
        assert!(!cfg.graphics.allow_tearing);
    }

    #[test]
    fn graphics_section_is_optional_and_configurable() {
        let legacy: FileConfig = toml::from_str(
            r#"
[paths]
game_dir = 'C:\games\test'
"#,
        )
        .unwrap();
        let cfg = Config::resolve(legacy, None, |_| None).unwrap();
        assert_eq!(cfg.graphics.fps_limit, None);
        assert!(cfg.graphics.allow_tearing);

        let with_graphics: FileConfig = toml::from_str(
            r#"
[paths]
game_dir = 'C:\games\test'

[graphics]
fps_limit = 0
allow_tearing = false
"#,
        )
        .unwrap();
        let cfg = Config::resolve(with_graphics, None, |_| None).unwrap();
        assert_eq!(cfg.graphics.fps_limit, Some(0));
        assert!(!cfg.graphics.allow_tearing);
    }

    #[test]
    fn fps_limit_and_tearing_env_override_file() {
        let file = FileConfig {
            graphics: FileGraphics {
                fps_limit: Some(60),
                allow_tearing: Some(false),
                ..Default::default()
            },
            ..Default::default()
        };
        let env = |k: &str| match k {
            "VICTORY_FPS_LIMIT" => Some(OsString::from("144")),
            "VICTORY_ALLOW_TEARING" => Some(OsString::from("true")),
            _ => None,
        };
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.graphics.fps_limit, Some(144));
        assert!(cfg.graphics.allow_tearing);

        let bad_fps = Config::resolve(FileConfig::default(), None, |k| {
            (k == "VICTORY_FPS_LIMIT").then(|| OsString::from("fast"))
        });
        assert!(bad_fps.is_err());

        let bad_tearing = Config::resolve(FileConfig::default(), None, |k| {
            (k == "VICTORY_ALLOW_TEARING").then(|| OsString::from("maybe"))
        });
        assert!(bad_tearing.is_err());
    }

    fn graphics_from(text: &str, env: &[(&str, &str)]) -> Result<GraphicsConfig> {
        let parsed: FileConfig = toml::from_str(text)?;
        let env: Vec<(String, OsString)> = env
            .iter()
            .map(|(k, v)| ((*k).to_owned(), OsString::from(v)))
            .collect();
        Config::resolve(parsed, None, |k| {
            env.iter().find(|(key, _)| key == k).map(|(_, v)| v.clone())
        })
        .map(|c| c.graphics)
    }

    #[test]
    fn pc_graphics_defaults_change_nothing() {
        let g = graphics_from("", &[]).unwrap();
        assert_eq!(g, GraphicsConfig::default());
        assert_eq!(g.console, None);
        assert_eq!(g.display_mode, DisplayMode::Windowed);
        assert_eq!(g.upscaler, Upscaler::Game);
        assert_eq!(
            (g.output, g.render_scale, g.vsync, g.hdr),
            (None, None, false, Hdr::Off)
        );
    }

    #[test]
    fn pc_graphics_from_file() {
        let g = graphics_from(
            r#"
[graphics]
console = "series-s"
window = "Borderless"
output = "2560x1440"
render_scale = 0.5
upscaler = "dlss"
vsync = true
hdr = "auto"
dlss_dll = 'C:\nvidia\nvngx_dlss.dll'
"#,
            &[],
        )
        .unwrap();
        assert_eq!(g.console, Some(ConsoleModel::SeriesS));
        assert_eq!(g.display_mode, DisplayMode::Borderless);
        assert_eq!(g.output, Some((2560, 1440)));
        assert_eq!(g.render_scale, Some(0.5));
        assert_eq!(g.upscaler, Upscaler::Dlss);
        assert!(g.vsync);
        assert_eq!(g.hdr, Hdr::Auto);
        assert!(g.dlss_dll.is_some());
        // The scale also as a string or a percentage.
        let g = graphics_from("[graphics]\nrender_scale = \"67%\"\n", &[]).unwrap();
        assert_eq!(g.render_scale, Some(0.67));
    }

    #[test]
    fn pc_graphics_environment_wins() {
        let file = "[graphics]\nconsole = \"series-x\"\noutput = \"1920x1080\"\nvsync = true\n";
        let g = graphics_from(
            file,
            &[
                ("VICTORY_CONSOLE", "series_s"),
                ("VICTORY_OUTPUT", "auto"),
                ("VICTORY_VSYNC", "0"),
                ("VICTORY_RENDER_SCALE", "0.75"),
                ("VICTORY_WINDOW", "fullscreen"),
                ("VICTORY_UPSCALER", "native"),
            ],
        )
        .unwrap();
        assert_eq!(g.console, Some(ConsoleModel::SeriesS));
        assert_eq!(g.output, None);
        assert!(!g.vsync);
        assert_eq!(g.render_scale, Some(0.75));
        assert_eq!(g.display_mode, DisplayMode::Fullscreen);
        assert_eq!(g.upscaler, Upscaler::Native);
    }

    #[test]
    fn pc_graphics_bad_values_are_refused() {
        for (k, v) in [
            ("VICTORY_CONSOLE", "ps5"),
            ("VICTORY_OUTPUT", "big"),
            ("VICTORY_OUTPUT", "10x10"),
            ("VICTORY_RENDER_SCALE", "2"),
            ("VICTORY_UPSCALER", "xess"),
            ("VICTORY_WINDOW", "maximised"),
            ("VICTORY_HDR", "on"),
            ("VICTORY_VSYNC", "sometimes"),
        ] {
            let err = graphics_from("", &[(k, v)]).unwrap_err().to_string();
            assert!(err.contains(k), "{k}={v}: {err}");
        }
        assert!(graphics_from("[graphics]\nmsaa = 4\n", &[]).is_err());
    }

    #[test]
    fn empty_test_titles_env_is_ignored() {
        let file = FileConfig {
            paths: FilePaths {
                test_titles: vec!["from-file".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let env = |k: &str| (k == "VICTORY_TEST_TITLES").then(OsString::new);
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.test_titles, vec![PathBuf::from("from-file")]);
    }

    #[test]
    fn test_titles_env_splits_paths() {
        let value = std::env::join_paths(["first", "second"]).unwrap();
        let file = FileConfig::default();
        let env = |k: &str| (k == "VICTORY_TEST_TITLES").then(|| value.clone());
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(
            cfg.test_titles,
            vec![PathBuf::from("first"), PathBuf::from("second")]
        );
    }

    #[test]
    fn example_config_parses() {
        let text = include_str!("../../../victory.example.toml");
        let parsed: FileConfig = toml::from_str(text).unwrap();
        assert!(parsed.paths.game_dir.is_some());
    }

    #[test]
    fn cache_inside_repo_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("cache");
        let cfg = Config {
            cache_dir: inside,
            ..Default::default()
        };
        assert!(cfg.cache_subdir("x").is_err());
    }

    #[test]
    fn data_inside_repo_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
        let cfg = Config {
            data_dir: inside,
            ..Default::default()
        };
        assert!(cfg.data_subdir("x").is_err());
    }
}
