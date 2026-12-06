//! Native Vietnamese (+ English code-switching) normalization and G2P via `sea-g2p-rs`.
//!
//! Vietnamese checkpoints trained with `sea-g2p` consume space-separated IPA syllables (`sˈin
//! tʃˈaː2w vˈiɛ6t̪ nˈaːm.`) rather than orthographic text. When [`super::Lang::Vi`] is selected on
//! a native target, [`phonemize_vi`] runs `sea-g2p-rs`'s 17-stage Vietnamese normalizer followed
//! by its context-aware bilingual G2P engine (`propagate_language` + `segment_oov`).
//!
//! The phoneme dictionary (`sea_g2p.bin`) is memory-mapped read-only once per process and looked
//! up in order:
//! 1. `SEA_G2P_DICT` or `PTTS_SEA_G2P_DICT` environment variable;
//! 2. `sea_g2p.bin` inside the loaded checkpoint folder (registered automatically by
//!    [`crate::checkpoint::Checkpoint`], [`crate::synth::SynthBuilder`], and `ptts-ffi`);
//! 3. `./sea_g2p.bin`, `./finetune/sea_g2p.bin`, or `<exe_dir>/sea_g2p.bin`;
//! 4. `$XDG_CACHE_HOME/sea-g2p/sea_g2p.bin`, `~/.cache/sea-g2p/sea_g2p.bin`, or
//!    `%LOCALAPPDATA%\sea-g2p\sea_g2p.bin`;
//! 5. an installed `sea_g2p` Python wheel (`sea_g2p/sea_g2p.bin`), probed once as a last resort.

/// Standard dictionary filename shipped alongside Vietnamese checkpoints or `sea-g2p`.
pub const SEA_G2P_DICT_FILE: &str = "sea_g2p.bin";

#[cfg(not(target_arch = "wasm32"))]
mod imp {
    use super::SEA_G2P_DICT_FILE;
    use crate::preprocess::Rules;
    use crate::{Error, Result};
    use std::path::{Path, PathBuf};
    use std::sync::{OnceLock, RwLock};

    static REGISTERED_DICT: RwLock<Option<PathBuf>> = RwLock::new(None);
    static PYTHON_PROBE: OnceLock<Option<PathBuf>> = OnceLock::new();
    static GLOBAL_PIPELINE: OnceLock<ViPipeline> = OnceLock::new();

    /// Vietnamese normalizer + memory-mapped G2P engine.
    pub(crate) struct ViPipeline {
        normalizer: sea_g2p_rs::lang::vi::Normalizer,
        engine: sea_g2p_rs::g2p::G2PEngine,
    }

    impl ViPipeline {
        pub(crate) fn open(dict_path: &Path) -> Result<Self> {
            let path_str = dict_path.to_string_lossy();
            let engine =
                sea_g2p_rs::g2p::G2PEngine::new(&path_str).map_err(|e| match e.kind() {
                    std::io::ErrorKind::NotFound => Error::not_found(format!(
                        "cannot open sea-g2p dictionary {}: {e}",
                        dict_path.display()
                    )),
                    std::io::ErrorKind::InvalidData => Error::invalid_data(format!(
                        "invalid sea-g2p dictionary {}: {e}",
                        dict_path.display()
                    )),
                    _ => Error::Io(e),
                })?;
            let normalizer = sea_g2p_rs::lang::vi::Normalizer::new("vi", Some(&path_str));
            Ok(Self { normalizer, engine })
        }

        pub(crate) fn phonemize(&self, text: &str, rules: Rules) -> String {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return String::new();
            }
            let mut out = Vec::new();
            for paragraph in trimmed.split(['\r', '\n']) {
                let paragraph = paragraph.trim();
                if paragraph.is_empty() {
                    continue;
                }
                let ipa = if rules == Rules::NONE {
                    self.engine.phonemize(paragraph)
                } else {
                    let normalized = self.normalizer.normalize(paragraph, true);
                    self.engine.phonemize(&normalized)
                };
                let cleaned = ipa
                    .trim_start_matches(|c: char| {
                        c.is_whitespace() || matches!(c, '.' | ',' | '!' | '?' | ';' | ':')
                    })
                    .trim();
                if !cleaned.is_empty() {
                    out.push(cleaned.to_string());
                }
            }
            out.join(" ")
        }
    }

    pub fn register_sea_g2p_dict(path: impl AsRef<Path>) {
        let path = path.as_ref();
        if !path.is_file() {
            return;
        }
        let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let mut guard = REGISTERED_DICT.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(resolved);
    }

    fn probe_python_sea_g2p() -> Option<PathBuf> {
        const SCRIPT: &str = "import os, sea_g2p; p = os.path.join(os.path.dirname(sea_g2p.__file__), 'sea_g2p.bin'); print(p if os.path.isfile(p) else '')";
        for bin in ["python3", "python"] {
            let Ok(output) = std::process::Command::new(bin)
                .args(["-c", SCRIPT])
                .stdin(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .output()
            else {
                continue;
            };
            if !output.status.success() {
                continue;
            }
            let text = String::from_utf8_lossy(&output.stdout);
            let candidate = PathBuf::from(text.trim());
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        None
    }

    fn locate_dict() -> Result<PathBuf> {
        for var in ["SEA_G2P_DICT", "PTTS_SEA_G2P_DICT"] {
            if let Ok(val) = std::env::var(var) {
                let val = val.trim();
                if !val.is_empty() {
                    let path = PathBuf::from(val);
                    if path.is_file() {
                        return Ok(path);
                    }
                    return Err(Error::not_found(format!(
                        "sea-g2p dictionary from {var}={val:?} does not exist"
                    )));
                }
            }
        }

        if let Some(registered) = REGISTERED_DICT
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .filter(|p| p.is_file())
        {
            return Ok(registered);
        }

        let mut candidates = vec![
            PathBuf::from(SEA_G2P_DICT_FILE),
            PathBuf::from("finetune").join(SEA_G2P_DICT_FILE),
        ];
        if let Some(exe_dir) =
            std::env::current_exe().ok().and_then(|exe| exe.parent().map(Path::to_path_buf))
        {
            candidates.push(exe_dir.join(SEA_G2P_DICT_FILE));
        }
        if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
            && !xdg.is_empty()
        {
            candidates.push(PathBuf::from(xdg).join("sea-g2p").join(SEA_G2P_DICT_FILE));
        }
        if let Some(home) = std::env::home_dir() {
            candidates.push(home.join(".cache").join("sea-g2p").join(SEA_G2P_DICT_FILE));
        }
        if let Ok(local_app) = std::env::var("LOCALAPPDATA")
            && !local_app.is_empty()
        {
            candidates.push(PathBuf::from(local_app).join("sea-g2p").join(SEA_G2P_DICT_FILE));
        }
        for candidate in candidates {
            if candidate.is_file() {
                return Ok(candidate);
            }
        }

        if let Some(py_dict) =
            PYTHON_PROBE.get_or_init(probe_python_sea_g2p).clone().filter(|p| p.is_file())
        {
            return Ok(py_dict);
        }

        Err(Error::not_found(format!(
            "Vietnamese (`--lang vi`) requires `{SEA_G2P_DICT_FILE}`: place `{SEA_G2P_DICT_FILE}` \
             in the model directory, set `SEA_G2P_DICT=/path/to/{SEA_G2P_DICT_FILE}`, or pass \
             pre-phonemized IPA text with `--lang none`"
        )))
    }

    fn global_pipeline() -> Result<&'static ViPipeline> {
        if let Some(pipe) = GLOBAL_PIPELINE.get() {
            return Ok(pipe);
        }
        let dict_path = locate_dict()?;
        let pipe = ViPipeline::open(&dict_path)?;
        Ok(GLOBAL_PIPELINE.get_or_init(|| pipe))
    }

    pub fn ensure_ready() -> Result<()> {
        global_pipeline().map(|_| ())
    }

    pub fn phonemize_vi(text: &str, rules: Rules) -> Result<String> {
        Ok(global_pipeline()?.phonemize(text, rules))
    }

    #[cfg(test)]
    pub(crate) mod tests {
        use super::*;

        /// Build a self-contained binary `SEAP` v2 dictionary so unit tests exercise the real
        /// `sea-g2p-rs` normalizer and G2P engine without needing the 62 MB production file.
        fn write_mini_seap_dict(path: &Path) {
            let merged_entries: &[(&str, &str)] = &[
                ("ba", "bˈaː"),
                ("bằng", "bˈa2ŋ"),
                ("bốn", "bˈoɜn"),
                ("chào", "tʃˈaː2w"),
                ("chín", "tʃˈiɜn"),
                ("cộng", "kˈo6ŋ"),
                ("dev", "<en>dˈɛv"),
                ("giờ", "zˈəː2"),
                ("hai", "hˈaːj"),
                ("hôm", "hˈom"),
                ("họp", "hˈɔ6p"),
                ("không", "xˌoŋ"),
                ("là", "lˌaː2"),
                ("lúc", "lˌuɜc"),
                ("lịch", "lˈi6c"),
                ("mười", "mˈyə2j"),
                ("mươi", "mˈyəj"),
                ("một", "mˈo6t̪"),
                ("nay", "nˈaj"),
                ("nghìn", "ŋˈi2n"),
                ("ngày", "ŋˈa2j"),
                ("nhé", "ɲˈɛɜ"),
                ("năm", "nˈam"),
                ("phút", "fˈuɜt̪"),
                ("sáu", "sˈaɜw"),
                ("sáng", "sˈaːɜŋ"),
                ("team", "<en>tˈiːm"),
                ("the", "<en>ðə"),
                ("tháng", "tˈaːɜŋ"),
                ("trăm", "tʃˈam"),
                ("việt", "vˈiɛ6t̪"),
                ("với", "vˌəːɜj"),
                ("xin", "sˈin"),
                ("đặt", "ɗˈa6t̪"),
            ];
            let common_entries: &[(&str, &str, &str)] = &[
                ("can", "kˈaːn", "<en>kˈæn"),
                ("do", "zˈɔ", "<en>dˈuː"),
                ("i", "ˈi", "<en>ˈaɪ"),
                ("it", "ˈit̪", "<en>ˈɪt"),
                ("nam", "nˈaːm", "<en>nˈæm"),
            ];

            let mut sorted_merged = merged_entries.to_vec();
            sorted_merged.sort_by(|a, b| a.0.cmp(b.0));
            let mut sorted_common = common_entries.to_vec();
            sorted_common.sort_by(|a, b| a.0.cmp(b.0));

            let mut pool_map = std::collections::HashMap::<&'static str, u32>::new();
            let mut pool_bytes = Vec::<u8>::new();
            let mut string_offsets = Vec::<u32>::new();

            let mut intern = |s: &'static str| -> u32 {
                if let Some(&id) = pool_map.get(s) {
                    return id;
                }
                let id = string_offsets.len() as u32;
                let offset = pool_bytes.len() as u32;
                pool_bytes.extend_from_slice(s.as_bytes());
                pool_bytes.push(0);
                string_offsets.push(offset);
                pool_map.insert(s, id);
                id
            };

            let merged_ids: Vec<(u32, u32)> =
                sorted_merged.iter().map(|&(w, p)| (intern(w), intern(p))).collect();
            let common_ids: Vec<(u32, u32, u32)> = sorted_common
                .iter()
                .map(|&(w, vi, en)| (intern(w), intern(vi), intern(en)))
                .collect();

            let header_size = 48usize;
            let string_offsets_pos = header_size + pool_bytes.len();
            let merged_pos = string_offsets_pos + string_offsets.len() * 4;
            let common_pos = merged_pos + merged_ids.len() * 8;
            let sections_pos = common_pos + common_ids.len() * 12;

            let mut buf = Vec::with_capacity(sections_pos);
            buf.extend_from_slice(b"SEAP");
            buf.extend_from_slice(&2u32.to_le_bytes());
            buf.extend_from_slice(&(string_offsets.len() as u32).to_le_bytes());
            buf.extend_from_slice(&(merged_ids.len() as u32).to_le_bytes());
            buf.extend_from_slice(&(common_ids.len() as u32).to_le_bytes());
            buf.extend_from_slice(&(string_offsets_pos as u32).to_le_bytes());
            buf.extend_from_slice(&(merged_pos as u32).to_le_bytes());
            buf.extend_from_slice(&(common_pos as u32).to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes()); // section_count
            buf.extend_from_slice(&(sections_pos as u32).to_le_bytes()); // sections_pos
            buf.extend_from_slice(&0u64.to_le_bytes()); // reserved bytes 40..48
            assert_eq!(buf.len(), header_size);

            buf.extend_from_slice(&pool_bytes);
            for off in string_offsets {
                buf.extend_from_slice(&off.to_le_bytes());
            }
            for (w, p) in merged_ids {
                buf.extend_from_slice(&w.to_le_bytes());
                buf.extend_from_slice(&p.to_le_bytes());
            }
            for (w, vi, en) in common_ids {
                buf.extend_from_slice(&w.to_le_bytes());
                buf.extend_from_slice(&vi.to_le_bytes());
                buf.extend_from_slice(&en.to_le_bytes());
            }
            std::fs::write(path, buf).unwrap();
        }

        #[test]
        fn vi_pipeline_normalizes_numbers_codeswitches_and_strips_leading_punct() {
            let dict_path = std::env::temp_dir().join(format!(
                "ptts-mini-sea-g2p-{}-{:?}.bin",
                std::process::id(),
                std::thread::current().id()
            ));
            write_mini_seap_dict(&dict_path);
            let pipe = ViPipeline::open(&dict_path).unwrap();

            // 1. Vietnamese + English code-switching + time normalization (`9h30`)
            assert_eq!(
                pipe.phonemize("Đặt lịch họp với team dev lúc 9h30 nhé?", Rules::DEFAULT),
                "ɗˈa6t̪ lˈi6c hˈɔ6p vˌəːɜj tˈiːm dˈɛv lˌuɜc tʃˈiɜn zˈəː2 bˈaː mˈyəj fˈuɜt̪ ɲˈɛɜ?"
            );

            // 2. Context disambiguation (`nam` after Vietnamese `việt` vs pure English `I can do it.`)
            assert_eq!(
                pipe.phonemize("... Xin chào Việt Nam!", Rules::DEFAULT),
                "sˈin tʃˈaː2w vˈiɛ6t̪ nˈaːm."
            );
            assert_eq!(pipe.phonemize("I can do it.", Rules::DEFAULT), "ˈaɪ kˈæn dˈuː ˈɪt.");

            // 3. Multi-line + date/math normalization (`1 + 1 = 2`)
            assert_eq!(
                pipe.phonemize("Xin chào Việt Nam!\n1 + 1 = 2", Rules::DEFAULT),
                "sˈin tʃˈaː2w vˈiɛ6t̪ nˈaːm. mˈo6t̪ kˈo6ŋ mˈo6t̪ bˈa2ŋ hˈaːj."
            );

            // 4. `Rules::NONE` skips normalizer rewrites while still phonemizing
            assert_eq!(
                pipe.phonemize("xin chào việt nam!", Rules::NONE),
                "sˈin tʃˈaː2w vˈiɛ6t̪ nˈaːm!"
            );

            // 5. Empty and punctuation-only inputs reduce to empty string
            assert_eq!(pipe.phonemize("", Rules::DEFAULT), "");
            assert_eq!(pipe.phonemize("   \n  ", Rules::DEFAULT), "");
            assert_eq!(pipe.phonemize("...", Rules::DEFAULT), "");
            assert_eq!(pipe.phonemize("?!...", Rules::DEFAULT), "");

            let _ = std::fs::remove_file(&dict_path);
        }

        #[test]
        fn invalid_or_missing_dict_surfaces_typed_errors() {
            let missing = std::env::temp_dir().join("ptts-nonexistent-sea-g2p-dict.bin");
            assert!(matches!(ViPipeline::open(&missing), Err(Error::NotFound(_))));

            let corrupt = std::env::temp_dir().join(format!(
                "ptts-corrupt-sea-g2p-{}-{:?}.bin",
                std::process::id(),
                std::thread::current().id()
            ));
            std::fs::write(&corrupt, b"NOT_A_SEAP_HEADER").unwrap();
            assert!(matches!(ViPipeline::open(&corrupt), Err(Error::InvalidData(_))));
            let _ = std::fs::remove_file(&corrupt);
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod imp {
    use crate::preprocess::Rules;
    use crate::{Error, Result};
    use std::path::Path;

    pub fn register_sea_g2p_dict(_path: impl AsRef<Path>) {}

    pub fn ensure_ready() -> Result<()> {
        Err(Error::unsupported(
            "native Vietnamese G2P (`lang: \"vi\"`) is not supported in WebAssembly because \
             `sea-g2p-rs` memory-maps `sea_g2p.bin`; pre-phonemize text with `sea-g2p` and pass \
             `lang: \"none\"`",
        ))
    }

    pub fn phonemize_vi(_text: &str, _rules: Rules) -> Result<String> {
        ensure_ready().map(|()| String::new())
    }
}

pub use imp::{ensure_ready, phonemize_vi, register_sea_g2p_dict};
