use super::{Adapter, GpuModel, Model};
use anyhow::{Context, Result, ensure};
use std::{
    env, fs,
    io::Write,
    path::{Path, PathBuf},
};

pub(super) fn write(dir: &Path, label: &str, values: &[f32]) -> Result<()> {
    ensure!(
        values.iter().all(|x| x.is_finite()),
        "{label}: non-finite trace"
    );
    let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
    fs::File::create_new(dir.join(format!("{label}.f32")))?.write_all(&bytes)?;
    Ok(())
}

#[test]
#[ignore = "requires an exclusive CUDA device and local GGUF"]
fn export_loop_trace() -> Result<()> {
    let path = PathBuf::from(env::var("STRATA_LOOP_GGUF")?);
    let out = PathBuf::from(env::var("STRATA_LOOP_TRACE_OUTPUT")?);
    let ids: Vec<u32> = serde_json::from_slice(&fs::read(env::var("STRATA_LOOP_TRACE_IDS")?)?)?;
    let depth: usize = env::var("STRATA_LOOP_TRACE_DEPTH")?.parse()?;
    ensure!(
        (1..=1024).contains(&ids.len()) && (1..=3).contains(&depth),
        "invalid trace shape"
    );
    let gguf = crate::gguf::Gguf::open(&path)?;
    let model = Model::load(&gguf)?;
    ensure!(
        ids.iter().all(|&id| (id as usize) < model.cfg.n_vocab),
        "trace token outside vocabulary"
    );
    let gpu = crate::backend::open(Some("cuda"), 0)?;
    let mut engine = if depth == 1 {
        GpuModel::load(&model, gpu, 1024, ids.len(), 512 << 20, 0)?
    } else {
        let bundle = PathBuf::from(env::var("STRATA_TEST_LOOP_ADAPTER")?);
        let adapter = Adapter::load(&bundle, Some(depth))?;
        GpuModel::load_looped(&model, gpu, 1024, ids.len(), 512 << 20, &adapter)?
    };
    engine.short = 0;
    engine.adapt_every = 0;
    fs::create_dir(&out).context("use a new trace directory")?;
    let logits = engine.prefill(&ids)?;
    write(&out, "logits", &logits)?;
    let metadata = serde_json::json!({"depth": depth, "ids": ids, "dtype": "little-endian f32"});
    fs::write(out.join("metadata.json"), serde_json::to_vec(&metadata)?)?;
    Ok(())
}
