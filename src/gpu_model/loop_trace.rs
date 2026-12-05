use super::{Adapter, GpuModel, Model};
use super::{Ffn, Layer, LoopState, Mixer};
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

fn visit_allocations(layer: &Layer) -> (Vec<u64>, Vec<u64>, Option<u64>) {
    let mut weights = Vec::new();
    for h in layer.hc.as_ref().expect("Qwen4 hyper-connections") {
        weights.extend([h.norm.ptr, h.down.ptr, h.up.ptr]);
        weights.extend(h.inject.iter().map(|t| t.ptr));
    }
    let Ffn::Moe {
        router,
        shared: Some(shared),
    } = &layer.ffn
    else {
        panic!("expected Qwen4 MoE")
    };
    weights.extend([router.ptr, shared.gate.ptr, shared.up.ptr, shared.down.ptr]);
    weights.extend(shared.gate_inp.iter().map(|t| t.ptr));
    match &layer.mixer {
        Mixer::Attn {
            q,
            k,
            v,
            qn,
            kn,
            o,
            kc,
            vc,
            qsa: Some(idx),
            ..
        } => {
            weights.extend([
                q.ptr, k.ptr, v.ptr, qn.ptr, kn.ptr, o.ptr, idx.kp.ptr, idx.qp.ptr, idx.kn.ptr,
                idx.qn.ptr,
            ]);
            (
                weights,
                vec![kc[0].addr(), vc[0].addr(), idx.pool[0].addr()],
                Some(idx.ring),
            )
        }
        Mixer::Delta {
            qkv,
            gate,
            beta,
            alpha,
            dt_bias,
            a,
            conv_w,
            norm,
            out,
            conv,
            s,
            ..
        } => {
            weights.extend([
                qkv.ptr,
                gate.ptr,
                beta.ptr,
                alpha.ptr,
                dt_bias.ptr,
                a.ptr,
                conv_w.ptr,
                norm.ptr,
                out.ptr,
            ]);
            (weights, vec![conv[0].addr(), s[0].addr()], None)
        }
        _ => panic!("expected DeltaNet or QSA"),
    }
}

fn check_ownership(engine: &GpuModel, depth: usize) {
    let mut states = std::collections::HashSet::new();
    let mut rings = std::collections::HashSet::new();
    assert_eq!(engine.layers.len(), 40 + (depth - 1) * 16);
    for logical in 0..engine.layers.len() {
        let (physical, pass) = LoopState::visit(depth, logical);
        let (weights, mutable, ring) = visit_allocations(&engine.layers[logical]);
        if pass > 0 {
            assert_eq!(
                weights,
                visit_allocations(&engine.layers[physical]).0,
                "duplicated layer {physical} weights at pass {pass}"
            );
        }
        assert!(
            mutable.into_iter().all(|ptr| states.insert(ptr)),
            "aliased state at {logical}"
        );
        if let Some(offset) = ring {
            assert!(rings.insert(offset), "aliased QSA ring offset at {logical}");
        }
    }
    if let Some(memory) = engine.loop_memory() {
        let attn = (10 + 4 * (depth - 1)) as u64;
        let delta = (30 + 12 * (depth - 1)) as u64;
        assert_eq!(
            memory["kv_bytes"].as_u64(),
            Some(attn * 1024 * 2 * 2 * 256 * 2)
        );
        assert_eq!(
            memory["gdn_bytes"].as_u64(),
            Some(delta * 32 * 128 * 128 * 4)
        );
        assert_eq!(memory["conv_bytes"].as_u64(), Some(delta * 3 * 8192 * 4));
    } else {
        assert_eq!(depth, 1);
    }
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
    check_ownership(&engine, depth);
    fs::create_dir(&out).context("use a new trace directory")?;
    let logits = engine.prefill(&ids)?;
    write(&out, "logits", &logits)?;
    let metadata = serde_json::json!({"depth": depth, "ids": ids, "dtype": "little-endian f32"});
    fs::write(out.join("metadata.json"), serde_json::to_vec(&metadata)?)?;
    Ok(())
}
