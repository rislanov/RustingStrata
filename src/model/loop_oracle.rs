//! Independent scalar GGUF trunk with pinned PyTorch adapters, for short trace comparisons.
use super::{LayerState, Model, State};
use anyhow::{Result, ensure};
use std::{
    env, fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
};

type Rows = Vec<Vec<f32>>;

fn transform(
    child: &mut Child,
    pass: usize,
    layer: i32,
    input: &Rows,
    previous: &Rows,
) -> Result<Rows> {
    let pipe = child.stdin.as_mut().unwrap();
    writeln!(pipe, "{pass} {layer} {}", input.len())?;
    for row in input.iter().chain(previous) {
        ensure!(row.len() == 8192, "invalid HC width");
        pipe.write_all(&row.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    }
    pipe.flush()?;
    let mut bytes = vec![0; input.len() * 8192 * 4];
    child.stdout.as_mut().unwrap().read_exact(&mut bytes)?;
    Ok(bytes
        .chunks_exact(8192 * 4)
        .map(|row| {
            row.as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect()
        })
        .collect())
}

fn layer(model: &Model, il: usize, rows: &mut Rows, state: &mut State) {
    for (pos, row) in rows.iter_mut().enumerate() {
        let (h, inj) = model.hc_read(row, &format!("blk.{il}.hc_attn_"));
        let out = match &mut state.layers[il] {
            LayerState::Recurrent { conv, s } => model.deltanet(il, &h, conv, s),
            LayerState::Attn { k, v, ik } => {
                model.attention(il, &h, k, v, ik, pos, [pos as i32; 4])
            }
        };
        Model::hc_write(row, &out, &inj);
        let (h, inj) = model.hc_read(row, &format!("blk.{il}.hc_ffn_"));
        Model::hc_write(row, &model.moe(il, &h), &inj);
    }
}

fn save(out: &Path, name: String, values: &[f32]) -> Result<()> {
    ensure!(
        values.iter().all(|x| x.is_finite()),
        "non-finite scalar {name}"
    );
    fs::File::create_new(out.join(format!("{name}.f32")))?.write_all(
        &values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    Ok(())
}

#[test]
#[ignore = "requires the real local GGUF and pinned PyTorch adapter reference"]
fn export_scalar_loop_trace() -> Result<()> {
    let ids: Vec<u32> = serde_json::from_slice(&fs::read(env::var("STRATA_LOOP_TRACE_IDS")?)?)?;
    let depth: usize = env::var("STRATA_LOOP_TRACE_DEPTH")?.parse()?;
    ensure!(
        (1..=1024).contains(&ids.len()) && (1..=3).contains(&depth),
        "invalid trace shape"
    );
    let gguf = crate::gguf::Gguf::open(Path::new(&env::var("STRATA_LOOP_GGUF")?))?;
    let model = Model::load(&gguf)?;
    crate::loop_adapter::validate_trunk(&model.cfg)?;
    ensure!(
        ids.iter().all(|&i| (i as usize) < model.cfg.n_vocab),
        "invalid token ID"
    );
    let out = PathBuf::from(env::var("STRATA_LOOP_TRACE_OUTPUT")?);
    fs::create_dir(&out)?;
    let mut child = if depth > 1 {
        Some(
            Command::new(env::var("STRATA_LOOP_PYTHON")?)
                .arg(
                    Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join("tools/looped_qwen4/gguf_oracle_ops.py"),
                )
                .arg(env::var("STRATA_LOOP_CHECKOUT")?)
                .arg(env::var("STRATA_TEST_LOOP_ADAPTER")?)
                .arg(depth.to_string())
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()?,
        )
    } else {
        None
    };
    let mut state = State::new(&model.cfg);
    let mut rows: Rows = ids.iter().map(|&id| model.embed(id).repeat(4)).collect();
    for il in 0..12 {
        if model.w.layer(il, "ple_key.weight").is_ok() {
            for (&id, row) in ids.iter().zip(&mut rows) {
                let embedding = model.ple_embed(&mut state.ple_prev, id);
                model.ple(il, row, &embedding, &mut state.ple_hist);
            }
        }
        layer(&model, il, &mut rows, &mut state);
    }
    let anchor = rows.clone();
    save(&out, "prelude_exit".into(), rows.last().unwrap())?;
    for pass in 0..depth {
        // Each pass starts a fresh token sequence for its physical core layers.
        let mut core = State::new(&model.cfg);
        let previous = rows.clone();
        if pass > 0 {
            rows = transform(child.as_mut().unwrap(), pass, -1, &anchor, &previous)?;
            save(&out, format!("workspace_{pass}"), rows.last().unwrap())?;
        }
        save(&out, format!("core_entry_{pass}"), rows.last().unwrap())?;
        for il in 12..28 {
            if pass > 0 && matches!(il, 15 | 19 | 23 | 27) {
                save(
                    &out,
                    format!("mixer_input_{il}_{pass}"),
                    rows.last().unwrap(),
                )?;
                rows = transform(child.as_mut().unwrap(), pass, il as i32, &rows, &previous)?;
                save(&out, format!("mixer_{il}_{pass}"), rows.last().unwrap())?;
            }
            layer(&model, il, &mut rows, &mut core);
        }
        save(&out, format!("core_exit_{pass}"), rows.last().unwrap())?;
    }
    for il in 28..40 {
        layer(&model, il, &mut rows, &mut state);
    }
    let last = rows.last().unwrap();
    save(&out, "coda_exit".into(), last)?;
    let (h, _) = model.hc_read(last, "output_hc_");
    let logits = model.mv(&model.w.get("output.weight")?, &h);
    if depth == 1 {
        let mut stock = State::new(&model.cfg);
        let expected = ids
            .iter()
            .map(|&id| model.step(&mut stock, id))
            .last()
            .unwrap();
        ensure!(
            expected == logits,
            "T=1 scalar trace differs from ordinary token-by-token inference"
        );
    }
    save(&out, "logits".into(), &logits)?;
    if let Some(mut child) = child {
        drop(child.stdin.take());
        ensure!(child.wait()?.success(), "PyTorch reference bridge failed");
    }
    fs::write(
        out.join("metadata.json"),
        serde_json::to_vec(&serde_json::json!({
            "depth": depth, "ids": ids, "precision": "scalar GGUF trunk, FP32 states and PyTorch adapters"
        }))?,
    )?;
    Ok(())
}
