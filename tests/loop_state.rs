use rusting_strata::{
    backend, gguf::Gguf, gpu_model::GpuModel, loop_adapter::Adapter, model::Model,
};
use std::path::PathBuf;

#[test]
#[ignore = "requires exclusive CUDA device, STRATA_LOOP_GGUF and STRATA_LOOP_BUNDLES"]
fn checkpoint_and_reset_reproduce_logits_at_each_depth() -> anyhow::Result<()> {
    let path = PathBuf::from(std::env::var("STRATA_LOOP_GGUF")?);
    let bundles = PathBuf::from(std::env::var("STRATA_LOOP_BUNDLES")?);
    let gguf = Gguf::open(&path)?;
    let model = Model::load(&gguf)?;
    let ids: Vec<u32> = (0..39).map(|i| 100 + (i * 73) % 1024).collect();
    for depth in 1..=3 {
        let gpu = backend::open(Some("cuda"), 0)?;
        let mut engine = if depth == 1 {
            GpuModel::load(&model, gpu, 1024, 16, 512 << 20, 0)?
        } else {
            let dir = bundles.join("sushi").join(format!("default_t{depth}"));
            let adapter = Adapter::load(&dir, Some(depth))?;
            GpuModel::load_looped(&model, gpu, 1024, 16, 512 << 20, &adapter)?
        };
        engine.short = 0;
        engine.adapt_every = 0;
        let first = engine.prefill(&ids)?;
        assert!(first.iter().all(|x| x.is_finite()));
        engine.save_state()?;
        let continuation = engine.step(1234)?;
        engine.step(2345)?;
        engine.restore_state()?;
        assert_eq!(engine.step(1234)?, continuation, "T={depth} checkpoint");
        engine.reset()?;
        assert_eq!(engine.prefill(&ids)?, first, "T={depth} reset");
        assert_eq!(engine.step(1234)?, continuation, "T={depth} decode");
        engine.reset()?;
        engine.prefill(&ids[..16])?;
        assert_eq!(
            engine.prefill(&ids[16..])?,
            first,
            "T={depth} split prefill"
        );
        assert_eq!(engine.step(1234)?, continuation, "T={depth} split decode");

        engine.reset()?;
        let (cold, reused) = engine.prefill_cached(&ids, 16, 32)?;
        assert_eq!(reused, 0, "T={depth} cold cache");
        assert_eq!(cold, first, "T={depth} cold logits");
        let mut branch = ids.clone();
        branch[38] += 1;
        let (warm, reused) = engine.prefill_cached(&branch, 16, 32)?;
        assert_eq!(reused, 32, "T={depth} shared prefix");
        engine.reset()?;
        assert_eq!(engine.prefill(&branch)?, warm, "T={depth} branch logits");
    }
    Ok(())
}
