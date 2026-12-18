use anyhow::{Context, Result};
use llama_cpp_2::LlamaBackendDeviceType;
use llama_cpp_2::context::params::KvCacheType;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::model::params::LlamaModelParams;
use tracing::info;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;

#[derive(Clone, Default)]
pub struct LlmInferenceOptions {
    pub temperature: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub clear_kv: bool,
    pub preserve_shared_prefix: bool,
    pub cancel: Option<Arc<AtomicBool>>,
}

pub struct LlmResponse {
    pub stop_reason: &'static str,
    pub response: String,
    pub prompt_tokens: u32,
    pub gen_tokens: u32,
    pub prompt_eval_ms: f64,
    pub gen_ms: f64,
}

pub struct LlmRequest {
    pub prompt: String,
    pub json: bool,
    pub max_tokens: Option<usize>,
    pub options: LlmInferenceOptions,
    pub stream: Option<mpsc::Sender<String>>,
    pub reply: mpsc::Sender<LlmResponse>,
}

pub enum EngineBackend {
    Local {
        tx: mpsc::Sender<LlmRequest>,
    },
    Mlx {
        tx: mpsc::Sender<LlmRequest>,
    },
    Http {
        api_url: String,
        api_key: Option<String>,
        model_name: String,
    },
    Rust {
        transformer: std::sync::Arc<crate::rust_llama::Transformer>,
        tokenizer: std::sync::Arc<crate::rust_llama::Tokenizer>,
    },
}

pub struct LlmEngine {
    backend: EngineBackend,
}

impl LlmEngine {
    pub fn new(config: &crate::manifest::ModelConfig) -> Result<Self> {
        let provider = config.provider.as_deref().unwrap_or("nanos-llama");

        match provider {
            "nanos-llama" | "nanos-lamma" | "nanos-cpu" | "nanos-hybrid" | "local" | "local-cpu" | "local-hybrid" => {
                let model_path = config.path.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("Local GGUF model path is required when provider is local/llama")
                })?;
                let context_window = config.context_window;
                anyhow::ensure!(context_window >= 2, "Context window must contain at least two tokens");

                let (tx, rx) = mpsc::channel::<LlmRequest>();

                let path = model_path.clone();
                let provider_name = provider.to_string();
                info!(
                    "Spawning dedicated LLM background thread for GGUF model: {}...",
                    path
                );
                thread::spawn(move || {
                    load_runtime_backends();
                    let backend = LlamaBackend::init().expect("Failed to initialize llama backend");

                    let discovered_devices: Vec<BackendDeviceSummary> =
                        llama_cpp_2::list_llama_ggml_backend_devices()
                            .into_iter()
                            .map(|d| BackendDeviceSummary {
                                index: d.index,
                                name: d.name,
                                description: d.description,
                                backend: d.backend,
                                memory_total: d.memory_total,
                                device_type: d.device_type,
                            })
                            .collect();
                    for dev in &discovered_devices {
                        info!(
                            "Backend device [{}]: {} ({}, {:?}, {} MiB)",
                            dev.index,
                            dev.description,
                            dev.backend,
                            dev.device_type,
                            dev.memory_total / (1024 * 1024)
                        );
                    }

                    let env_gpu_layers = std::env::var("NANOS_GPU_LAYERS")
                        .ok()
                        .and_then(|s| s.parse::<u32>().ok());
                    let target = select_execution_target(
                        &provider_name,
                        env_gpu_layers,
                        cfg!(target_os = "macos"),
                        &discovered_devices,
                    );
                    let gpu_layers = target.gpu_layers;

                    let mut model_params =
                        LlamaModelParams::default().with_n_gpu_layers(gpu_layers);
                    if gpu_layers > 0 {
                        if let Some(ref device_indices) = target.device_indices {
                            model_params = model_params
                                .with_devices(device_indices)
                                .unwrap_or_else(|_| {
                                    LlamaModelParams::default().with_n_gpu_layers(gpu_layers)
                                });
                        }
                    }
                    let model = LlamaModel::load_from_file(&backend, &path, &model_params)
                        .expect("Failed to load model in background thread");

                    info!(
                        "Background thread: Model loaded on {} ({} GPU layers offloaded).",
                        target.summary, gpu_layers
                    );

                    // ── OPTIMIZATION: Create context ONCE and reuse across requests ──
                    let logical_cpus = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4);
                    let env_threads = std::env::var("NANOS_THREADS")
                        .ok()
                        .and_then(|s| s.parse::<i32>().ok());
                    let (n_cpu_threads, n_cpu_threads_batch) =
                        select_cpu_threads(gpu_layers, logical_cpus, env_threads);
                    let batch_cap: u32 = if gpu_layers > 0 {
                        context_window.min(2048)
                    } else {
                        context_window.min(512)
                    };

                    let mut ctx_params =
                        llama_cpp_2::context::params::LlamaContextParams::default();
                    if let Some(nz) = core::num::NonZeroU32::new(context_window) {
                        ctx_params = ctx_params.with_n_ctx(Some(nz));
                        ctx_params = ctx_params.with_n_batch(batch_cap);
                        ctx_params = ctx_params.with_n_ubatch(batch_cap.min(512));
                    }
                    // Force Flash Attention on GPU/Metal; leave disabled on CPU so ggml uses standard fast CPU kernels.
                    if gpu_layers > 0 {
                        ctx_params = ctx_params.with_flash_attention_policy(1);
                    } else {
                        ctx_params = ctx_params.with_flash_attention_policy(0);
                    }
                    ctx_params = ctx_params.with_n_threads(n_cpu_threads);
                    ctx_params = ctx_params.with_n_threads_batch(n_cpu_threads_batch);
                    // Disable internal perf timing collection to reduce overhead
                    ctx_params = ctx_params.with_no_perf(true);
                    // Use Q8_0 KV cache with Flash Attention on GPU/Metal to halve KV memory bandwidth; F16 on CPU.
                    if gpu_layers > 0 {
                        ctx_params = ctx_params.with_type_k(KvCacheType::Q8_0);
                        ctx_params = ctx_params.with_type_v(KvCacheType::Q8_0);
                    } else {
                        ctx_params = ctx_params.with_type_k(KvCacheType::F16);
                        ctx_params = ctx_params.with_type_v(KvCacheType::F16);
                    }

                    let mut ctx = model
                        .new_context(&backend, ctx_params)
                        .expect("Failed to create persistent context");
                    let vocab = model.vocab();

                    // Pre-allocate batch and token decode buffer for zero-alloc generation
                    let mut batch =
                        llama_cpp_2::llama_batch::LlamaBatch::new(batch_cap as usize, 1);
                    let mut prev_tokens: Vec<llama_cpp_2::token::LlamaToken> = Vec::new();
                    let mut piece_buf: Vec<u8> = Vec::with_capacity(64);
                    let mut last_was_json = false;
                    let mut last_generation_aborted = false;
                    let mut turns_since_full_reset: u32 = 0;

                    info!(
                        "Background thread: Persistent context created (ctx={}, batch={}, threads={}/{}, flash_attn={}, kv={}).",
                        context_window,
                        batch_cap,
                        n_cpu_threads,
                        n_cpu_threads_batch,
                        if gpu_layers > 0 { "enabled" } else { "cpu-standard" },
                        if gpu_layers > 0 { "Q8_0" } else { "F16" }
                    );

                    // Touch mmap'd weight tensors once at startup so the first user query skips disk page faults.
                    let warm_tokens = vocab.tokenize(b"hi", true, true);
                    if let Some(&first_tok) = warm_tokens.first() {
                        batch.clear();
                        if batch.add(first_tok, 0, &[0], false).is_ok() {
                            let _ = ctx.decode(&mut batch);
                        }
                        batch.clear();
                        ctx.clear_kv_cache();
                    }

                    for req in rx {
                        let is_cancelled = || {
                            req.options
                                .cancel
                                .as_ref()
                                .is_some_and(|flag| flag.load(Ordering::Relaxed))
                        };

                        // Explicit KV cache clear / unload request (keep_alive: 0 or reset): free KV state immediately.
                        if req.options.clear_kv && req.prompt.is_empty() {
                            ctx.clear_kv_cache();
                            prev_tokens.clear();
                            turns_since_full_reset = 0;
                            last_was_json = false;
                            last_generation_aborted = false;
                            let _ = req.reply.send(LlmResponse {
                                stop_reason: "unload",
                                response: String::new(),
                                prompt_tokens: 0,
                                gen_tokens: 0,
                                prompt_eval_ms: 0.0,
                                gen_ms: 0.0,
                            });
                            continue;
                        }

                        if is_cancelled() {
                            ctx.clear_kv_cache();
                            prev_tokens.clear();
                            turns_since_full_reset = 0;
                            last_generation_aborted = true;
                            let _ = req.reply.send(LlmResponse {
                                stop_reason: "cancelled",
                                response: String::new(),
                                prompt_tokens: 0,
                                gen_tokens: 0,
                                prompt_eval_ms: 0.0,
                                gen_ms: 0.0,
                            });
                            continue;
                        }

                        info!("Background thread: LLM received native prompt from WASM queue.");

                        let all_tokens = vocab.tokenize(req.prompt.as_bytes(), true, true);
                        if all_tokens.is_empty() {
                            ctx.clear_kv_cache();
                            prev_tokens.clear();
                            turns_since_full_reset = 0;
                            last_generation_aborted = true;
                            let _ = req.reply.send(LlmResponse {
                                stop_reason: "error",
                                response: String::new(),
                                prompt_tokens: 0,
                                gen_tokens: 0,
                                prompt_eval_ms: 0.0,
                                gen_ms: 0.0,
                            });
                            continue;
                        }

                        // Use all available context for the prompt and generation.
                        // At least one position must remain for a generated token.
                        let max_prompt_tokens = (context_window as usize).saturating_sub(1);
                        let tokens = if all_tokens.len() > max_prompt_tokens {
                            info!(
                                "Truncating prompt from {} to {} tokens",
                                all_tokens.len(),
                                max_prompt_tokens
                            );
                            &all_tokens[all_tokens.len() - max_prompt_tokens..]
                        } else {
                            &all_tokens[..]
                        };

                        let remaining_cap = remaining_generation_capacity(context_window as usize, tokens.len());
                        let max_gen_tokens = req
                            .max_tokens
                            .map(|limit| limit.min(remaining_cap))
                            .unwrap_or(remaining_cap);

                        // Guard against stale/poisoned KV state across aborts, mode switches, or drifted prompts.
                        let common_prefix = prev_tokens
                            .iter()
                            .zip(tokens.iter())
                            .take(tokens.len().saturating_sub(1))
                            .take_while(|(a, b)| a == b)
                            .count();
                        let force_full_clear = req.options.clear_kv && !req.options.preserve_shared_prefix;
                        let reset_kv = should_reset_kv_cache(
                            force_full_clear,
                            last_generation_aborted,
                            last_was_json,
                            req.json,
                            common_prefix,
                            tokens.len(),
                            turns_since_full_reset,
                        );
                        let start_pos = if !reset_kv
                            && ctx
                                .clear_kv_cache_seq(Some(0), Some(common_prefix as u32), None)
                                .unwrap_or(false)
                        {
                            common_prefix
                        } else {
                            ctx.clear_kv_cache();
                            prev_tokens.clear();
                            turns_since_full_reset = 0;
                            0
                        };

                        let prompt_start = std::time::Instant::now();
                        let suffix = &tokens[start_pos..];
                        let chunk_size = batch_cap as usize;
                        let total_chunks = suffix.chunks(chunk_size).len();
                        let mut eval_failed_or_cancelled = false;
                        for (chunk_idx, chunk) in suffix.chunks(chunk_size).enumerate() {
                            if is_cancelled() {
                                eval_failed_or_cancelled = true;
                                break;
                            }
                            batch.clear();
                            let chunk_start = start_pos + chunk_idx * chunk_size;
                            let is_final_chunk = chunk_idx + 1 == total_chunks;
                            let last_in_chunk = chunk.len() - 1;
                            for (offset, token) in chunk.iter().enumerate() {
                                let pos = (chunk_start + offset) as i32;
                                let is_last = is_final_chunk && offset == last_in_chunk;
                                if batch.add(*token, pos, &[0], is_last).is_err() {
                                    eval_failed_or_cancelled = true;
                                    break;
                                }
                            }
                            if eval_failed_or_cancelled || ctx.decode(&mut batch).is_err() {
                                eval_failed_or_cancelled = true;
                                break;
                            }
                        }
                        let prompt_eval_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;

                        if eval_failed_or_cancelled {
                            let reason = if is_cancelled() { "cancelled" } else { "error" };
                            ctx.clear_kv_cache();
                            prev_tokens.clear();
                            turns_since_full_reset = 0;
                            last_generation_aborted = true;
                            let _ = req.reply.send(LlmResponse {
                                stop_reason: reason,
                                response: String::new(),
                                prompt_tokens: tokens.len() as u32,
                                gen_tokens: 0,
                                prompt_eval_ms,
                                gen_ms: 0.0,
                            });
                            continue;
                        }

                        prev_tokens.clear();
                        prev_tokens.extend_from_slice(tokens);

                        let mut response = String::with_capacity(max_gen_tokens.min(2048) * 8);
                        let mut n_cur = tokens.len() as i32;
                        let mut generated_tokens: usize = 0;
                        let gen_start = std::time::Instant::now();
                        let mut stop_reason = "length";
                        let temp = req.options.temperature.unwrap_or(0.0).clamp(0.0, 1.5);
                        let default_rp = if req.json { 1.06 } else { 1.10 };
                        let repeat_penalty = req
                            .options
                            .repeat_penalty
                            .unwrap_or(default_rp)
                            .clamp(1.0, 1.5);
                        let seed = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| (d.as_nanos() & 0xffff_ffff) as u32)
                            .unwrap_or(42);
                        let mut sampler_chain = Vec::new();
                        if req.json {
                            let grammar = llama_cpp_2::sampling::LlamaSampler::grammar(
                                &model,
                                JSON_PROPOSAL_GRAMMAR,
                                "root",
                            )
                            .expect("Static JSON proposal grammar must be valid");
                            sampler_chain.push(grammar);
                        }
                        if (repeat_penalty - 1.0).abs() >= 0.005 {
                            sampler_chain.push(llama_cpp_2::sampling::LlamaSampler::penalties(
                                vocab.n_tokens(),
                                if req.json { 64 } else { 192 },
                                repeat_penalty,
                                0.0,
                                0.0,
                            ));
                        }
                        if temp > 0.01 {
                            sampler_chain.push(llama_cpp_2::sampling::LlamaSampler::top_k(32));
                            sampler_chain.push(llama_cpp_2::sampling::LlamaSampler::top_p(0.90, 1));
                            sampler_chain.push(llama_cpp_2::sampling::LlamaSampler::temp(temp));
                            sampler_chain.push(llama_cpp_2::sampling::LlamaSampler::dist(seed));
                        } else {
                            sampler_chain.push(llama_cpp_2::sampling::LlamaSampler::greedy());
                        }
                        let mut sampler = Some(llama_cpp_2::sampling::LlamaSampler::chain_simple(
                            sampler_chain,
                        ));

                        // ── GENERATION LOOP: Maximum throughput path ──
                        piece_buf.clear();
                        while generated_tokens < max_gen_tokens {
                            if is_cancelled() {
                                stop_reason = "cancelled";
                                break;
                            }
                            let logit_idx = batch.n_tokens() - 1;
                            let logits = ctx.logits_ith(logit_idx);
                            let best_id = match sampler.as_mut() {
                                Some(sampler) => {
                                    if logits.first().is_some_and(|v| v.is_nan()) {
                                        info!("NaN logit detected — aborting generation");
                                        stop_reason = "error";
                                        break;
                                    }
                                    sampler.sample(&ctx, logit_idx)
                                }
                                None => {
                                    let best_idx = argmax(logits);
                                    if logits[best_idx].is_nan() {
                                        info!("NaN logit detected — aborting generation");
                                        stop_reason = "error";
                                        break;
                                    }
                                    llama_cpp_2::token::LlamaToken::new(best_idx as i32)
                                }
                            };

                            if vocab.is_eog(best_id) {
                                stop_reason = "stop";
                                break;
                            }

                            // Zero-alloc detokenize with UTF-8 boundary buffering
                            vocab.token_to_piece_into(best_id, &mut piece_buf, true, None);
                            let piece = match std::str::from_utf8(&piece_buf) {
                                Ok(s) => {
                                    let out = s.to_string();
                                    piece_buf.clear();
                                    out
                                }
                                Err(e) => {
                                    let valid_up_to = e.valid_up_to();
                                    let out = if valid_up_to > 0 {
                                        let s = std::str::from_utf8(&piece_buf[..valid_up_to])
                                            .unwrap_or("")
                                            .to_string();
                                        piece_buf.drain(..valid_up_to);
                                        s
                                    } else {
                                        String::new()
                                    };
                                    out
                                }
                            };
                            if let Some(stream_tx) = &req.stream {
                                if !piece.is_empty() && stream_tx.send(piece.clone()).is_err() {
                                    stop_reason = "cancelled";
                                    break;
                                }
                            }
                            response.push_str(&piece);
                            prev_tokens.push(best_id);

                            batch.clear();
                            if batch.add(best_id, n_cur, &[0], true).is_err()
                                || ctx.decode(&mut batch).is_err()
                            {
                                stop_reason = "error";
                                break;
                            }

                            n_cur += 1;
                            generated_tokens += 1;
                        }

                        if stop_reason == "cancelled" || stop_reason == "error" {
                            ctx.clear_kv_cache();
                            prev_tokens.clear();
                            turns_since_full_reset = 0;
                            last_generation_aborted = true;
                        } else {
                            last_generation_aborted = false;
                            last_was_json = req.json;
                            turns_since_full_reset += 1;
                        }

                        let gen_ms = gen_start.elapsed().as_secs_f64() * 1000.0;

                        let _ = req.reply.send(LlmResponse {
                            stop_reason,
                            response,
                            prompt_tokens: tokens.len() as u32,
                            gen_tokens: generated_tokens as u32,
                            prompt_eval_ms,
                            gen_ms,
                        });
                    }
                });

                Ok(Self {
                    backend: EngineBackend::Local { tx },
                })
            }
            "mlx" => {
                // ── MLX Backend: Apple Silicon native JIT-fused Metal inference ──
                // Spawns a persistent Python process that loads the model once and
                // remains active to serve subsequent inferences instantly via JSON over stdio.
                let model_repo = config.model_name.clone().unwrap_or_else(|| {
                    "mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit".to_string()
                });
                info!("MLX backend: starting persistent daemon for repo {}", model_repo);

                let python_bin = if std::path::Path::new("/tmp/venv-mlx/bin/python").exists() {
                    "/tmp/venv-mlx/bin/python"
                } else {
                    "python3"
                };

                let python_script = r#"
import sys, json, time
try:
    from mlx_lm import load, stream_generate
    model_repo = sys.argv[1]
    model, tok = load(model_repo)
    print("READY", flush=True)
    
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        messages = req["messages"]
        max_tokens = req.get("max_tokens", 256)
        
        prompt_str = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_tokens = tok.encode(prompt_str)
        prompt_start = time.time()
        
        tokens_out = []
        first_token_time = None
        gen_start = None
        for chunk in stream_generate(model, tok, prompt=prompt_str, max_tokens=max_tokens):
            if gen_start is None:
                gen_start = time.time()
                first_token_time = gen_start - prompt_start
            text_val = chunk.text if hasattr(chunk, "text") else chunk
            tokens_out.append(text_val)
            sys.stderr.write(text_val)
            sys.stderr.flush()
            
        gen_end = time.time()
        response_text = "".join(tokens_out)
        gen_tokens = len(tok.encode(response_text))
        gen_ms = (gen_end - gen_start) * 1000 if gen_start else 0
        prompt_eval_ms = first_token_time * 1000 if first_token_time else 0
        
        sys.stderr.write("\n")
        sys.stderr.flush()
        
        result = {
            "response": response_text,
            "prompt_tokens": len(prompt_tokens),
            "gen_tokens": gen_tokens,
            "prompt_eval_ms": prompt_eval_ms,
            "gen_ms": gen_ms
        }
        print(json.dumps(result), flush=True)
except Exception as e:
    print(json.dumps({"error": str(e)}), flush=True)
    sys.exit(1)
"#;

                let mut child = std::process::Command::new(python_bin)
                    .args(["-c", python_script, &model_repo])
                    .stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::inherit())
                    .spawn()
                    .context("Failed to spawn MLX inference daemon")?;

                let stdout = child.stdout.take().context("Failed to open MLX daemon stdout")?;
                let stdin = child.stdin.take().context("Failed to open MLX daemon stdin")?;

                let mut reader = std::io::BufReader::new(stdout);
                let mut line = String::new();
                use std::io::BufRead;
                
                // Wait for the READY signal
                loop {
                    line.clear();
                    let n = reader.read_line(&mut line).context("Failed to read ready signal from MLX daemon")?;
                    if n == 0 {
                        return Err(anyhow::anyhow!("MLX daemon exited prematurely during startup"));
                    }
                    let trimmed = line.trim();
                    if trimmed == "READY" {
                        break;
                    }
                    if trimmed.starts_with('{') {
                        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
                            if let Some(err) = val.get("error").and_then(|e| e.as_str()) {
                                return Err(anyhow::anyhow!("MLX daemon startup failed: {}", err));
                            }
                        }
                    }
                }
                
                info!("MLX daemon is READY.");

                let (tx, rx) = mpsc::channel::<LlmRequest>();
                
                std::thread::spawn(move || {
                    let mut reader = reader;
                    let mut stdin = stdin;
                    let mut line = String::new();
                    
                    for req in rx {
                        let messages = parse_chatml_to_json_messages(&req.prompt);
                        let payload = serde_json::json!({
                            "messages": messages,
                            "max_tokens": 256
                        });
                        
                        let payload_str = match serde_json::to_string(&payload) {
                            Ok(s) => s,
                            Err(e) => {
                                let _ = req.reply.send(LlmResponse {
                                    stop_reason: "unknown",
                                    response: format!("Failed to serialize request: {}", e),
                                    prompt_tokens: 0,
                                    gen_tokens: 0,
                                    prompt_eval_ms: 0.0,
                                    gen_ms: 0.0,
                                });
                                continue;
                            }
                        };
                        
                        use std::io::Write;
                        if let Err(e) = writeln!(stdin, "{}", payload_str).and_then(|_| stdin.flush()) {
                            let _ = req.reply.send(LlmResponse {
                                stop_reason: "unknown",
                                response: format!("Failed to write to MLX daemon: {}", e),
                                prompt_tokens: 0,
                                gen_tokens: 0,
                                prompt_eval_ms: 0.0,
                                gen_ms: 0.0,
                            });
                            continue;
                        }
                        
                        let mut response_received = false;
                        while !response_received {
                            line.clear();
                            match reader.read_line(&mut line) {
                                Ok(0) => {
                                    let _ = req.reply.send(LlmResponse {
                                        stop_reason: "unknown",
                                        response: "MLX daemon connection lost".to_string(),
                                        prompt_tokens: 0,
                                        gen_tokens: 0,
                                        prompt_eval_ms: 0.0,
                                        gen_ms: 0.0,
                                    });
                                    return;
                                }
                                Ok(_) => {
                                    let trimmed = line.trim();
                                    if trimmed.starts_with('{') {
                                        if let Ok(result) = serde_json::from_str::<serde_json::Value>(trimmed) {
                                            if let Some(err) = result.get("error").and_then(|e| e.as_str()) {
                                                let _ = req.reply.send(LlmResponse {
                                                    stop_reason: "unknown",
                                                    response: format!("MLX error: {}", err),
                                                    prompt_tokens: 0,
                                                    gen_tokens: 0,
                                                    prompt_eval_ms: 0.0,
                                                    gen_ms: 0.0,
                                                });
                                            } else {
                                                let response_text = result["response"].as_str().unwrap_or("").to_string();
                                                let _ = req.reply.send(LlmResponse {
                                                    stop_reason: "unknown",
                                                    response: response_text,
                                                    prompt_tokens: result["prompt_tokens"].as_u64().unwrap_or(0) as u32,
                                                    gen_tokens: result["gen_tokens"].as_u64().unwrap_or(0) as u32,
                                                    prompt_eval_ms: result["prompt_eval_ms"].as_f64().unwrap_or(0.0),
                                                    gen_ms: result["gen_ms"].as_f64().unwrap_or(0.0),
                                                });
                                            }
                                            response_received = true;
                                        }
                                    }
                                }
                                Err(e) => {
                                    let _ = req.reply.send(LlmResponse {
                                        stop_reason: "unknown",
                                        response: format!("Failed to read from MLX daemon: {}", e),
                                        prompt_tokens: 0,
                                        gen_tokens: 0,
                                        prompt_eval_ms: 0.0,
                                        gen_ms: 0.0,
                                    });
                                    response_received = true;
                                }
                            }
                        }
                    }
                    
                    let _ = child.kill();
                });

                Ok(Self {
                    backend: EngineBackend::Mlx { tx },
                })
            }
            "nanos-rust" | "rust" => {
                let model_path = config.path.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("Rust model path is required when provider is nanos-rust")
                })?;
                
                let model_path_buf = std::path::Path::new(model_path);
                let parent_dir = model_path_buf.parent().unwrap_or_else(|| std::path::Path::new("."));
                let tokenizer_path = parent_dir.join("tokenizer.bin");

                info!("Rust native engine: loading Llama transformer from {}...", model_path);
                let transformer = crate::rust_llama::Transformer::load(model_path)?;
                
                info!("Rust native engine: loading tokenizer from {}...", tokenizer_path.display());
                let tokenizer = crate::rust_llama::Tokenizer::load(&tokenizer_path, transformer.config.vocab_size)?;

                Ok(Self {
                    backend: EngineBackend::Rust {
                        transformer: std::sync::Arc::new(transformer),
                        tokenizer: std::sync::Arc::new(tokenizer),
                    },
                })
            }
            "openai" | "ollama" => {
                let api_url = if provider == "ollama" {
                    config
                        .api_url
                        .clone()
                        .unwrap_or_else(|| "http://localhost:11434/v1".to_string())
                } else {
                    config
                        .api_url
                        .clone()
                        .unwrap_or_else(|| "https://api.openai.com/v1".to_string())
                };

                let model_name = config.model_name.clone().unwrap_or_else(|| {
                    if provider == "ollama" {
                        "qwen2.5-coder:latest".to_string()
                    } else {
                        "gpt-4o-mini".to_string()
                    }
                });

                let api_key = config.api_key.clone();

                Ok(Self {
                    backend: EngineBackend::Http {
                        api_url,
                        api_key,
                        model_name,
                    },
                })
            }
            p => Err(anyhow::anyhow!("Unknown LLM provider: {}", p)),
        }
    }

    pub fn reset_kv_cache(&self) -> Result<()> {
        if let EngineBackend::Local { tx } = &self.backend {
            let (reply_tx, reply_rx) = mpsc::channel();
            tx.send(LlmRequest {
                prompt: String::new(),
                json: false,
                max_tokens: Some(0),
                options: LlmInferenceOptions {
                    clear_kv: true,
                    ..LlmInferenceOptions::default()
                },
                stream: None,
                reply: reply_tx,
            })
            .context("Failed to send KV cache reset request to LLM thread")?;
            let _ = reply_rx.recv();
        }
        Ok(())
    }

    pub fn infer(&self, prompt: &str) -> Result<LlmResponse> {
        self.infer_with_options(prompt, false, None, None)
    }

    pub fn infer_json(&self, prompt: &str) -> Result<LlmResponse> {
        self.infer_with_options(prompt, true, None, None)
    }

    pub fn infer_with_options(
        &self,
        prompt: &str,
        json: bool,
        max_tokens: Option<usize>,
        stream: Option<mpsc::Sender<String>>,
    ) -> Result<LlmResponse> {
        self.infer_with_params(prompt, json, max_tokens, LlmInferenceOptions::default(), stream)
    }

    pub fn infer_with_params(
        &self,
        prompt: &str,
        json: bool,
        max_tokens: Option<usize>,
        options: LlmInferenceOptions,
        stream: Option<mpsc::Sender<String>>,
    ) -> Result<LlmResponse> {
        match &self.backend {
            EngineBackend::Local { tx } => {
                let (reply_tx, reply_rx) = mpsc::channel();
                tx.send(LlmRequest {
                    prompt: prompt.to_string(),
                    json,
                    max_tokens,
                    options,
                    stream,
                    reply: reply_tx,
                })
                .context("Failed to send prompt to LLM thread")?;

                let response = reply_rx
                    .recv()
                    .context("Failed to receive response from LLM thread")?;
                Ok(response)
            }
            EngineBackend::Mlx { tx } => {
                let (reply_tx, reply_rx) = mpsc::channel();
                tx.send(LlmRequest {
                    prompt: prompt.to_string(),
                    json,
                    max_tokens,
                    options,
                    stream,
                    reply: reply_tx,
                })
                .context("Failed to send prompt to MLX daemon thread")?;

                let response = reply_rx
                    .recv()
                    .context("Failed to receive response from MLX daemon thread")?;
                Ok(response)
            }
            EngineBackend::Rust { transformer, tokenizer } => {
                let start_prompt = std::time::Instant::now();
                let mut state = crate::rust_llama::RunState::new(&transformer.config);

                let mut tokens = Vec::new();
                tokens.push(1); // BOS token

                let mut remaining = prompt.to_string();
                if remaining.contains("<|im_start|>") {
                    let messages = parse_chatml_to_json_messages(prompt);
                    let mut cleaned = String::new();
                    if let Some(msg_array) = messages.as_array() {
                        for msg in msg_array {
                            if let Some(content) = msg["content"].as_str() {
                                cleaned.push_str(content);
                                cleaned.push(' ');
                            }
                        }
                    }
                    remaining = cleaned.trim().to_string();
                }

                // Greedy tokenization
                let max_token_len = tokenizer.max_token_length;
                let mut current_pos = 0;
                while current_pos < remaining.len() {
                     let mut best_token = None;
                     let mut best_len = 0;

                     for len in (1..=std::cmp::min(max_token_len, remaining.len() - current_pos)).rev() {
                         let substr = &remaining[current_pos .. current_pos + len];
                         if let Some(&pos) = tokenizer.vocab_map.get(substr) {
                             best_token = Some(pos);
                             best_len = len;
                             break;
                         }
                     }

                    if let Some(tok_id) = best_token {
                        tokens.push(tok_id);
                        current_pos += best_len;
                    } else {
                        current_pos += 1;
                    }
                }

                let prompt_eval_ms = start_prompt.elapsed().as_secs_f64() * 1000.0;
                
                let mut response = String::new();
                let start_gen = std::time::Instant::now();
                let mut gen_tokens = 0;

                let mut next_token = 1;
                let mut pos = 0;
                for &t in &tokens {
                    transformer.forward(t, pos, &mut state);
                    next_token = t;
                    pos += 1;
                }

                let max_gen_tokens = 128;
                let mut prev_token = next_token;
                
                for _ in 0..max_gen_tokens {
                    transformer.forward(next_token, pos, &mut state);
                    pos += 1;

                    let best_idx = argmax(&state.logits);

                    if best_idx == 2 || pos >= transformer.config.seq_len {
                        break;
                    }

                    let piece = tokenizer.decode(prev_token, best_idx);
                    print!("{}", piece);
                    std::io::Write::flush(&mut std::io::stdout()).unwrap();
                    response.push_str(&piece);
                    
                    prev_token = next_token;
                    next_token = best_idx;
                    gen_tokens += 1;
                }
                println!();

                let gen_ms = start_gen.elapsed().as_secs_f64() * 1000.0;

                Ok(LlmResponse {
                    stop_reason: "unknown",
                    response,
                    prompt_tokens: tokens.len() as u32,
                    gen_tokens,
                    prompt_eval_ms,
                    gen_ms,
                })
            }
            EngineBackend::Http {
                api_url,
                api_key,
                model_name,
            } => {
                info!(
                    "Sending API request to {} for model {}...",
                    api_url, model_name
                );
                let payload = serde_json::json!({
                    "model": model_name,
                    "messages": parse_chatml_to_json_messages(prompt),
                    "temperature": 0.0
                });

                let mut request = ureq::post(&format!("{}/chat/completions", api_url))
                    .set("Content-Type", "application/json");

                if let Some(key) = api_key {
                    request = request.set("Authorization", &format!("Bearer {}", key));
                }

                let res = request.send_json(payload)?;
                let res_json: serde_json::Value = res.into_json()?;

                let text = res_json["choices"][0]["message"]["content"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("Invalid response format: {:?}", res_json))?
                    .to_string();

                let prompt_tokens = res_json["usage"]["prompt_tokens"]
                    .as_u64()
                    .unwrap_or(prompt.len() as u64 / 4) as u32;
                let completion_tokens = res_json["usage"]["completion_tokens"]
                    .as_u64()
                    .unwrap_or(text.len() as u64 / 4)
                    as u32;

                // Stream to stdout for parity with local GGUF
                println!("{}", text);

                Ok(LlmResponse {
                    stop_reason: "unknown",
                    response: text,
                    prompt_tokens,
                    gen_tokens: completion_tokens,
                    prompt_eval_ms: 0.0,
                    gen_ms: 0.0,
                })
            }
        }
    }
}

fn parse_chatml_to_json_messages(prompt: &str) -> serde_json::Value {
    let mut messages = Vec::new();
    let mut remaining = prompt;

    while let Some(start_idx) = remaining.find("<|im_start|>") {
        let content_start = start_idx + "<|im_start|>".len();
        if let Some(end_idx) = remaining[content_start..].find("<|im_end|>") {
            let block = &remaining[content_start..content_start + end_idx];
            if let Some(newline_idx) = block.find('\n') {
                let raw_role = block[..newline_idx].trim();
                let content = block[newline_idx + 1..].trim();

                let role = if raw_role.starts_with("system") {
                    "system"
                } else if raw_role.starts_with("user") {
                    "user"
                } else if raw_role.starts_with("assistant") {
                    "assistant"
                } else {
                    raw_role
                };

                messages.push(serde_json::json!({
                    "role": role,
                    "content": content
                }));
            }
            remaining = &remaining[content_start + end_idx + "<|im_end|>".len()..];
        } else {
            break;
        }
    }

    if messages.is_empty() {
        serde_json::json!([
            {
                "role": "user",
                "content": prompt
            }
        ])
    } else {
        serde_json::json!(messages)
    }
}

#[inline(always)]
fn argmax(slice: &[f32]) -> usize {
    let chunks = slice.chunks_exact(8);
    let remainder = chunks.remainder();
    
    let mut max_val = [f32::NEG_INFINITY; 8];
    let mut max_idx = [0usize; 8];
    
    for (chunk_idx, chunk) in chunks.enumerate() {
        let base_idx = chunk_idx * 8;
        for j in 0..8 {
            let val = chunk[j];
            if val > max_val[j] {
                max_val[j] = val;
                max_idx[j] = base_idx + j;
            }
        }
    }
    
    let mut best_idx = 0usize;
    let mut best_logit = f32::NEG_INFINITY;
    for j in 0..8 {
        if max_val[j] > best_logit {
            best_logit = max_val[j];
            best_idx = max_idx[j];
        }
    }
    
    let base_idx = slice.len() - remainder.len();
    for (j, &val) in remainder.iter().enumerate() {
        if val > best_logit {
            best_logit = val;
            best_idx = base_idx + j;
        }
    }
    
    best_idx
}

const MIN_DEDICATED_GPU_MIB: usize = 1024;
const FULL_OFFLOAD_GPU_MIB: usize = 1800;

#[derive(Debug, Clone, PartialEq, Eq)]
struct BackendDeviceSummary {
    index: usize,
    name: String,
    description: String,
    backend: String,
    memory_total: usize,
    device_type: LlamaBackendDeviceType,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ExecutionTarget {
    gpu_layers: u32,
    device_indices: Option<Vec<usize>>,
    summary: String,
}

fn load_runtime_backends() {
    #[cfg(feature = "dynamic-backends")]
    {
        static LOAD_ONCE: std::sync::Once = std::sync::Once::new();
        LOAD_ONCE.call_once(|| {
            if let Ok(exe) = std::env::current_exe() {
                if let Some(dir) = exe.parent() {
                    llama_cpp_2::llama_backend::load_backends_from_path(dir);
                }
            }
            llama_cpp_2::llama_backend::load_backends();
        });
    }
}

fn select_execution_target(
    provider: &str,
    env_gpu_layers: Option<u32>,
    is_macos: bool,
    devices: &[BackendDeviceSummary],
) -> ExecutionTarget {
    let is_cpu = provider == "nanos-cpu" || provider == "local-cpu";
    let is_hybrid = provider == "nanos-hybrid" || provider == "local-hybrid";
    if is_cpu || env_gpu_layers == Some(0) {
        return ExecutionTarget {
            gpu_layers: 0,
            device_indices: None,
            summary: "CPU (forced)".to_string(),
        };
    }
    if is_hybrid && is_macos {
        return ExecutionTarget {
            gpu_layers: env_gpu_layers.unwrap_or(12),
            device_indices: None,
            summary: "Apple Metal (hybrid)".to_string(),
        };
    }
    if is_macos {
        return ExecutionTarget {
            gpu_layers: env_gpu_layers.unwrap_or(99),
            device_indices: None,
            summary: "Apple Metal".to_string(),
        };
    }

    let min_bytes = MIN_DEDICATED_GPU_MIB * 1024 * 1024;
    let full_bytes = FULL_OFFLOAD_GPU_MIB * 1024 * 1024;
    if let Some(dev) = devices
        .iter()
        .filter(|d| d.device_type == LlamaBackendDeviceType::Gpu && d.memory_total >= min_bytes)
        .max_by_key(|d| {
            let backend_rank = if d.backend.eq_ignore_ascii_case("CUDA") {
                2u8
            } else if d.backend.eq_ignore_ascii_case("Vulkan") {
                1u8
            } else {
                0u8
            };
            (backend_rank, d.memory_total)
        })
    {
        let auto_layers = if dev.memory_total >= full_bytes { 99 } else { 14 };
        let gpu_layers = env_gpu_layers.unwrap_or(auto_layers);
        let label = if dev.description.trim().is_empty() {
            dev.name.as_str()
        } else {
            dev.description.as_str()
        };
        return ExecutionTarget {
            gpu_layers,
            device_indices: Some(vec![dev.index]),
            summary: format!(
                "{} ({}, {} MiB)",
                label,
                dev.backend,
                dev.memory_total / (1024 * 1024)
            ),
        };
    }

    ExecutionTarget {
        gpu_layers: 0,
        device_indices: None,
        summary: "CPU (no qualifying dedicated GPU)".to_string(),
    }
}

fn select_cpu_threads(
    gpu_layers: u32,
    logical_cpus: usize,
    env_threads: Option<i32>,
) -> (i32, i32) {
    if let Some(forced) = env_threads {
        let clamped = forced.max(1);
        return (clamped, clamped);
    }
    let logical = (logical_cpus.max(1)) as i32;
    if gpu_layers > 0 {
        if gpu_layers < 28 {
            return ((logical / 2).clamp(2, 4), logical.clamp(4, 8));
        }
        return (2, 2);
    }
    let decode = if logical <= 4 {
        logical
    } else {
        (logical / 2).clamp(4, 8)
    };
    let batch = logical.clamp(2, 8);
    (decode, batch)
}

fn remaining_generation_capacity(context_size: usize, prompt_size: usize) -> usize {
    context_size.saturating_sub(prompt_size)
}

fn should_reset_kv_cache(
    force_clear: bool,
    prev_aborted: bool,
    prev_json: bool,
    next_json: bool,
    common_prefix: usize,
    next_prompt_len: usize,
    turns_since_reset: u32,
) -> bool {
    force_clear
        || prev_aborted
        || prev_json != next_json
        || turns_since_reset >= 8
        || common_prefix < 256
        || common_prefix >= next_prompt_len
}

#[cfg(test)]
mod generation_budget_tests {
    use super::{
        BackendDeviceSummary, LlamaBackendDeviceType, remaining_generation_capacity,
        select_cpu_threads, select_execution_target, should_reset_kv_cache,
    };

    #[test]
    fn generation_uses_all_remaining_context() {
        assert_eq!(remaining_generation_capacity(8192, 1000), 7192);
        assert_eq!(remaining_generation_capacity(8192, 8191), 1);
        assert_eq!(remaining_generation_capacity(8192, 8192), 0);
        assert_eq!(remaining_generation_capacity(8192, 9000), 0);
    }

    #[test]
    fn skips_small_igpu_and_selects_dedicated_gpu_when_present() {
        let igpu_only = vec![BackendDeviceSummary {
            index: 0,
            name: "Vulkan0".to_string(),
            description: "Intel(R) UHD Graphics".to_string(),
            backend: "Vulkan".to_string(),
            memory_total: 128 * 1024 * 1024,
            device_type: LlamaBackendDeviceType::IntegratedGpu,
        }];
        let cpu_target = select_execution_target("nanos-llama", None, false, &igpu_only);
        assert_eq!(cpu_target.gpu_layers, 0);
        assert_eq!(cpu_target.device_indices, None);

        let dual_gpu = vec![
            igpu_only[0].clone(),
            BackendDeviceSummary {
                index: 1,
                name: "Vulkan1".to_string(),
                description: "NVIDIA GeForce RTX 3050".to_string(),
                backend: "Vulkan".to_string(),
                memory_total: 4096 * 1024 * 1024,
                device_type: LlamaBackendDeviceType::Gpu,
            },
        ];
        let gpu_target = select_execution_target("nanos-llama", None, false, &dual_gpu);
        assert_eq!(gpu_target.gpu_layers, 99);
        assert_eq!(gpu_target.device_indices, Some(vec![1]));
    }

    #[test]
    fn prefers_cuda_over_vulkan_on_same_system() {
        let devices = vec![
            BackendDeviceSummary {
                index: 0,
                name: "Vulkan0".to_string(),
                description: "NVIDIA RTX 4060".to_string(),
                backend: "Vulkan".to_string(),
                memory_total: 8192 * 1024 * 1024,
                device_type: LlamaBackendDeviceType::Gpu,
            },
            BackendDeviceSummary {
                index: 1,
                name: "CUDA0".to_string(),
                description: "NVIDIA RTX 4060".to_string(),
                backend: "CUDA".to_string(),
                memory_total: 8192 * 1024 * 1024,
                device_type: LlamaBackendDeviceType::Gpu,
            },
        ];
        let target = select_execution_target("nanos-llama", None, false, &devices);
        assert_eq!(target.device_indices, Some(vec![1]));
        assert_eq!(target.gpu_layers, 99);
    }

    #[test]
    fn cpu_threads_scale_sensibly_without_starving_linux_or_windows() {
        assert_eq!(select_cpu_threads(0, 4, None), (4, 4));
        assert_eq!(select_cpu_threads(0, 8, None), (4, 8));
        assert_eq!(select_cpu_threads(0, 12, None), (6, 8));
        assert_eq!(select_cpu_threads(0, 16, None), (8, 8));
        assert_eq!(select_cpu_threads(14, 12, None), (4, 8));
        assert_eq!(select_cpu_threads(99, 12, None), (2, 2));
        assert_eq!(select_cpu_threads(0, 12, Some(5)), (5, 5));
    }

    #[test]
    fn kv_cache_resets_on_abort_mode_switch_drift_or_turn_threshold() {
        assert!(!should_reset_kv_cache(false, false, false, false, 300, 500, 0));
        assert!(!should_reset_kv_cache(false, false, false, false, 300, 500, 7));
        assert!(should_reset_kv_cache(true, false, false, false, 300, 500, 1));
        assert!(should_reset_kv_cache(false, true, false, false, 300, 500, 1));
        assert!(should_reset_kv_cache(false, false, false, true, 300, 500, 1));
        assert!(should_reset_kv_cache(false, false, false, false, 120, 500, 1));
        assert!(should_reset_kv_cache(false, false, false, false, 500, 500, 1));
        assert!(should_reset_kv_cache(false, false, false, false, 300, 500, 8));
    }
}

const JSON_PROPOSAL_GRAMMAR: &str = r#"
root ::= "{" ws "\"code\"" ws ":" ws string ws "," ws "\"explanation\"" ws ":" ws string ws "}" ws
string ::= "\"" ([^"\\\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))* "\""
ws ::= [ \t\n\r]*
"#;
