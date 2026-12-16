use axum::{
    Json, Router,
    body::Body,
    extract::State,
    http::{HeaderName, HeaderValue, Method, Request, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use futures_util::stream;
use nanos::{
    llm::{LlmEngine, LlmInferenceOptions},
    manifest::ModelConfig,
};
use serde::Deserialize;
use serde_json::json;
use std::{
    convert::Infallible,
    env,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc as std_mpsc,
    },
};
use tokio::sync::{Semaphore, mpsc};
use tower_http::cors::CorsLayer;

const MODEL_STANDARD: &str = "qwen2.5-coder:1.5b";
const MODEL_FAST: &str = "qwen2.5-coder:0.5b";
const FILE_STANDARD: &str = "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf";
const FILE_FAST: &str = "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf";

struct AppState {
    engine: LlmEngine,
    active_model: &'static str,
    slot: Arc<Semaphore>,
    waiting: Arc<Semaphore>,
}
#[derive(Deserialize)]
struct Message {
    role: String,
    content: String,
}
#[derive(Deserialize, Default)]
struct ChatOptions {
    num_predict: Option<i64>,
    temperature: Option<f32>,
    repeat_penalty: Option<f32>,
    reset_context: Option<bool>,
}
#[derive(Deserialize)]
struct Chat {
    model: String,
    #[serde(default)]
    messages: Vec<Message>,
    #[serde(default)]
    stream: bool,
    format: Option<serde_json::Value>,
    keep_alive: Option<serde_json::Value>,
    options: Option<ChatOptions>,
}

struct CancelDropGuard(Arc<AtomicBool>);
impl Drop for CancelDropGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

fn is_unload_keep_alive(val: &Option<serde_json::Value>) -> bool {
    match val {
        Some(serde_json::Value::Number(n)) => n.as_f64().is_some_and(|v| v <= 0.0),
        Some(serde_json::Value::String(s)) => {
            let trimmed = s.trim();
            trimmed == "0" || trimmed == "0s" || trimmed == "0m"
        }
        _ => false,
    }
}

fn is_supported_model_name(name: &str) -> bool {
    name == MODEL_STANDARD || name == MODEL_FAST
}

fn detect_total_ram_mib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb / 1024);
            }
        }
        None
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let bytes: u64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
        Some(bytes / (1024 * 1024))
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

fn resolve_context_window(is_macos: bool, env_ctx: Option<u32>, total_ram_mib: Option<u64>) -> u32 {
    if let Some(ctx) = env_ctx {
        return ctx.clamp(2048, 16384);
    }
    if total_ram_mib.is_some_and(|mib| mib > 0 && mib <= 6144) {
        return 4096;
    }
    if is_macos { 8192 } else { 6144 }
}

fn default_model_dir() -> PathBuf {
    env::var_os("NANOS_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            env::var_os("HOME")
                .or_else(|| env::var_os("USERPROFILE"))
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."))
                .join(".nanos")
                .join("models")
        })
}

fn resolve_model_selection(arg1: Option<String>, fast_env: bool, model_dir: &Path) -> (PathBuf, &'static str) {
    if let Some(arg) = arg1.filter(|a| !a.starts_with("--")) {
        let p = PathBuf::from(&arg);
        let is_fast = arg.to_ascii_lowercase().contains("0.5b");
        return (p, if is_fast { MODEL_FAST } else { MODEL_STANDARD });
    }
    let prefer_fast = fast_env || env::args().any(|a| a == "--fast");
    let standard_path = model_dir.join(FILE_STANDARD);
    let fast_path = model_dir.join(FILE_FAST);
    if prefer_fast {
        if fast_path.is_file() {
            return (fast_path, MODEL_FAST);
        }
        return (standard_path, MODEL_STANDARD);
    }
    if standard_path.is_file() {
        (standard_path, MODEL_STANDARD)
    } else if fast_path.is_file() {
        (fast_path, MODEL_FAST)
    } else {
        (standard_path, MODEL_STANDARD)
    }
}

async fn tags(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(json!({"models": [{"name": state.active_model}]}))
}

async fn reset_context(State(state): State<Arc<AppState>>) -> Response {
    let Ok(permit) = state.slot.clone().acquire_owned().await else {
        return (StatusCode::SERVICE_UNAVAILABLE, "Model is unavailable").into_response();
    };
    let active_model = state.active_model;
    let engine = state.clone();
    let _ = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _ = engine.engine.reset_kv_cache();
    })
    .await;
    Json(json!({"model": active_model, "done": true, "done_reason": "unload", "status": "cleared"})).into_response()
}

async fn chat(State(state): State<Arc<AppState>>, Json(body): Json<Chat>) -> Response {
    if !is_supported_model_name(&body.model)
        || body.messages.len() > 100
        || body.messages.iter().any(|m| {
            m.content.len() > 100_000 || !["system", "user", "assistant"].contains(&m.role.as_str())
        })
    {
        return (StatusCode::BAD_REQUEST, "Invalid model or messages").into_response();
    }
    let active_model = state.active_model;
    if is_unload_keep_alive(&body.keep_alive) || body.messages.is_empty() {
        let Ok(permit) = state.slot.clone().acquire_owned().await else {
            return (StatusCode::SERVICE_UNAVAILABLE, "Model is unavailable").into_response();
        };
        let engine = state.clone();
        let _ = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let _ = engine.engine.reset_kv_cache();
        })
        .await;
        return Json(json!({
            "model": active_model,
            "message": {"role": "assistant", "content": ""},
            "done": true,
            "done_reason": "unload"
        }))
        .into_response();
    }
    let Ok(waiting) = state.waiting.clone().try_acquire_owned() else {
        return (StatusCode::TOO_MANY_REQUESTS, "Model is busy").into_response();
    };
    let Ok(permit) = state.slot.clone().acquire_owned().await else {
        return (StatusCode::SERVICE_UNAVAILABLE, "Model is unavailable").into_response();
    };
    drop(waiting);
    let mut prompt = String::new();
    for message in &body.messages {
        prompt.push_str(&format!(
            "<|im_start|>{}\n{}<|im_end|>\n",
            message.role, message.content
        ));
    }
    if body.format.is_some() {
        prompt.push_str("<|im_start|>user\nReturn valid JSON now with keys \"code\" (complete function signature and full body) and \"explanation\" (one concise sentence). Do not output a stub.\n<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>assistant\n");
    let engine = state.clone();
    let structured = body.format.is_some();
    let max_tokens = body
        .options
        .as_ref()
        .and_then(|o| o.num_predict)
        .filter(|&n| n > 0)
        .map(|n| n as usize);
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let infer_options = LlmInferenceOptions {
        temperature: body.options.as_ref().and_then(|o| o.temperature),
        repeat_penalty: body.options.as_ref().and_then(|o| o.repeat_penalty),
        clear_kv: body
            .options
            .as_ref()
            .and_then(|o| o.reset_context)
            .unwrap_or(false),
        preserve_shared_prefix: true,
        cancel: Some(cancel_flag.clone()),
    };

    if body.stream && !structured {
        let (tx, rx) = mpsc::unbounded_channel::<String>();
        let (std_tx, std_rx) = std_mpsc::channel::<String>();
        let forward_tx = tx.clone();
        let forward_handle = std::thread::spawn(move || {
            while let Ok(piece) = std_rx.recv() {
                let line = format!(
                    "{}\n",
                    json!({"model": active_model, "message": {"role": "assistant", "content": piece}, "done": false})
                );
                if forward_tx.send(line).is_err() {
                    break;
                }
            }
        });
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let res = engine.engine.infer_with_params(
                &prompt,
                false,
                max_tokens,
                infer_options,
                Some(std_tx),
            );
            let _ = forward_handle.join();
            match res {
                Ok(reply) if reply.stop_reason != "error" && reply.stop_reason != "cancelled" => {
                    let done_line = format!(
                        "{}\n",
                        json!({"model": active_model, "message": {"role": "assistant", "content": ""}, "done": true, "done_reason": reply.stop_reason, "eval_count": reply.gen_tokens, "prompt_eval_count": reply.prompt_tokens})
                    );
                    let _ = tx.send(done_line);
                }
                _ => {
                    let err_line = format!(
                        "{}\n",
                        json!({"error": "Model generation failed", "done": true})
                    );
                    let _ = tx.send(err_line);
                }
            }
        });
        let stream_guard = CancelDropGuard(cancel_flag);
        let body_stream = stream::unfold((rx, stream_guard), |(mut rx, guard)| async move {
            rx.recv()
                .await
                .map(|chunk| (Ok::<String, Infallible>(chunk), (rx, guard)))
        });
        return (
            [(header::CONTENT_TYPE, "application/x-ndjson")],
            Body::from_stream(body_stream),
        )
            .into_response();
    }

    let _drop_cancel = CancelDropGuard(cancel_flag);
    let result = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        engine
            .engine
            .infer_with_params(&prompt, structured, max_tokens, infer_options, None)
    })
    .await;
    match result {
        Ok(Ok(reply)) => {
            if reply.stop_reason == "error" {
                return (StatusCode::SERVICE_UNAVAILABLE, "Model generation failed")
                    .into_response();
            }
            let reason = reply.stop_reason;
            let response = json!({"model": active_model, "message": {"role": "assistant", "content": reply.response}, "done": true, "done_reason": reason, "eval_count": reply.gen_tokens, "prompt_eval_count": reply.prompt_tokens});
            if body.stream {
                (
                    [(header::CONTENT_TYPE, "application/x-ndjson")],
                    format!("{}\n", response),
                )
                    .into_response()
            } else {
                Json(response).into_response()
            }
        }
        _ => (StatusCode::SERVICE_UNAVAILABLE, "Model inference failed").into_response(),
    }
}

async fn allow_private_network(req: Request<Body>, next: Next) -> Response {
    let requested_pna = req.headers().contains_key("access-control-request-private-network");
    let mut res = next.run(req).await;
    if requested_pna {
        res.headers_mut().insert(
            HeaderName::from_static("access-control-allow-private-network"),
            HeaderValue::from_static("true"),
        );
    }
    res
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let model_dir = default_model_dir();
    let fast_env = env::var("ALGO_M_FAST")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        || env::var("ALGO_M_MODEL")
            .ok()
            .is_some_and(|v| v.eq_ignore_ascii_case("fast") || v.contains("0.5b"));
    let (model_path, active_model) = resolve_model_selection(env::args().nth(1), fast_env, &model_dir);
    anyhow::ensure!(Path::new(&model_path).is_file(), "Model file not found: {}", model_path.display());
    let env_ctx = env::var("ALGO_M_CTX")
        .or_else(|_| env::var("NANOS_CTX_SIZE"))
        .ok()
        .and_then(|v| v.parse::<u32>().ok());
    let context_window = resolve_context_window(cfg!(target_os = "macos"), env_ctx, detect_total_ram_mib());
    let engine = LlmEngine::new(&ModelConfig {
        path: Some(model_path.to_string_lossy().into_owned()),
        context_window,
        provider: Some("nanos-llama".into()),
        api_url: None,
        api_key: None,
        model_name: None,
    })?;
    let mut origins = vec![
        HeaderValue::from_static("http://localhost:3000"),
        HeaderValue::from_static("http://127.0.0.1:3000"),
        HeaderValue::from_static("https://algoskills.in"),
        HeaderValue::from_static("https://www.algoskills.in"),
        HeaderValue::from_static("https://algo-by-jason.vercel.app"),
    ];
    if let Ok(extra) = env::var("ALGO_ALLOW_ORIGIN") {
        if let Ok(parsed) = HeaderValue::from_str(extra.trim()) {
            origins.push(parsed);
        }
    }
    let cors = CorsLayer::new()
        .allow_origin(origins)
        .allow_methods([Method::GET, Method::POST])
        .allow_headers([header::CONTENT_TYPE]);
    let app = Router::new()
        .route("/api/tags", get(tags))
        .route("/api/chat", post(chat))
        .route("/api/generate", post(reset_context))
        .route("/api/reset", post(reset_context))
        .layer(cors)
        .layer(middleware::from_fn(allow_private_network))
        .with_state(Arc::new(AppState {
            engine,
            active_model,
            slot: Arc::new(Semaphore::new(1)),
            waiting: Arc::new(Semaphore::new(4)),
        }));
    let port: u16 = env::var("ALGO_M_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&p| p >= 1024)
        .unwrap_or(11435);
    let bind_addr = format!("127.0.0.1:{port}");
    let listener = tokio::net::TcpListener::bind(&bind_addr).await?;
    println!(
        "Experimental nanos bridge listening on http://{bind_addr} (model={active_model}, ctx={context_window})"
    );
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{is_supported_model_name, is_unload_keep_alive, resolve_context_window};
    use serde_json::json;

    #[test]
    fn recognizes_keep_alive_unload_signals() {
        assert!(is_unload_keep_alive(&Some(json!(0))));
        assert!(is_unload_keep_alive(&Some(json!(0.0))));
        assert!(is_unload_keep_alive(&Some(json!("0"))));
        assert!(is_unload_keep_alive(&Some(json!("0s"))));
        assert!(is_unload_keep_alive(&Some(json!("0m"))));
        assert!(!is_unload_keep_alive(&Some(json!("15m"))));
        assert!(!is_unload_keep_alive(&Some(json!(5))));
        assert!(!is_unload_keep_alive(&None));
    }

    #[test]
    fn adapts_context_window_for_low_ram_college_pcs() {
        assert_eq!(resolve_context_window(false, None, Some(4096)), 4096);
        assert_eq!(resolve_context_window(false, None, Some(8192)), 6144);
        assert_eq!(resolve_context_window(false, None, None), 6144);
        assert_eq!(resolve_context_window(true, None, Some(16384)), 8192);
        assert_eq!(resolve_context_window(false, Some(3072), Some(4096)), 3072);
    }

    #[test]
    fn accepts_standard_and_fast_models() {
        assert!(is_supported_model_name("qwen2.5-coder:1.5b"));
        assert!(is_supported_model_name("qwen2.5-coder:0.5b"));
        assert!(!is_supported_model_name("llama3:8b"));
    }
}
