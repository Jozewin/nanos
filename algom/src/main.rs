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
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc as std_mpsc,
    },
};
use tokio::sync::{Semaphore, mpsc};
use tower_http::cors::CorsLayer;

const MODEL_STANDARD: &str = "qwen2.5-coder:1.5b";
const MODEL_LFM3: &str = "lfm3";
const MODEL_FAST: &str = "qwen2.5-coder:0.5b";
const FILE_STANDARD: &str = "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf";
const FILE_LFM3: &str = "LFM3-1.7B-QAD-Q4_0.gguf";
const FILE_LFM3_FALLBACK: &str = "LFM3-1.7B-Q4_K_M.gguf";
const FILE_FAST: &str = "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf";

fn resolve_lfm3_model_path(model_dir: &Path) -> Option<PathBuf> {
    let qad = model_dir.join(FILE_LFM3);
    if qad.is_file() {
        return Some(qad);
    }
    let q4km = model_dir.join(FILE_LFM3_FALLBACK);
    if q4km.is_file() {
        return Some(q4km);
    }
    None
}
const LFM3_SERVER_URL: &str = "http://127.0.0.1:11436/v1/chat/completions";

fn lfm3_http_agent() -> &'static ureq::Agent {
    static AGENT: OnceLock<ureq::Agent> = OnceLock::new();
    AGENT.get_or_init(|| {
        ureq::AgentBuilder::new()
            .timeout_connect(std::time::Duration::from_secs(2))
            .timeout_read(std::time::Duration::from_secs(60))
            .timeout_write(std::time::Duration::from_secs(10))
            .build()
    })
}

fn find_llama_server_bin() -> Option<PathBuf> {
    let bin_name = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    if let Ok(explicit) = env::var("LLAMA_SERVER_BIN") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            for candidate in [
                exe_dir.join("llama-cpp").join(bin_name),
                exe_dir.join(bin_name),
            ] {
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    let home = env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from)?;
    let llama_root = home.join(".nanos").join("llama-cpp");
    if let Ok(entries) = std::fs::read_dir(&llama_root) {
        for entry in entries.flatten() {
            let candidate = entry.path().join(bin_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let direct = llama_root.join(bin_name);
    if direct.is_file() {
        return Some(direct);
    }
    None
}

fn ensure_lfm3_server_running(model_dir: &Path, context_window: u32) -> anyhow::Result<()> {
    let agent = lfm3_http_agent();
    if agent
        .get("http://127.0.0.1:11436/health")
        .timeout(std::time::Duration::from_millis(400))
        .call()
        .is_ok()
    {
        return Ok(());
    }
    let model_path = resolve_lfm3_model_path(model_dir).ok_or_else(|| {
        anyhow::anyhow!(
            "LFM3 model file not found in {} (expected {} or {})",
            model_dir.display(),
            FILE_LFM3,
            FILE_LFM3_FALLBACK
        )
    })?;
    let bin = find_llama_server_bin().ok_or_else(|| {
        anyhow::anyhow!("llama-server binary not found in ALGO(m) bundle or ~/.nanos/llama-cpp (required for lfm3)")
    })?;
    let lfm3_ctx = context_window.max(6144);
    let mut cmd = std::process::Command::new(&bin);
    if let Some(parent) = bin.parent() {
        cmd.current_dir(parent);
        #[cfg(target_os = "linux")]
        {
            let existing = env::var("LD_LIBRARY_PATH").unwrap_or_default();
            let joined = if existing.is_empty() {
                parent.to_string_lossy().into_owned()
            } else {
                format!("{}:{}", parent.display(), existing)
            };
            cmd.env("LD_LIBRARY_PATH", joined);
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let _child = cmd
        .args([
            "-m",
            &model_path.to_string_lossy(),
            "--host",
            "127.0.0.1",
            "--port",
            "11436",
            "-c",
            &lfm3_ctx.to_string(),
            "-ngl",
            "99",
            "-fa",
            "on",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "-np",
            "1",
            "-b",
            "1024",
            "-ub",
            "512",
            "--cache-reuse",
            "256",
            "--no-webui",
            "--jinja",
            "--reasoning-budget",
            "0",
            "--chat-template-kwargs",
            r#"{"enable_thinking":false}"#,
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()?;
    for _ in 0..40 {
        std::thread::sleep(std::time::Duration::from_millis(200));
        if agent
            .get("http://127.0.0.1:11436/health")
            .timeout(std::time::Duration::from_millis(400))
            .call()
            .is_ok()
        {
            // Warm up Metal/CPU kernels with a 1-token prompt so the first learner turn is instant.
            let _ = agent
                .post(LFM3_SERVER_URL)
                .timeout(std::time::Duration::from_secs(10))
                .send_json(json!({
                    "model": MODEL_LFM3,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "cache_prompt": true,
                    "chat_template_kwargs": {"enable_thinking": false}
                }));
            return Ok(());
        }
    }
    anyhow::bail!("Timed out waiting for lfm3 llama-server on 127.0.0.1:11436")
}

fn serialize_lfm3_messages(messages: &[Message]) -> Vec<serde_json::Value> {
    messages
        .iter()
        .map(|m| {
            let mut obj = json!({"role": m.role, "content": m.content});
            if let Some(ref tc) = m.tool_calls {
                obj["tool_calls"] = json!(tc);
            }
            if let Some(ref id) = m.tool_call_id {
                obj["tool_call_id"] = json!(id);
            }
            if let Some(ref name) = m.name {
                obj["name"] = json!(name);
            }
            obj
        })
        .collect()
}

fn build_lfm3_payload(
    messages: &[Message],
    tools: Option<&[serde_json::Value]>,
    structured: bool,
    stream: bool,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
) -> serde_json::Value {
    let mut api_messages = serialize_lfm3_messages(messages);
    if structured {
        api_messages.push(json!({
            "role": "user",
            "content": "Return valid JSON now with keys \"code\" (complete function signature and full body) and \"explanation\" (one concise sentence). Do not output a stub."
        }));
    }
    let effective_max = max_tokens.unwrap_or(480).clamp(32, 1024);
    let mut payload = json!({
        "model": MODEL_LFM3,
        "messages": api_messages,
        "stream": stream,
        "cache_prompt": true,
        "max_tokens": effective_max,
        "temperature": temperature.unwrap_or(0.1),
        "top_k": 50,
        "repeat_penalty": 1.1,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    if let Some(t) = tools.filter(|t| !t.is_empty()) {
        payload["tools"] = json!(t);
        payload["tool_choice"] = json!("auto");
    }
    if structured {
        payload["response_format"] = json!({"type": "json_object"});
    }
    payload
}

fn trim_messages_for_retry(messages: &[Message]) -> Vec<Message> {
    if messages.len() <= 2 {
        return messages.to_vec();
    }
    let mut trimmed = Vec::with_capacity(2);
    if let Some(first) = messages.first() {
        trimmed.push(first.clone());
    }
    if let Some(last) = messages.last() {
        trimmed.push(last.clone());
    }
    trimmed
}

fn call_lfm3_chat(
    messages: &[Message],
    tools: Option<&[serde_json::Value]>,
    structured: bool,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
) -> anyhow::Result<(String, Option<Vec<serde_json::Value>>, String, u64, u64)> {
    let payload = build_lfm3_payload(messages, tools, structured, false, max_tokens, temperature);
    let response = match lfm3_http_agent().post(LFM3_SERVER_URL).send_json(payload) {
        Ok(r) => r,
        Err(_) if messages.len() > 2 => {
            let compact = trim_messages_for_retry(messages);
            let retry_payload =
                build_lfm3_payload(&compact, tools, structured, false, max_tokens, temperature);
            lfm3_http_agent().post(LFM3_SERVER_URL).send_json(retry_payload)?
        }
        Err(e) => return Err(e.into()),
    };
    let resp: serde_json::Value = response.into_json()?;
    let msg = &resp["choices"][0]["message"];
    let content = msg["content"].as_str().unwrap_or("").to_string();
    let tool_calls = msg["tool_calls"]
        .as_array()
        .filter(|arr| !arr.is_empty())
        .cloned();
    let finish = resp["choices"][0]["finish_reason"]
        .as_str()
        .unwrap_or("stop")
        .to_string();
    let gen_tokens = resp["usage"]["completion_tokens"].as_u64().unwrap_or(0);
    let prompt_tokens = resp["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    Ok((content, tool_calls, finish, gen_tokens, prompt_tokens))
}

fn call_lfm3_chat_stream(
    messages: &[Message],
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    tx: &mpsc::UnboundedSender<String>,
    cancel_flag: &Arc<AtomicBool>,
) -> anyhow::Result<(String, u64, u64)> {
    let payload = build_lfm3_payload(messages, None, false, true, max_tokens, temperature);
    let resp = match lfm3_http_agent().post(LFM3_SERVER_URL).send_json(payload) {
        Ok(r) => r,
        Err(_) if messages.len() > 2 => {
            let compact = trim_messages_for_retry(messages);
            let retry_payload =
                build_lfm3_payload(&compact, None, false, true, max_tokens, temperature);
            lfm3_http_agent().post(LFM3_SERVER_URL).send_json(retry_payload)?
        }
        Err(e) => return Err(e.into()),
    };
    let reader = BufReader::new(resp.into_reader());
    let mut finish = "stop".to_string();
    let mut gen_tokens: u64 = 0;
    let mut prompt_tokens: u64 = 0;
    for line in reader.lines() {
        if cancel_flag.load(Ordering::Relaxed) {
            return Ok(("cancelled".to_string(), gen_tokens, prompt_tokens));
        }
        let Ok(line) = line else { break };
        let trimmed = line.trim();
        let Some(data) = trimmed.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            break;
        }
        let Ok(chunk) = serde_json::from_str::<serde_json::Value>(data) else {
            continue;
        };
        if let Some(delta) = chunk["choices"][0]["delta"]["content"].as_str() {
            if !delta.is_empty() {
                gen_tokens += 1;
                let ndjson = format!(
                    "{}\n",
                    json!({"model": MODEL_LFM3, "message": {"role": "assistant", "content": delta}, "done": false})
                );
                if tx.send(ndjson).is_err() {
                    break;
                }
            }
        }
        if let Some(reason) = chunk["choices"][0]["finish_reason"].as_str() {
            if !reason.is_empty() {
                finish = reason.to_string();
            }
        }
        if let Some(u) = chunk.get("usage") {
            if let Some(c) = u["completion_tokens"].as_u64() {
                gen_tokens = c;
            }
            if let Some(p) = u["prompt_tokens"].as_u64() {
                prompt_tokens = p;
            }
        }
    }
    Ok((finish, gen_tokens, prompt_tokens))
}

struct LoadedModel {
    name: &'static str,
    engine: Option<LlmEngine>,
}

struct AppState {
    loaded: Mutex<LoadedModel>,
    selected_model: Mutex<&'static str>,
    model_dir: PathBuf,
    context_window: u32,
    slot: Arc<Semaphore>,
    waiting: Arc<Semaphore>,
}

#[derive(Deserialize)]
struct SetModelRequest {
    model: String,
}
#[derive(Deserialize, Clone)]
struct Message {
    role: String,
    #[serde(default)]
    content: String,
    #[serde(default)]
    tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    name: Option<String>,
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
    tools: Option<Vec<serde_json::Value>>,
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
    name == MODEL_STANDARD || name == MODEL_LFM3 || name == MODEL_FAST
}

fn model_file_for_name(name: &str) -> Option<(&'static str, &'static str)> {
    match name {
        MODEL_STANDARD => Some((MODEL_STANDARD, FILE_STANDARD)),
        MODEL_LFM3 => Some((MODEL_LFM3, FILE_LFM3)),
        MODEL_FAST => Some((MODEL_FAST, FILE_FAST)),
        _ => None,
    }
}

fn list_installed_models(model_dir: &Path, active_model: &'static str) -> Vec<&'static str> {
    let mut models = vec![active_model];
    for (name, installed) in [
        (MODEL_STANDARD, model_dir.join(FILE_STANDARD).is_file()),
        (MODEL_LFM3, resolve_lfm3_model_path(model_dir).is_some()),
        (MODEL_FAST, model_dir.join(FILE_FAST).is_file()),
    ] {
        if name != active_model && installed {
            models.push(name);
        }
    }
    models
}

fn ensure_loaded_model(state: &AppState, requested: &str) -> anyhow::Result<&'static str> {
    let (target_name, target_file) = model_file_for_name(requested)
        .ok_or_else(|| anyhow::anyhow!("Unsupported model: {requested}"))?;
    let mut guard = state
        .loaded
        .lock()
        .map_err(|_| anyhow::anyhow!("Model state lock poisoned"))?;
    if guard.name == target_name && guard.engine.is_some() {
        return Ok(guard.name);
    }
    let target_path = state.model_dir.join(target_file);
    anyhow::ensure!(
        target_path.is_file(),
        "Requested model file is not installed: {}",
        target_path.display()
    );
    let next_engine = LlmEngine::new(&ModelConfig {
        path: Some(target_path.to_string_lossy().into_owned()),
        context_window: state.context_window,
        provider: Some("nanos-llama".into()),
        api_url: None,
        api_key: None,
        model_name: None,
    })?;
    guard.engine = Some(next_engine);
    guard.name = target_name;
    Ok(guard.name)
}

fn persist_active_model(model_dir: &Path, model_name: &str) {
    if let Some(parent) = model_dir.parent() {
        let _ = std::fs::write(parent.join("active-model"), format!("{model_name}\n"));
    }
}

fn read_persisted_active_model(model_dir: &Path) -> Option<String> {
    let parent = model_dir.parent()?;
    std::fs::read_to_string(parent.join("active-model"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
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

fn resolve_model_selection(arg1: Option<String>, model_env: Option<String>, fast_env: bool, model_dir: &Path) -> (PathBuf, &'static str) {
    if let Some(arg) = arg1.filter(|a| !a.starts_with("--")) {
        let p = PathBuf::from(&arg);
        let lower = arg.to_ascii_lowercase();
        let name = if lower.contains("lfm3") {
            MODEL_LFM3
        } else if lower.contains("0.5b") {
            MODEL_FAST
        } else {
            MODEL_STANDARD
        };
        return (p, name);
    }
    let prefer_lfm3 = env::args().any(|a| a == "--lfm3")
        || model_env
            .as_deref()
            .is_some_and(|v| v.to_ascii_lowercase().contains("lfm3"));
    let prefer_fast = fast_env
        || env::args().any(|a| a == "--fast")
        || model_env
            .as_deref()
            .is_some_and(|v| v.eq_ignore_ascii_case("fast") || v.contains("0.5b"));
    let standard_path = model_dir.join(FILE_STANDARD);
    let lfm3_path = resolve_lfm3_model_path(model_dir).unwrap_or_else(|| model_dir.join(FILE_LFM3));
    let fast_path = model_dir.join(FILE_FAST);
    if prefer_lfm3 {
        if lfm3_path.is_file() {
            return (lfm3_path, MODEL_LFM3);
        }
        return (standard_path, MODEL_STANDARD);
    }
    if prefer_fast {
        if fast_path.is_file() {
            return (fast_path, MODEL_FAST);
        }
        return (standard_path, MODEL_STANDARD);
    }
    if lfm3_path.is_file() {
        (lfm3_path, MODEL_LFM3)
    } else if standard_path.is_file() {
        (standard_path, MODEL_STANDARD)
    } else if fast_path.is_file() {
        (fast_path, MODEL_FAST)
    } else {
        (lfm3_path, MODEL_LFM3)
    }
}

async fn tags(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let active_model = state
        .selected_model
        .lock()
        .map(|g| *g)
        .unwrap_or(MODEL_STANDARD);
    let models: Vec<serde_json::Value> = list_installed_models(&state.model_dir, active_model)
        .into_iter()
        .map(|name| json!({"name": name}))
        .collect();
    Json(json!({"active_model": active_model, "models": models}))
}

async fn set_model(
    State(state): State<Arc<AppState>>,
    Json(body): Json<SetModelRequest>,
) -> Response {
    let Some((target_name, target_file)) = model_file_for_name(body.model.trim()) else {
        return (StatusCode::BAD_REQUEST, "Unsupported model").into_response();
    };
    let is_installed = if target_name == MODEL_LFM3 {
        resolve_lfm3_model_path(&state.model_dir).is_some()
    } else {
        state.model_dir.join(target_file).is_file()
    };
    if !is_installed {
        return (
            StatusCode::NOT_FOUND,
            format!("Model file not installed: {target_file}"),
        )
            .into_response();
    }
    if let Ok(mut guard) = state.selected_model.lock() {
        *guard = target_name;
    }
    persist_active_model(&state.model_dir, target_name);
    if target_name == MODEL_LFM3 {
        let model_dir = state.model_dir.clone();
        let ctx_win = state.context_window;
        tokio::task::spawn_blocking(move || {
            let _ = ensure_lfm3_server_running(&model_dir, ctx_win);
        });
    }
    let models: Vec<serde_json::Value> = list_installed_models(&state.model_dir, target_name)
        .into_iter()
        .map(|name| json!({"name": name}))
        .collect();
    Json(json!({"active_model": target_name, "models": models})).into_response()
}

async fn reset_context(State(state): State<Arc<AppState>>) -> Response {
    let Ok(permit) = state.slot.clone().acquire_owned().await else {
        return (StatusCode::SERVICE_UNAVAILABLE, "Model is unavailable").into_response();
    };
    let engine = state.clone();
    let active_model = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        if let Ok(guard) = engine.loaded.lock() {
            if let Some(ref eng) = guard.engine {
                let _ = eng.reset_kv_cache();
            }
        }
        engine
            .selected_model
            .lock()
            .map(|g| *g)
            .unwrap_or(MODEL_STANDARD)
    })
    .await
    .unwrap_or(MODEL_STANDARD);
    Json(json!({"model": active_model, "done": true, "done_reason": "unload", "status": "cleared"})).into_response()
}

async fn chat(State(state): State<Arc<AppState>>, Json(body): Json<Chat>) -> Response {
    if !is_supported_model_name(&body.model)
        || body.messages.len() > 100
        || body.messages.iter().any(|m| {
            m.content.len() > 100_000
                || !["system", "user", "assistant", "tool"].contains(&m.role.as_str())
        })
    {
        return (StatusCode::BAD_REQUEST, "Invalid model or messages").into_response();
    }
    if is_unload_keep_alive(&body.keep_alive) || body.messages.is_empty() {
        let Ok(permit) = state.slot.clone().acquire_owned().await else {
            return (StatusCode::SERVICE_UNAVAILABLE, "Model is unavailable").into_response();
        };
        let engine = state.clone();
        let active_model = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            if let Ok(guard) = engine.loaded.lock() {
                if let Some(ref eng) = guard.engine {
                    let _ = eng.reset_kv_cache();
                }
            }
            engine
                .selected_model
                .lock()
                .map(|g| *g)
                .unwrap_or(MODEL_STANDARD)
        })
        .await
        .unwrap_or(MODEL_STANDARD);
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
    let requested_model = body.model.clone();
    if let Some((canonical_name, _)) = model_file_for_name(&requested_model) {
        if let Ok(mut guard) = state.selected_model.lock() {
            *guard = canonical_name;
        }
        persist_active_model(&state.model_dir, canonical_name);
    }
    if requested_model == MODEL_LFM3 {
        let model_dir = state.model_dir.clone();
        let ctx_win = state.context_window;
        let messages = body.messages.clone();
        let tools = body.tools.clone();
        let has_tools = tools.as_ref().is_some_and(|t| !t.is_empty());
        let structured = body.format.is_some();
        let max_tokens = body
            .options
            .as_ref()
            .and_then(|o| o.num_predict)
            .filter(|&n| n > 0)
            .map(|n| n as usize);
        let temperature = body.options.as_ref().and_then(|o| o.temperature);
        if body.stream && !structured && !has_tools {
            let (tx, rx) = mpsc::unbounded_channel::<String>();
            let cancel_flag = Arc::new(AtomicBool::new(false));
            let worker_cancel = cancel_flag.clone();
            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                if let Err(err) = ensure_lfm3_server_running(&model_dir, ctx_win) {
                    let _ = tx.send(format!(
                        "{}\n",
                        json!({"error": format!("LFM3 unavailable: {err}"), "done": true})
                    ));
                    return;
                }
                match call_lfm3_chat_stream(&messages, max_tokens, temperature, &tx, &worker_cancel) {
                    Ok((finish, gen_tokens, prompt_tokens)) if finish != "cancelled" => {
                        let _ = tx.send(format!(
                            "{}\n",
                            json!({
                                "model": MODEL_LFM3,
                                "message": {"role": "assistant", "content": ""},
                                "done": true,
                                "done_reason": finish,
                                "eval_count": gen_tokens,
                                "prompt_eval_count": prompt_tokens
                            })
                        ));
                    }
                    Ok(_) => {}
                    Err(err) => {
                        let _ = tx.send(format!(
                            "{}\n",
                            json!({"error": format!("LFM3 inference failed: {err}"), "done": true})
                        ));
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
        let result = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            ensure_lfm3_server_running(&model_dir, ctx_win)?;
            call_lfm3_chat(&messages, tools.as_deref(), structured, max_tokens, temperature)
        })
        .await;
        return match result {
            Ok(Ok((content, tool_calls, finish, gen_tokens, prompt_tokens))) => {
                let mut msg = json!({"role": "assistant", "content": content});
                if let Some(tc) = tool_calls {
                    msg["tool_calls"] = json!(tc);
                }
                let response = json!({
                    "model": MODEL_LFM3,
                    "message": msg,
                    "done": true,
                    "done_reason": finish,
                    "eval_count": gen_tokens,
                    "prompt_eval_count": prompt_tokens
                });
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
            Ok(Err(err)) => {
                (StatusCode::SERVICE_UNAVAILABLE, format!("LFM3 inference failed: {err}"))
                    .into_response()
            }
            Err(_) => (StatusCode::SERVICE_UNAVAILABLE, "LFM3 inference failed").into_response(),
        };
    }
    let swap_state = state.clone();
    let active_model = match tokio::task::spawn_blocking(move || {
        ensure_loaded_model(&swap_state, &requested_model)
    })
    .await
    {
        Ok(Ok(name)) => name,
        Ok(Err(err)) => {
            return (StatusCode::BAD_REQUEST, format!("Model unavailable: {err}")).into_response();
        }
        Err(_) => {
            return (StatusCode::SERVICE_UNAVAILABLE, "Model switch failed").into_response();
        }
    };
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
    if active_model == MODEL_LFM3 {
        prompt.push_str("<|im_start|>assistant\n<think></think>");
    } else {
        prompt.push_str("<|im_start|>assistant\n");
    }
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
            let res = engine
                .loaded
                .lock()
                .map_err(|_| anyhow::anyhow!("Model state lock poisoned"))
                .and_then(|guard| {
                    let eng = guard
                        .engine
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("No local nanos engine loaded"))?;
                    eng.infer_with_params(
                        &prompt,
                        false,
                        max_tokens,
                        infer_options,
                        Some(std_tx),
                    )
                });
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
            .loaded
            .lock()
            .map_err(|_| anyhow::anyhow!("Model state lock poisoned"))
            .and_then(|guard| {
                let eng = guard
                    .engine
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("No local nanos engine loaded"))?;
                eng.infer_with_params(&prompt, structured, max_tokens, infer_options, None)
            })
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
    let model_env = env::var("ALGO_M_MODEL")
        .ok()
        .or_else(|| read_persisted_active_model(&model_dir));
    let fast_env = env::var("ALGO_M_FAST")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let (model_path, active_model) =
        resolve_model_selection(env::args().nth(1), model_env, fast_env, &model_dir);
    anyhow::ensure!(Path::new(&model_path).is_file(), "Model file not found: {}", model_path.display());
    persist_active_model(&model_dir, active_model);
    let env_ctx = env::var("ALGO_M_CTX")
        .or_else(|_| env::var("NANOS_CTX_SIZE"))
        .ok()
        .and_then(|v| v.parse::<u32>().ok());
    let context_window = resolve_context_window(cfg!(target_os = "macos"), env_ctx, detect_total_ram_mib());
    let (loaded_name, engine) = if active_model == MODEL_LFM3 {
        let _ = ensure_lfm3_server_running(&model_dir, context_window);
        let fallback_qwen = model_dir.join(FILE_STANDARD);
        if fallback_qwen.is_file() {
            let eng = LlmEngine::new(&ModelConfig {
                path: Some(fallback_qwen.to_string_lossy().into_owned()),
                context_window,
                provider: Some("nanos-llama".into()),
                api_url: None,
                api_key: None,
                model_name: None,
            })?;
            (MODEL_STANDARD, Some(eng))
        } else {
            (MODEL_LFM3, None)
        }
    } else {
        let eng = LlmEngine::new(&ModelConfig {
            path: Some(model_path.to_string_lossy().into_owned()),
            context_window,
            provider: Some("nanos-llama".into()),
            api_url: None,
            api_key: None,
            model_name: None,
        })?;
        (active_model, Some(eng))
    };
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
        .route("/api/model", post(set_model))
        .route("/api/chat", post(chat))
        .route("/api/generate", post(reset_context))
        .route("/api/reset", post(reset_context))
        .layer(cors)
        .layer(middleware::from_fn(allow_private_network))
        .with_state(Arc::new(AppState {
            loaded: Mutex::new(LoadedModel {
                name: loaded_name,
                engine,
            }),
            selected_model: Mutex::new(active_model),
            model_dir,
            context_window,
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
    fn accepts_standard_lfm3_and_fast_models() {
        assert!(is_supported_model_name("qwen2.5-coder:1.5b"));
        assert!(is_supported_model_name("lfm3"));
        assert!(is_supported_model_name("qwen2.5-coder:0.5b"));
        assert!(!is_supported_model_name("llama3:8b"));
    }
}
