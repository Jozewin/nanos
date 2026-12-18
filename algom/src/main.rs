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
        Arc, Mutex,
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

fn render_lfm3_tool_calls(tool_calls: &[serde_json::Value]) -> String {
    let mut out = String::new();
    for (idx, tc) in tool_calls.iter().enumerate() {
        if idx > 0 {
            out.push_str("\n\n");
        }
        let func = tc.get("function").unwrap_or(tc);
        let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
        out.push_str("<tool_call>\n<function=");
        out.push_str(name);
        out.push_str(">\n");
        let parsed_args = match func.get("arguments") {
            Some(serde_json::Value::Object(map)) => Some(map.clone()),
            Some(serde_json::Value::String(s)) => {
                serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(s).ok()
            }
            _ => None,
        };
        if let Some(map) = parsed_args {
            for (k, v) in map {
                out.push_str("<parameter=");
                out.push_str(&k);
                out.push_str(">\n");
                match v {
                    serde_json::Value::String(s) => out.push_str(&s),
                    other => out.push_str(&other.to_string()),
                }
                out.push_str("\n</parameter>\n");
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    out
}

fn format_chat_prompt(
    active_model: &str,
    messages: &[Message],
    tools: Option<&[serde_json::Value]>,
    structured: bool,
) -> String {
    let mut prompt = String::with_capacity(2048);
    if active_model == MODEL_LFM3 {
        let mut sys_prompt = String::new();
        let mut rest = messages;
        if let Some(first) = messages.first() {
            if first.role == "system" {
                sys_prompt.push_str(&first.content);
                rest = &messages[1..];
            }
        }
        if let Some(tool_list) = tools.filter(|t| !t.is_empty()) {
            let mut lines = Vec::with_capacity(tool_list.len());
            for tool in tool_list {
                let fn_obj = tool.get("function").unwrap_or(tool);
                lines.push(fn_obj.to_string());
            }
            if !lines.is_empty() {
                if !sys_prompt.is_empty() {
                    sys_prompt.push_str("\n\n");
                }
                sys_prompt.push_str("<tools>\n");
                sys_prompt.push_str(&lines.join("\n"));
                sys_prompt.push_str("\n</tools>");
            }
        }
        if !sys_prompt.is_empty() {
            prompt.push_str("<|im_start|>system\n");
            prompt.push_str(&sys_prompt);
            prompt.push_str("<|im_end|>\n");
        }
        for message in rest {
            match message.role.as_str() {
                "assistant" => {
                    prompt.push_str("<|im_start|>assistant\n<think></think>");
                    let cleaned = if let Some(idx) = message.content.rfind("</think>") {
                        message.content[idx + "</think>".len()..].trim()
                    } else {
                        message.content.as_str()
                    };
                    prompt.push_str(cleaned);
                    if let Some(ref tcs) = message.tool_calls {
                        if !tcs.is_empty() {
                            prompt.push_str(&render_lfm3_tool_calls(tcs));
                        }
                    }
                    prompt.push_str("<|im_end|>\n");
                }
                "tool" => {
                    prompt.push_str("<|im_start|>tool\n");
                    if message.content.contains("<tool_response>") {
                        prompt.push_str(&message.content);
                    } else {
                        prompt.push_str("<tool_response>\n");
                        prompt.push_str(&message.content);
                        prompt.push_str("\n</tool_response>");
                    }
                    prompt.push_str("<|im_end|>\n");
                }
                other => {
                    prompt.push_str("<|im_start|>");
                    prompt.push_str(other);
                    prompt.push('\n');
                    prompt.push_str(&message.content);
                    prompt.push_str("<|im_end|>\n");
                }
            }
        }
        if structured {
            prompt.push_str("<|im_start|>user\nReturn valid JSON now with keys \"code\" (complete function signature and full body) and \"explanation\" (one concise sentence). Do not output a stub.<|im_end|>\n");
        }
        prompt.push_str("<|im_start|>assistant\n<think></think>");
    } else {
        for message in messages {
            prompt.push_str("<|im_start|>");
            prompt.push_str(&message.role);
            prompt.push('\n');
            prompt.push_str(&message.content);
            prompt.push_str("<|im_end|>\n");
        }
        if structured {
            prompt.push_str("<|im_start|>user\nReturn valid JSON now with keys \"code\" (complete function signature and full body) and \"explanation\" (one concise sentence). Do not output a stub.\n<|im_end|>\n");
        }
        prompt.push_str("<|im_start|>assistant\n");
    }
    prompt
}

fn parse_lfm3_output(raw: &str) -> (String, Option<Vec<serde_json::Value>>) {
    let trimmed = if let Some(idx) = raw.rfind("</think>") {
        raw[idx + "</think>".len()..].trim()
    } else {
        raw.trim()
    };
    let mut text_parts = String::new();
    let mut tool_calls = Vec::new();
    let mut cursor = trimmed;
    while let Some(start) = cursor.find("<tool_call>") {
        text_parts.push_str(&cursor[..start]);
        let after_open = &cursor[start + "<tool_call>".len()..];
        let Some(end) = after_open.find("</tool_call>") else {
            break;
        };
        let block = &after_open[..end];
        cursor = &after_open[end + "</tool_call>".len()..];
        if let Some(fn_start) = block.find("<function=") {
            let after_fn = &block[fn_start + "<function=".len()..];
            if let Some(gt) = after_fn.find('>') {
                let fn_name = after_fn[..gt].trim();
                let body = &after_fn[gt + 1..];
                let body = body.split("</function>").next().unwrap_or(body);
                let mut args = serde_json::Map::new();
                let mut p_cur = body;
                while let Some(p_start) = p_cur.find("<parameter=") {
                    let after_p = &p_cur[p_start + "<parameter=".len()..];
                    let Some(p_gt) = after_p.find('>') else {
                        break;
                    };
                    let p_name = after_p[..p_gt].trim();
                    let p_val_rest = &after_p[p_gt + 1..];
                    let Some(p_end) = p_val_rest.find("</parameter>") else {
                        break;
                    };
                    let p_val_raw = p_val_rest[..p_end].trim();
                    let val = serde_json::from_str::<serde_json::Value>(p_val_raw)
                        .unwrap_or_else(|_| serde_json::Value::String(p_val_raw.to_string()));
                    args.insert(p_name.to_string(), val);
                    p_cur = &p_val_rest[p_end + "</parameter>".len()..];
                }
                if !fn_name.is_empty() {
                    tool_calls.push(json!({
                        "id": format!("call_{}", tool_calls.len()),
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": serde_json::Value::Object(args),
                        }
                    }));
                }
            }
        }
    }
    text_parts.push_str(cursor);
    let cleaned_text = text_parts.trim().to_string();
    let calls = if tool_calls.is_empty() {
        None
    } else {
        Some(tool_calls)
    };
    (cleaned_text, calls)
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
    let target_path = if target_name == MODEL_LFM3 {
        resolve_lfm3_model_path(&state.model_dir)
            .unwrap_or_else(|| state.model_dir.join(target_file))
    } else {
        state.model_dir.join(target_file)
    };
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
    let swap_state = state.clone();
    tokio::task::spawn_blocking(move || {
        let _ = ensure_loaded_model(&swap_state, target_name);
    });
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
    let structured = body.format.is_some();
    let has_tools = body.tools.as_ref().is_some_and(|t| !t.is_empty());
    let prompt = format_chat_prompt(active_model, &body.messages, body.tools.as_deref(), structured);
    let engine = state.clone();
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

    if body.stream && !structured && !has_tools {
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
            let (content, tool_calls) = if active_model == MODEL_LFM3 && !structured {
                parse_lfm3_output(&reply.response)
            } else {
                (reply.response, None)
            };
            let mut msg = json!({"role": "assistant", "content": content});
            if let Some(tc) = tool_calls {
                msg["tool_calls"] = json!(tc);
            }
            let response = json!({"model": active_model, "message": msg, "done": true, "done_reason": reason, "eval_count": reply.gen_tokens, "prompt_eval_count": reply.prompt_tokens});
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
    let eng = LlmEngine::new(&ModelConfig {
        path: Some(model_path.to_string_lossy().into_owned()),
        context_window,
        provider: Some("nanos-llama".into()),
        api_url: None,
        api_key: None,
        model_name: None,
    })?;
    let (loaded_name, engine) = (active_model, Some(eng));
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

    #[test]
    fn parses_native_lfm3_tool_calls() {
        let raw = "<think></think><tool_call>\n<function=run_step_input>\n<parameter=input>\nhello\n</parameter>\n</function>\n</tool_call>";
        let (text, calls) = super::parse_lfm3_output(raw);
        assert!(text.is_empty());
        let calls = calls.expect("expected tool call");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "run_step_input");
        assert_eq!(calls[0]["function"]["arguments"]["input"], "hello");
    }
}
