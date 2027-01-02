import hmac
import io
from datetime import datetime
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel
from fastapi.responses import JSONResponse, Response

try:
    import sentry_sdk
except ImportError:
    sentry_sdk = None

SENTRY_DSN = os.getenv("SENTRY_DSN", "").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

SENTRY_ACTIVE = False
if SENTRY_DSN and sentry_sdk is not None:
    try:
        sentry_sdk.init(
            dsn=SENTRY_DSN,
            traces_sample_rate=0.0,
            environment=os.getenv("RENDER_ENV", "beta"),
        )
        SENTRY_ACTIVE = True
    except Exception:
        try:
            sentry_sdk.init(dsn=SENTRY_DSN)
            SENTRY_ACTIVE = True
        except Exception as _sentry_err:
            print(f"Sentry init skipped: {_sentry_err}")
            SENTRY_ACTIVE = False


def send_telegram_alert(title: str, details: str) -> None:
    """Send a concise error alert to Telegram without ever breaking user requests."""
    if not (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID):
        return
    try:
        text = f"🚨 Minuta Alert — {title}\n{details}"[:3800]
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        payload = urllib.parse.urlencode({
            "chat_id": TELEGRAM_CHAT_ID,
            "text": text,
            "disable_web_page_preview": "true",
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, method="POST")
        with urllib.request.urlopen(req, timeout=5):
            pass
    except Exception:
        pass


app = FastAPI(title="Minuta Mobile Backend", version="1.4.2")


@app.exception_handler(Exception)
async def global_exception_handler(request, exc: Exception):
    if SENTRY_ACTIVE:
        sentry_sdk.capture_exception(exc)
    send_telegram_alert(
        f"500 Error ({request.method} {request.url.path})",
        f"{type(exc).__name__}: {str(exc)[:600]}",
    )
    return JSONResponse(status_code=500, content={"detail": "Internal Server Error"})

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CHUNK_SECONDS = int(os.getenv("CHUNK_SECONDS", "600"))  # 10 minutes per chunk
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_FALLBACK_MODELS = [
    m.strip()
    for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.8-flash").split(",")
    if m.strip()
]
MODEL_CHAIN = list(dict.fromkeys([GEMINI_MODEL, *GEMINI_FALLBACK_MODELS]))
APP_PASSCODE = os.getenv("APP_PASSCODE", "").strip()
MAX_STORED_JOBS = 50

# Bounded in-memory job store (replace with Redis/PostgreSQL for multi-worker production)
JOBS: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()


class TranscriptSegment(BaseModel):
    time: str
    speaker: str
    text: str


class SummarizeRequest(BaseModel):
    transcript: List[TranscriptSegment]
    mode: Literal["meeting", "summary", "lecture"] = "meeting"
    language: Literal["bilingual", "my", "en"] = "bilingual"
    title: Optional[str] = None


def verify_passcode(x_passcode: Optional[str]) -> None:
    if not APP_PASSCODE:
        return
    provided = (x_passcode or "").strip()
    if not provided or not hmac.compare_digest(provided.encode("utf-8"), APP_PASSCODE.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid or missing access passcode.")


def get_client(override_api_key: Optional[str] = None) -> genai.Client:
    api_key = (override_api_key or "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("No Gemini API key configured on server or provided by client.")
    return genai.Client(api_key=api_key)


def format_hhmmss(seconds: int) -> str:
    seconds = max(0, int(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def parse_ts_to_sec(ts: str) -> int:
    parts = [int(p.strip()) if p.strip().isdigit() else 0 for p in str(ts).strip().split(":")]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0] if parts else 0


def _repair_json_text(text: str) -> str:
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    # Remove trailing commas before closing brace/bracket
    s = re.sub(r",\s*([}\]])", r"\1", s)
    # Insert missing comma between adjacent quoted array/object elements across newlines
    s = re.sub(r'(")\s*\n\s*(")', r'\1,\n\2', s)
    s = re.sub(r'([}\]])\s*\n\s*([{\[\"])', r'\1,\n\2', s)
    s = re.sub(r'(")\s*\n\s*([{\[])', r'\1,\n\2', s)
    # Re-remove any accidental trailing comma before closing bracket/brace
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return s


def parse_json_safe(raw_text: str) -> Dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw_text or "").strip(), flags=re.IGNORECASE)
    candidates = [cleaned]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        sub = cleaned[start : end + 1]
        candidates.append(sub)
        candidates.append(_repair_json_text(sub))
    else:
        candidates.append(_repair_json_text(cleaned))

    last_exc: Optional[json.JSONDecodeError] = None
    for cand in candidates:
        try:
            obj = json.loads(cand, strict=False)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError as exc:
            last_exc = exc
            continue
    # Final pass: remove trailing commas only on outermost slice without newline comma injection
    if start != -1 and end > start:
        sub_tc = re.sub(r",\s*([}\]])", r"\1", cleaned[start : end + 1])
        try:
            obj = json.loads(sub_tc, strict=False)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError as exc:
            last_exc = exc
    if last_exc is not None:
        raise last_exc
    raise json.JSONDecodeError("Empty or non-object JSON response", cleaned, 0)


def _fallback_notes_from_raw(raw_text: str, title_hint: str) -> Dict[str, Any]:
    """Never crash a finished long-audio transcription if JSON formatting breaks."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw_text or "").strip(), flags=re.IGNORECASE)
    title_match = re.search(r'"title"\s*:\s*"((?:\\.|[^"\\])*)"', cleaned)
    sum_match = re.search(r'"summary"\s*:\s*"((?:\\.|[^"\\])*)"', cleaned, flags=re.DOTALL)
    title = title_match.group(1) if title_match else title_hint
    if sum_match:
        summary = sum_match.group(1).replace("\\n", "\n").replace('\\"', '"')
    else:
        # Strip JSON wrapper characters so user still sees readable text
        summary = re.sub(r'[{}\[\]"]+', " ", cleaned)
        summary = re.sub(r"\s+", " ", summary).strip()[:2500]
    disc_items: List[str] = []
    disc_block = re.search(r'"discussions"\s*:\s*\[(.*)', cleaned, flags=re.DOTALL)
    if disc_block:
        for m in re.finditer(r'"((?:\\.|[^"\\]){8,})"', disc_block.group(1)):
            val = m.group(1).replace("\\n", " ").replace('\\"', '"').strip()
            if val in ("decisions", "actionItems", "keyTerms", "title", "output", "summary"):
                break
            disc_items.append(val)
            if len(disc_items) >= 30:
                break
    return {
        "title": title,
        "output": {
            "summary": summary or "Summary formatting had an issue; please use Switch Mode or re-summarize from the saved transcript.",
            "discussions": disc_items,
            "decisions": [],
            "actionItems": [],
            "keyTerms": [],
        },
    }


ALLOWED_SCRIPT_RE = re.compile(
    r"[^\u0020-\u007E\u1000-\u109F\uAA60-\uAA7F\uA9E0-\uA9FF\u2000-\u206F\u20AC\u00A3\u00A5\u00B0\u00D7\u00F7\u2248\u2264\u2265\u2192\u2022\s]"
)
SINGLE_WORD_REPEAT_RE = re.compile(r"(\S+)(?:\s+\1){3,}")
PHRASE_REPEAT_RE = re.compile(r"(\S+(?:\s+\S+){1,6})(?:\s+\1){2,}")
CONTIG_REPEAT_RE = re.compile(r"([\u1000-\u109F]{2,6})\1{3,}")
NOISY_SPK_TAG_RE = re.compile(
    r"\s*\((?:စကားပြော|အသံ|voice|speaking|audio|laughter|laughing|cackle|chuckle|giggle|sigh|cough|clearing throat|applause|music|noise)\)",
    re.IGNORECASE,
)
SPK_NUM_GENDER_RE = re.compile(r"^(Speaker\s*\d+)\s*\((Male|Female)\)$", re.IGNORECASE)
SPK_TRAILING_STRAY_RE = re.compile(r"(\))\s*[a-zA-Z]{1,2}\s*$")
RUNAWAY_DIGIT_RE = re.compile(r"(\d)\1{11,}")
NESTED_TS_ONLY_RE = re.compile(r"^\[?\s*\d{1,2}\s*:\s*\d{1,2}(?:\s*:\s*\d{1,3})?\s*\]\s*")
INLINE_STAGE_CUE_RE = re.compile(
    r"\[\s*(?:spoken\s+as\s+[^\]]+|laughs?|laughing|chuckles?|giggles?|sighs?|coughs?|applause|music|noise|clears?\s+throat|crosstalk)\s*\]\s*:?\s*",
    re.IGNORECASE,
)
NESTED_TS_SPEAKER_RE = re.compile(
    r"^(?:\[?\s*\d{1,2}\s*:\s*\d{1,2}(?:\s*:\s*\d{1,3})?\s*\]?\s*)?(Speaker\s*\d+\s*\((?:Male|Female)\)[a-zA-Z]{0,2}|[^:\[\]]{1,50}):\s*",
    re.IGNORECASE,
)
NESTED_SPK_NO_COLON_RE = re.compile(
    r"^(Speaker\s*\d+\s*\((?:Male|Female)\))[a-zA-Z]{0,2}\s+",
    re.IGNORECASE,
)


def clean_text_artifacts(txt: str) -> str:
    if not txt:
        return ""
    # Strip stray non-Myanmar/non-English scripts (Telugu, Gujarati, Lao, Arabic, Japanese, etc.)
    cleaned = ALLOWED_SCRIPT_RE.sub("", txt)
    # Collapse filler/word/phrase repetition loops (1 to 7 tokens)
    cleaned = SINGLE_WORD_REPEAT_RE.sub(r"\1 \1", cleaned)
    cleaned = PHRASE_REPEAT_RE.sub(r"\1", cleaned)
    cleaned = CONTIG_REPEAT_RE.sub(r"\1 \1", cleaned)
    # Collapse runaway repeated digit loops (e.g., 1000000000000000...)
    cleaned = RUNAWAY_DIGIT_RE.sub(r"\1\1\1", cleaned)
    # Collapse excessive spaces left by stripping
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned


def sanitize_speaker_label(spk: str, gender_map: Optional[Dict[str, str]] = None) -> str:
    s = clean_text_artifacts(NOISY_SPK_TAG_RE.sub("", (spk or "").strip()))
    s = SPK_TRAILING_STRAY_RE.sub(r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    if not s:
        return "Speaker"
    # Prevent 'Speaker 1 (Male)' flipping to 'Speaker 1 (Female)' mid-meeting
    if gender_map is not None:
        m = SPK_NUM_GENDER_RE.match(s)
        if m:
            base = re.sub(r"\s+", " ", m.group(1)).title()
            gender = m.group(2).capitalize()
            if base in gender_map:
                return f"{base} ({gender_map[base]})"
            gender_map[base] = gender
            return f"{base} ({gender})"
    return s


def normalize_relative_ts(ts_str: str, max_chunk_sec: int) -> int:
    raw_parts = [p.strip() for p in str(ts_str).strip().split(":")]
    parts = [int(p) if p.isdigit() else 0 for p in raw_parts]
    limit = max(60, int(max_chunk_sec))
    # Handle Gemini emitting MM:SS:ms (e.g. '00:13:995', '08:18:292', '00:00:9')
    if len(parts) == 3 and (len(raw_parts[2]) != 2 or parts[2] >= 60):
        return max(0, min(parts[0] * 60 + parts[1], limit + 30))
    raw_sec = parse_ts_to_sec(ts_str)
    # Handle Gemini emitting MM:SS:xx (e.g. '05:10:49' -> 5m10s) in 10-min chunks
    if len(parts) == 3 and raw_sec > limit + 30:
        alt_mmss = parts[0] * 60 + parts[1]
        if 0 <= alt_mmss <= limit + 60:
            return alt_mmss
        return limit
    return max(0, min(raw_sec, limit + 30))


def norm_for_dedup(txt: str) -> str:
    return re.sub(r"[\s\u200b-\u200d.,;:!?()\[\]\"'\-–—]+", "", (txt or "").lower())


def parse_transcript_lines(
    raw_text: str,
    offset_sec: int,
    max_chunk_sec: int = CHUNK_SECONDS,
    gender_map: Optional[Dict[str, str]] = None,
) -> List[Dict[str, str]]:
    ts_pat = r"\d{1,2}\s*:\s*\d{1,2}(?:\s*:\s*\d{1,3})?"
    # Split inline merged turns (e.g. '... ။ [00:16:00] Speaker 2 (Female): ...')
    normalized_raw = re.sub(
        rf"\s+(?=\[\s*{ts_pat}\s*\]\s*(?:Speaker|[^:\[\]]{{1,30}}:))",
        "\n",
        raw_text or "",
    )
    lines = [ln.strip() for ln in normalized_raw.splitlines() if ln.strip()]
    parsed: List[Dict[str, str]] = []
    with_speaker = re.compile(rf"^\[?\s*({ts_pat})\s*\]?\s*([^:\[\]]{{1,50}}):\s*(.+)$")
    speaker_first = re.compile(rf"^([^:\[\]]{{1,50}}):\s*\[\s*({ts_pat})\s*\]\s*(.+)$")
    time_only = re.compile(rf"^\[?\s*({ts_pat})\s*\]\s*(.+)$")
    recent: List[str] = []
    for ln in lines:
        if ln.startswith("```"):
            continue
        m1 = with_speaker.match(ln)
        # Prevent nested timestamp fragments like '[00:34:03] 4: 03]' from parsing as speaker='4'
        if m1 and m1.group(2).strip().isdigit():
            m1 = None
        m_sf = None if m1 else speaker_first.match(ln)
        m2 = None if (m1 or m_sf) else time_only.match(ln)
        if m1:
            rel_s = normalize_relative_ts(m1.group(1), max_chunk_sec)
            t_str = format_hhmmss(offset_sec + rel_s)
            spk = sanitize_speaker_label(m1.group(2), gender_map)
            txt = m1.group(3).strip()
        elif m_sf:
            rel_s = normalize_relative_ts(m_sf.group(2), max_chunk_sec)
            t_str = format_hhmmss(offset_sec + rel_s)
            spk = sanitize_speaker_label(m_sf.group(1), gender_map)
            txt = m_sf.group(3).strip()
        elif m2:
            rel_s = normalize_relative_ts(m2.group(1), max_chunk_sec)
            t_str = format_hhmmss(offset_sec + rel_s)
            spk = "Speaker"
            txt = m2.group(2).strip()
        else:
            t_str, spk, txt = format_hhmmss(offset_sec), "Speaker", ln
        # Strip accidental double-stamped timestamps (e.g., '0: 08] ...' or '5: 16] Speaker 2 (Female)z ...')
        for _ in range(2):
            ts_only_m = NESTED_TS_ONLY_RE.match(txt)
            if ts_only_m:
                if t_str == format_hhmmss(offset_sec):
                    raw_nested_ts = ts_only_m.group(0).strip("[] ")
                    rel_s = normalize_relative_ts(raw_nested_ts, max_chunk_sec)
                    t_str = format_hhmmss(offset_sec + rel_s)
                txt = txt[ts_only_m.end():].strip()
            else:
                break

        nested_m = NESTED_TS_SPEAKER_RE.match(txt)
        if nested_m:
            if spk == "Speaker":
                spk = sanitize_speaker_label(nested_m.group(1), gender_map)
            txt = txt[nested_m.end():].strip()
        else:
            nested_nc = NESTED_SPK_NO_COLON_RE.match(txt)
            if nested_nc:
                if spk == "Speaker":
                    spk = sanitize_speaker_label(nested_nc.group(1), gender_map)
                txt = txt[nested_nc.end():].strip()

        txt = INLINE_STAGE_CUE_RE.sub("", NOISY_SPK_TAG_RE.sub("", txt)).strip()
        txt = clean_text_artifacts(txt)
        if not txt:
            continue
        norm_txt = norm_for_dedup(txt)
        if len(norm_txt) >= 12 and norm_txt in recent:
            continue
        recent.append(norm_txt)
        if len(recent) > 80:
            recent.pop(0)
        parsed.append({"time": t_str, "speaker": spk, "text": txt})
    return parsed


def probe_duration_sec(file_path: Path) -> int:
    # 1) Standard container format duration
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    try:
        val = float(res.stdout.strip())
        if val > 0:
            return max(1, int(val))
    except Exception:
        pass

    # 2) Audio stream duration fallback (common for browser/mobile WebM)
    cmd_stream = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(file_path),
    ]
    res_s = subprocess.run(cmd_stream, capture_output=True, text=True, check=False)
    try:
        val = float(res_s.stdout.strip())
        if val > 0:
            return max(1, int(val))
    except Exception:
        pass

    # 3) Full decode duration fallback via ffmpeg -f null -
    cmd_null = ["ffmpeg", "-i", str(file_path), "-f", "null", "-"]
    res_n = subprocess.run(cmd_null, capture_output=True, text=True, check=False)
    matches = re.findall(r"time=(\d{2}):(\d{2}):(\d{2}\.\d+)", res_n.stderr or "")
    if matches:
        hh, mm, ss = matches[-1]
        total = int(hh) * 3600 + int(mm) * 60 + float(ss)
        if total > 0:
            return max(1, int(total))
    return 0


GEMINI_DIRECT_EXTS = {".mp3", ".m4a", ".wav", ".aac", ".ogg", ".flac", ".webm"}


def convert_chunk_to_mp3_ffmpeg(input_path: Path, out_path: Path) -> Path:
    # Fast lightweight path: return directly if already a Gemini-supported audio chunk <= 18 MB
    ext = input_path.suffix.lower()
    if ext in GEMINI_DIRECT_EXTS and input_path.stat().st_size <= 18 * 1024 * 1024:
        return input_path
    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(input_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-b:a", "32k",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg convert failed: {proc.stderr[-400:]}")
    return out_path


def split_audio_ffmpeg(input_path: Path, out_dir: Path, chunk_sec: int = CHUNK_SECONDS) -> List[Path]:
    ext = input_path.suffix.lower()
    # 1) Try ultra-fast stream-copy splitting (1-3 seconds, zero re-encoding, zero CPU spike)
    if ext in GEMINI_DIRECT_EXTS:
        fast_ext = ext if ext != ".webm" else ".webm"
        pattern_fast = out_dir / f"chunk_%04d{fast_ext}"
        cmd_fast = [
            "ffmpeg",
            "-y",
            "-i", str(input_path),
            "-vn",
            "-c:a", "copy",
            "-f", "segment",
            "-segment_time", str(chunk_sec),
            "-reset_timestamps", "1",
            str(pattern_fast),
        ]
        proc_fast = subprocess.run(cmd_fast, capture_output=True, text=True, check=False)
        fast_chunks = sorted(out_dir.glob(f"chunk_*{fast_ext}"))
        if proc_fast.returncode == 0 and fast_chunks:
            return fast_chunks
        for f in fast_chunks:
            try:
                f.unlink()
            except Exception:
                pass

    # 2) Fallback: lightweight mono 16kHz 32kbps MP3 (no heavy loudnorm filter)
    pattern = out_dir / "chunk_%04d.mp3"
    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(input_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-b:a", "32k",
        "-f", "segment",
        "-segment_time", str(chunk_sec),
        "-reset_timestamps", "1",
        str(pattern),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg split failed: {proc.stderr[-400:]}")
    chunks = sorted(out_dir.glob("chunk_*.mp3"))
    if not chunks:
        raise RuntimeError("FFmpeg produced no audio chunks.")
    return chunks


def wait_for_file_active(client: genai.Client, uploaded_file: Any, timeout_sec: int = 90) -> Any:
    current = uploaded_file
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        state_obj = getattr(current, "state", None)
        state_name = getattr(state_obj, "name", str(state_obj or "")).upper()
        if state_name in ("", "ACTIVE"):
            return current
        if state_name == "FAILED":
            raise RuntimeError("Gemini Files API failed to process audio chunk.")
        time.sleep(1.5)
        current = client.files.get(name=current.name)
    raise RuntimeError("Timed out waiting for uploaded audio chunk to become ACTIVE.")


def is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        code in msg
        for code in ("429", "503", "500", "504", "404", "resource_exhausted", "unavailable", "high demand", "overloaded", "deadline")
    )


def call_with_retry(fn_for_model, retries_per_model: int = 3):
    last_exc = None
    delays = (4, 8, 15)
    for model_name in MODEL_CHAIN:
        for attempt in range(retries_per_model):
            try:
                return fn_for_model(model_name)
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if "404" in msg or "not found" in msg or "no longer available" in msg:
                    break
                if is_retryable_error(exc):
                    if attempt < retries_per_model - 1:
                        time.sleep(delays[min(attempt, len(delays) - 1)])
                        continue
                    break
                raise
    raise last_exc


AUDIO_MIME_MAP = {
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".aac": "audio/aac",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}


def extract_speaker_roster(transcript: List[Dict[str, str]], max_speakers: int = 12) -> str:
    """Summarize distinct speaker labels seen so far with a brief sample for cross-chunk continuity."""
    if not transcript:
        return ""
    seen: Dict[str, str] = {}
    for seg in transcript:
        spk = (seg.get("speaker") or "").strip()
        txt = (seg.get("text") or "").strip()
        if not spk or spk.lower() == "speaker":
            continue
        if spk not in seen and txt:
            seen[spk] = txt[:90]
        if len(seen) >= max_speakers:
            break
    if not seen:
        return ""
    return "\n".join(f'- {spk}: e.g. "{sample}"' for spk, sample in seen.items())


def transcribe_chunk(
    client: genai.Client,
    chunk_path: Path,
    offset_sec: int,
    language: str,
    prev_context: str,
    speaker_roster: str = "",
    max_chunk_sec: int = CHUNK_SECONDS,
    gender_map: Optional[Dict[str, str]] = None,
) -> List[Dict[str, str]]:
    mime_type = AUDIO_MIME_MAP.get(chunk_path.suffix.lower(), "audio/mpeg")
    uploaded = wait_for_file_active(
        client,
        client.files.upload(file=str(chunk_path), config={"mime_type": mime_type}),
    )
    prompt = (
        "You are an elite Myanmar and English corporate speech-to-text transcriber.\n"
        f"Language mode: {language} (Myanmar + English code-switching is very common; keep spoken English words, acronyms, numbers, amounts, percentages, and dates intact inside Myanmar sentences—do NOT translate or paraphrase).\n"
        "CRITICAL QUALITY RULES:\n"
        "1. COMPLETENESS: Transcribe EVERY spoken utterance from the very first second to the very last second of this audio chunk. Do NOT summarize, skip quiet remarks, omit transitions, or stop early.\n"
        "2. SCRIPT PURITY: Output ONLY Myanmar Unicode script and English ASCII letters, digits, and standard punctuation. STRICTLY FORBIDDEN to output Telugu, Gujarati, Hindi, Arabic, Lao, Thai, Japanese, Korean, or Chinese characters.\n"
        "3. CONTEXTUAL & ADVISORY FINANCE GLOSSARY ACCURACY: Use surrounding conversation context to resolve soft/fast speech and Myanmar-accented English correctly (never output phonetic nonsense or Burmese transliteration for English finance terms). Keep these corporate finance, accounting, tax, audit, and advisory terms in clean English:\n"
        "   - Mishearing fixes: CAPEX (not capes), OPEX, Power BI / BI (not DVI), Sales Mix (not save miss/semi-miss), Receivables / AR Days (not receiver), Forecast (not focus), Retail (not retry), P&L (not PRN/P N), G&A (not G&R/GNA), Journal Entry (not ဂျာနယ်အက်ထရီ), Finished Goods (not ဖ်နက် ကွတ်စ်), Manual (not မန်နျူရယ်).\n"
        "   - Reporting & Accounting: P&L, Income Statement, Balance Sheet, Cash Flow Statement, Trial Balance, General Ledger (GL), Sub-Ledger, Chart of Accounts, Journal Entry, Debit, Credit, Accrual, Prepayment, Deferred Revenue, Suspense Account, Retained Earnings, Dividend Distribution, Minority Interest, Consolidation, Intercompany, IFRS, IAS, MFRS, Audit Trail, Materiality.\n"
        "   - Inventory & COGS: Opening Balance, Closing Balance, Finished Goods, Work-in-Progress (WIP), Raw Materials, Raw Consumption, COGS, Inventory Valuation, WAC (Weighted Average Cost), FIFO, LIFO, NRV, Stock Count, Inventory Variance, Inventory Adjustment, Write-off, Scrap, BOM, Landed Cost.\n"
        "   - Fixed Assets & PPE: PPE, PPE Register, Asset List, CAPEX, OPEX, Depreciation, Accumulated Depreciation, Net Book Value (NBV), Useful Life, Residual Value, Revaluation, Impairment, Disposal, Capitalization, Machinery, Electrical Equipment, Intangible Assets, Goodwill, Amortization, Lease (IFRS 16).\n"
        "   - Working Capital, Treasury & Tax: Bank Overdraft (OD — never write 'Overdraft (O/T)'), Carriage Inward (never write 'Carrying Inward'), AR / DSO, AP / DPO, DIO, Cash Conversion Cycle (CCC), Bad Debt Provision, Aging Schedule, Credit Term, Bank Reconciliation, Petty Cash, FX Gain/Loss, Exchange Rate, Debt Servicing, Loan Covenant, Commercial Tax (CT), Corporate Income Tax (CIT), Withholding Tax (WHT), Specific Goods Tax (SGT), Transfer Pricing, License Fee, Legal Fee, Overhead.\n"
        "   - FP&A, Advisory & Valuation: Budget, Rolling Forecast, Variance Analysis, Sales Mix, Gross Profit (GP/GPM), Contribution Margin, Break-Even, EBITDA, EBIT, Net Profit Margin, ROE, ROA, ROIC, Debt-to-Equity, Current Ratio, Quick Ratio, DCF, WACC, Terminal Value, NPV, IRR, Payback Period, Enterprise Value (EV), Equity Value, EV/EBITDA, P/E, Due Diligence (FDD/LDD/TDD), Feasibility Study, M&A, Joint Venture (JV), SPA, Term Sheet, CFO, Internal Control, Key Control, Segregation of Duties (SoD), Risk Register, SOP, Reconciliation, KPI, ERP, Deadline, Due.\n"
        "   - Academic & University Terms (keep clean English across ALL subjects—do NOT force finance meanings onto non-finance lectures):\n"
        "     * Business, Economics & Management: GDP, Inflation, CPI, Fiscal Policy, Monetary Policy, Supply and Demand, Elasticity, Equilibrium, Marginal Cost, Opportunity Cost, Market Share, SWOT, PESTEL, Porter's Five Forces, KPI, OKR, CRM, Supply Chain, Logistics, Branding, Segmentation, Targeting, Positioning (STP), Conversion Rate, Retention, Churn, Leadership, Motivation, Organizational Behavior, Recruitment, Performance Appraisal.\n"
        "     * IT, Software & Data: Algorithm, Data Structure, Database, SQL, NoSQL, API, REST, Backend, Frontend, Cloud Computing, Microservices, Deployment, Git, Repository, CI/CD, Machine Learning (ML), Deep Learning, Neural Network, Dataset, Overfitting, Accuracy, Precision, Recall, Cybersecurity, Encryption, Authentication, Authorization, Token, OAuth, Latency, Bandwidth.\n"
        "     * Research, Statistics & Law: Hypothesis, Null Hypothesis, Literature Review, Methodology, Qualitative, Quantitative, Sample Size, Population, Correlation, Regression, P-value, Standard Deviation, Variance, Confidence Interval, Bias, Plagiarism, Citation, APA, Statute, Tort, Liability, Contract, Jurisdiction, Precedent, Intellectual Property (IP), Copyright, Compliance.\n"
        "     * Science, Engineering & Medicine: Thermodynamics, Voltage, Current, Resistance, Frequency, Torque, Catalyst, Molecule, Equilibrium, Anatomy, Physiology, Diagnosis, Symptom, Pathology, Pharmacology, Dosage, Side Effect, Contraindication, Hypertension, Diabetes, Antibiotic, Vaccine, Immunity, Vital Signs, Clinical Trial.\n"
        "4. NATURAL JOINED BURMESE SPACING: Write natural, properly joined Myanmar words—NEVER put spaces between every syllable. Correct: 'အရောင်းပမာဏ တိုးတက်လာပါတယ်'. Wrong: 'အ ရောင်း ပ မာ ဏ တိုး တက် လာ ပါ တယ်'. Add spaces ONLY at natural phrase boundaries or around English terms/numbers.\n"
        "5. NO REPETITIONS OR LOOPS: Never repeat the same filler word (e.g., 'ဟုတ်') or short phrase (e.g., 'အဲ့ဒီလိုမျိုး လေး ပေါ့ ။') more than twice in a row. Never loop or re-transcribe earlier sentences.\n"
        "6. STRICT SPEAKER DIARIZATION (CRITICAL):\n"
        "   - Listen carefully to vocal pitch, gender, timbre, speaking pace, and role cues to separate EVERY distinct speaker.\n"
        "   - Start a NEW line with a new timestamp EVERY time the speaker changes (never merge two speakers' dialogue or Q&A into one line, even for short interjections like 'ဟုတ်ကဲ့' or follow-up questions).\n"
        "   - Label speakers consistently as 'Speaker 1 (Male)', 'Speaker 2 (Female)', 'Speaker 3 (Male)', etc. If a speaker's name or clear role is spoken/introduced in the audio, include it consistently in parentheses.\n"
        "   - Pay special attention to separating DIFFERENT SAME-GENDER voices during Q&A or back-and-forth (e.g., if two men converse, label them 'Speaker 1 (Male)' and 'Speaker 3 (Male)'—do NOT merge both into Speaker 1).\n"
        "   - NEVER add filler words like '(စကားပြော)' to speaker labels, and NEVER change a speaker's gender tag mid-meeting.\n"
        "   - Do NOT default every line to 'Speaker 1' unless only one person actually speaks throughout the chunk.\n"
        f"7. TIMESTAMPS: Always use [HH:MM:SS] starting from up to [{format_hhmmss(max_chunk_sec)}] (do NOT put minutes in the hours slot). Never invent timestamps past the chunk end.\n"
        "8. OUTPUT FORMAT (one speaker turn per line):\n"
        " Speaker 1 (Male): Exact verbatim spoken words\n"
        " Speaker 2 (Female): Next speaker's exact words\n"
    )
    if speaker_roster:
        prompt += (
            "\nKNOWN SPEAKERS FROM EARLIER CHUNKS (match by role/context/voice clues when continuing):\n"
            f"{speaker_roster}\n"
        )
    if prev_context:
        prompt += (
            "\nCONTINUITY CONTEXT ONLY (DO NOT RE-TRANSCRIBE OR REPEAT THESE LINES—start strictly after them):\n"
            f"{prev_context}\n"
        )

    try:
        resp = call_with_retry(
            lambda model_name: client.models.generate_content(
                model=model_name,
                contents=[prompt, uploaded],
                config=types.GenerateContentConfig(temperature=0.1, max_output_tokens=16384),
            )
        )
        raw_tx = (resp.text or "").strip()
        segs = parse_transcript_lines(
            raw_tx,
            offset_sec,
            max_chunk_sec=max_chunk_sec,
            gender_map=gender_map,
        )
        if not segs and raw_tx:
            # Fallback when Gemini returned clean spoken text without "Speaker 1:" line prefixes
            cleaned_lines = [
                clean_text_artifacts(ln.strip())
                for ln in raw_tx.splitlines()
                if ln.strip() and len(ln.strip()) >= 8
            ]
            # Ignore obvious "no speech" / "[music]" markers
            meaningful = [
                ln for ln in cleaned_lines
                if not re.match(r"^\[?(?:music|silence|no speech|inaudible|applause|background noise)\]?$", ln, re.IGNORECASE)
            ]
            if meaningful:
                joined = " ".join(meaningful)
                segs = [{
                    "time": format_hhmmss(offset_sec),
                    "speaker": "Speaker 1",
                    "text": joined[:12000],
                }]
        return segs
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass


def synthesize_notes(client: genai.Client, transcript: List[Dict[str, str]], mode: str, title_hint: str, language: str = "bilingual") -> Dict[str, Any]:
    full_text = "\n".join(f"[{t['time']}] {t['speaker']}: {t['text']}" for t in transcript)
    seg_count = len(transcript)
    last_time = transcript[-1]["time"] if transcript else "00:00:00"

    if mode == "meeting":
        if seg_count >= 120:
            depth_guide = "This is a LONG, detailed meeting. Write a rich, comprehensive 3–4 paragraph Executive Summary covering context/purpose, all major themes, critical numbers/risks/issues, key agreements, and immediate priorities. You MUST extract at least 12–20+ highly specific [Topic Name] discussion bullets covering EVERY distinct section (beginning, middle, and end) and EVERY concrete Action Item mentioned (do not over-compress into 3 rows)."
        elif seg_count >= 40:
            depth_guide = "This is a MEDIUM-length meeting. Write a thorough 2–3 paragraph Executive Summary covering purpose, main findings/themes, figures, and outcomes. Extract 8–15 specific discussion bullets."
        else:
            depth_guide = "This is a SHORT meeting. Write a thorough 1–2 paragraph Executive Summary capturing every key point without losing detail. Extract every concrete point discussed."

        prompt = f"""You are a Chief-of-Staff level Myanmar executive advisor. Analyze the ENTIRE bilingual transcript below (approx. duration {last_time}, {seg_count} utterances) and produce an executive-grade, comprehensive, hyper-specific Myanmar Meeting Note.

LENGTH & COVERAGE TARGET:
{depth_guide}

STRICT QUALITY RULES:
1. SCRIPT PURITY & CLEAN BURMESE: Output ONLY natural Myanmar Unicode and English ASCII letters/digits/punctuation. STRICTLY FORBIDDEN to leak any Telugu, Gujarati, Hindi, Arabic, Lao, Thai, Japanese, Korean, or Chinese characters. Write smooth, grammatical, executive Myanmar prose with properly joined Burmese words (no syllable-by-syllable spaces).
2. ADVISORY FINANCE TERM NORMALIZATION & NO PHONETIC TRANSLITERATION: Normalize 'Overdraft (O/T)' -> 'Bank Overdraft (OD)' and 'Carrying Inward' -> 'Carriage Inward'. Silently correct obvious ASR mishearings into proper corporate English terms (e.g., capes→CAPEX, DVI→Power BI/BI, save miss/semi-miss→Sales Mix, receiver→Receivables, focus→Forecast, retry→Retail, PRN/P N→P&L, G&R/GNA→G&A, မန်နေဂျင်ယာ့ဒ်→Management, Performance Management = လုပ်ငန်းစွမ်းဆောင်ရည် စီမံခန့်ခွဲမှု, NOT ဖျော်ဖြေမှု). KEEP ALL standard English accounting, finance, tax, audit, valuation, and advisory terms in clean English instead of phonetic Burmese transliteration (e.g., write 'Finished Goods', NOT 'ဖ်နက် ကွတ်စ်'; 'Journal Entry', NOT 'ဂျာနယ်အက်ထရီ'; 'Manual', NOT 'မန်နျူရယ်'; 'Inventory', NOT 'အင်ဗင်တရီ'; and keep P&L, Balance Sheet, Cash Flow, Trial Balance, General Ledger, Opening/Closing Balance, WIP, COGS, WAC, FIFO, NRV, PPE Register, CAPEX, OPEX, Accumulated Depreciation, Net Book Value (NBV), Useful Life, Impairment, AR/AP/DSO/DPO/DIO, Working Capital, Bank Reconciliation, WHT, CT, CIT, SGT, License Fee, Overhead, EBITDA, EBIT, DCF, WACC, NPV, IRR, EV, Due Diligence, Feasibility Study, M&A, JV, IFRS/IAS, Internal Control, SoD, KPI, ERP in English). Proofread Burmese spelling carefully (e.g., 'ထည့်ရန်' NOT 'ထ်ထည့်ရန်', 'စက်ယန္တရား' NOT 'စက်ယတရား', 'အဓိကထား', 'ကလိုင်းယင့်', 'စာရင်းမှတ်တမ်းများ').
3. MYANMAR UNIT & FIGURE SANITY CHECK: Carefully distinguish Myanmar monetary units: သိန်း (lakhs = 100,000), သန်း (million = 1,000,000), and ဘီလီယံ (billion = 1,000,000,000). Cross-check figures against the meeting's overall scale (e.g., if annual revenue is ~90B–96B or annual G&A is ~7.8B, a monthly figure of '1,300' is far more likely '1,300 သိန်း (0.13B)' than '1.3B'). If the unit or a count conflicts across the transcript (e.g., 6 vs 8 vehicles), explicitly flag it as '(ယူနစ်/ကိန်းဂဏန်း ပြန်လည်အတည်ပြုရန်)' instead of guessing.
4. NO GENERIC SUMMARY: Do NOT write vague 2-sentence summaries. Synthesize the entire arc of the meeting from beginning to end—why the meeting happened, every major topic debated, key figures/amounts/percentages/dates, root causes/blockers, major conclusions, and what happens next.
5. HYPER-SPECIFIC "discussions": FORBIDDEN to write vague bullets like "ဘတ်ဂျက်ကိစ္စ ဆွေးနွေးခဲ့သည်" or "လုပ်ငန်းစဉ်များ သုံးသပ်ခဲ့သည်". Every single bullet MUST follow this standard:
   - Start with a concise topic label, e.g. "[Topic Name] ..."
   - State specifically WHAT happened, WHO raised or argued what (speaker/role if mentioned), EXACT figures/names/systems/documents/timelines mentioned, the root cause or risk identified, and the conclusion or open question.
   - Include concrete detail from EVERY major section of the transcript (beginning, middle, and end).
6. SPECIFIC 'decisions' & 'actionItems':
   - 'decisions': Record every clear approval, rejection, rule change, policy direction, or agreement with exact scope/numbers/conditions.
   - 'actionItems': Extract every actionable next step mentioned or implied. 'owner' MUST be the exact person/team/role named (or 'To Confirm' if genuinely unnamed). 'task' MUST be concrete and executable—specify exact document, system, report, check, or follow-up (NEVER write generic phrases like 'ဆက်လက်ဆောင်ရွက်ရန်' or 'ပြင်ဆင်ရန်'). 'deadline' MUST state the exact date/day/timeframe mentioned (or 'TBD').
7. FACTUAL DISCIPLINE: Never invent names, numbers, or deadlines not grounded in the transcript.

Title hint (label only — NOT a factual source): {title_hint}
Full Transcript:
{full_text}

Return valid JSON ONLY:
{{
  "title": "Specific descriptive meeting title",
  "output": {{
    "summary": "Comprehensive multi-paragraph Myanmar executive summary covering the whole meeting",
    "discussions": ["[Topic 1] Detailed specific point with facts, numbers, context, and outcome", "[Topic 2] ..."],
    "decisions": ["Specific decision 1 with scope/details"],
    "actionItems": [{{"owner": "Exact Owner/Team", "task": "Concrete specific deliverable/action in smooth Myanmar", "deadline": "Exact date/timeframe or TBD"}}]
  }}
}}"""
    elif mode == "lecture":
        if seg_count >= 120:
            depth_guide = (
                "This is a LONG lecture/webinar/training. Write a thorough 3–4 paragraph Overview. "
                "Extract 12–20 specific study bullets in 'discussions'. "
                "Extract 6–10 'keyTerms' (important English/technical terms with concise Myanmar definitions). "
                "Extract any genuine warnings/common mistakes in 'examTips' (empty [] if none). "
                "Write 4–5 active-recall 'selfCheck' study questions grounded strictly in the lecture."
            )
        elif seg_count >= 40:
            depth_guide = (
                "This is a MEDIUM-length lecture/webinar/training. Write a clear 2–3 paragraph Overview. "
                "Extract 8–14 specific study bullets in 'discussions'. "
                "Extract 4–7 'keyTerms'. "
                "Extract any genuine warnings/common mistakes in 'examTips' (empty [] if none). "
                "Write 3–4 active-recall 'selfCheck' study questions grounded strictly in the lecture."
            )
        else:
            depth_guide = (
                "This is a SHORT lecture/tutorial/training clip. Keep it crisp and uncluttered! "
                "Write a focused 1–2 paragraph Overview. "
                "Extract 4–8 specific study bullets in 'discussions'. "
                "Extract 2–4 genuinely useful 'keyTerms' (important terms/brand concepts with concise Myanmar definitions). "
                "Leave 'examTips' as [] unless the speaker explicitly warns against a mistake. "
                "Leave 'selfCheck' as [] (or at most 1–2 simple questions if clearly educational)."
            )

        prompt = f"""You are an expert Myanmar academic & business educator. Convert the bilingual lecture/webinar/training transcript below (approx. duration {last_time}, {seg_count} utterances) into a structured, study-ready **Lecture / Webinar Note** (NOT a meeting note).

LENGTH & COVERAGE TARGET:
{depth_guide}

STRICT RULES FOR LECTURE / WEBINAR NOTE:
1. NO MEETING-NOTE LANGUAGE: Strictly AVOID phrases like 'ယခု အစည်းအဝေးတွင်', 'ဆွေးနွေးခဲ့ကြသည်', 'ဆွေးနွေးထားပါသည်', 'သဘောတူဆုံးဖြတ်ခဲ့သည်။'. Write naturally as educational/training notes (e.g., 'ဤသင်ခန်းစာတွင် ... ကို ရှင်းလင်းဖော်ပြထားပါသည်။', '... ကို လေ့ကျင့်သင်ကြားပေးထားပါသည်။').
2. SCRIPT PURITY, ENGLISH FINANCE TERMS & NATURAL BURMESE: Output ONLY natural Myanmar Unicode and English technical/academic/brand/financial terms. Keep standard English academic terms across ALL disciplines (economics, management, marketing, IT/AI, statistics/research, law, engineering, medicine/health) as well as accounting, finance, tax, audit, valuation, and advisory terms (e.g., Finished Goods, Journal Entry, COGS, WAC, PPE Register, Opening/Closing Balance, NBV, Accumulated Depreciation, EBITDA, DCF, WACC, NPV, IRR, Due Diligence, IFRS, Internal Control, SoD, WHT, CT, CIT, ERP) in clean English rather than phonetic Burmese transliteration. Do not leak foreign scripts. Double-check Burmese spelling and complete words (e.g., 'အဓိကထား', 'ကလိုင်းယင့်', 'စာရင်းမှတ်တမ်းများ', 'ထည့်ရန်', 'စက်ယန္တရား').
3. ACCURATE TAGS IN "discussions":
   - Use '[Key Concept]' for core ideas/principles.
   - Use '[Rule/Formula]' ONLY for exact rules, conditions, exceptions, or formulas.
   - Use '[Framework]' ONLY when the speaker presents a real named model or step-by-step method (do NOT tag a general training goal as '[Framework]').
   - Use '[Example]' for concrete examples, numbers, or case studies.
   - Use '[Practical Takeaway]' for actionable advice or how to apply the lesson.
4. STUDENT VALUE FIELDS:
   - 'keyTerms': array of {{"term": "Exact English/Technical Term", "definition": "Short, clear Myanmar explanation strictly from the lecture"}}.
   - 'examTips': array of strings for explicit warnings, common mistakes, or "don't confuse X with Y" points stated by the speaker (return [] if none).
   - 'selfCheck': array of {{"q": "Short active-recall study question grounded strictly in the lecture", "a": "Concise 1–2 line grounded Myanmar answer"}} objects (return [] for very short clips).
5. NO FAKE DECISIONS OR ACTION ITEMS: Always return empty arrays [] for both 'decisions' and 'actionItems'.
6. FACTUAL DISCIPLINE: Never invent facts, definitions, formulas, or exam tips not grounded in the transcript.

Title hint (label only — NOT a factual source): {title_hint}
Full Transcript:
{full_text}

Return valid JSON ONLY:
{{
  "title": "Descriptive lecture/webinar topic title",
  "output": {{
    "summary": "Clear Myanmar Overview of what is taught and the main learning outcomes",
    "discussions": ["[Key Concept] ...", "[Example] ...", "[Practical Takeaway] ..."],
    "keyTerms": [{{"term": "Technical Term", "definition": "Concise Myanmar meaning"}}],
    "examTips": [],
    "selfCheck": [],
    "decisions": [],
    "actionItems": []
  }}
}}"""
    else:
        if seg_count >= 120:
            depth_guide = "This is a LONG recording. Write a rich, clear 3–4 paragraph overview capturing the entire storyline/argument and all key facts, figures, and conclusions. Extract 10–18 specific key-point bullets covering beginning, middle, and end."
        elif seg_count >= 40:
            depth_guide = "This is a MEDIUM-length recording. Write a clear 2–3 paragraph overview covering the core message, facts, and takeaways. Extract 6–12 specific key-point bullets."
        else:
            depth_guide = "This is a SHORT recording (e.g., news clip, video, podcast segment, lecture, or voice note). Write a crisp, informative 1–2 paragraph summary covering every important fact and takeaway without padding. Extract 3–8 specific key-point bullets."

        prompt = f"""You are an expert Myanmar editor and analyst. Summarize the bilingual audio transcript below (approx. duration {last_time}, {seg_count} utterances) as a clean, objective **General Summary** (NOT a meeting note).

LENGTH & COVERAGE TARGET:
{depth_guide}

STRICT RULES FOR GENERAL SUMMARY:
1. NO MEETING-NOTE LANGUAGE (CRITICAL): Do NOT frame this as a meeting unless the transcript is explicitly an organizational meeting. Strictly AVOID phrases like 'ယခု အစည်းအဝေးတွင်', 'ဆွေးနွေးခဲ့ကြသည်', 'တင်ပြခဲ့သည်', 'အစည်းအဝေးဆုံးဖြတ်ချက်', or ending the title with 'ဆွေးနွေးချက်'. Instead, write naturally as a factual summary of the audio/video/news/talk (e.g., 'ယခု အသံဖိုင်/သတင်းတွင် ...', '... ဟု ဖော်ပြထားသည်။', '... ဖြစ်ပေါ်လျက်ရှိသည်။').
2. SCRIPT PURITY, ENGLISH FINANCE TERMS & NATURAL BURMESE: Output ONLY natural Myanmar Unicode and English ASCII letters/digits/punctuation. STRICTLY FORBIDDEN to leak any Telugu, Gujarati, Hindi, Arabic, Lao, Thai, Japanese, Korean, or Chinese characters. Keep standard English business, finance, accounting, tax, audit, valuation, and advisory terms (e.g., Finished Goods, Journal Entry, Manual, Inventory, Opening/Closing Balance, COGS, WAC, PPE, NBV, Depreciation, EBITDA, DCF, WACC, Due Diligence, IFRS, WHT, CT, CIT, Internal Control, KPI) in clean English rather than phonetic Burmese transliteration. Use properly joined Burmese words and proofread spelling carefully.
3. FACTUAL KEY POINTS ("discussions"): Extract crisp, information-dense takeaway bullets starting with a short topic tag (e.g., '[ခေါင်းစဉ်] ...'). Include exact names, numbers, dates, locations, and cause-effect details grounded strictly in the transcript. Do NOT end bullets with 'ဆွေးနွေးခဲ့သည်။' or 'တင်ပြခဲ့သည်။'.
4. IGNORE OBVIOUS OUTRO/AD NOISE: If the very last line is an unrelated background ad or stray noise, omit it from the summary.
5. NO DECISIONS OR ACTION ITEMS: Always return empty arrays [] for both 'decisions' and 'actionItems'.
6. FACTUAL DISCIPLINE: Never invent facts, names, dates, or figures not stated in the transcript.

Title hint (label only — NOT a factual source): {title_hint}
Full Transcript:
{full_text}

Return valid JSON ONLY:
{{
  "title": "Concise descriptive topic title (do NOT end with ဆွေးနွေးချက်)",
  "output": {{
    "summary": "Clear, natural, non-meeting Myanmar general summary covering all key facts and context",
    "discussions": ["[Key Point 1] Concrete factual takeaway with exact figures/names/context", "[Key Point 2] ..."],
    "decisions": [],
    "actionItems": []
  }}
}}"""

    if language == "en":
        lang_override = (
            "\n\nOUTPUT LANGUAGE (STRICT — HIGHEST PRIORITY): Write EVERY single field "
            "(title, summary, discussions, decisions, actionItems, keyTerms, examTips, selfCheck) "
            "strictly in clear, natural, professional ENGLISH ONLY. "
            "Do NOT write Burmese/Myanmar script (except unavoidable proper names if strictly needed)."
        )
    elif language == "my":
        lang_override = (
            "\n\nOUTPUT LANGUAGE (STRICT — HIGHEST PRIORITY): Write EVERY single field "
            "in clear, natural Myanmar Unicode (Burmese), keeping only standard proper nouns, "
            "acronyms, or essential technical terms in English."
        )
    else:
        lang_override = (
            "\n\nOUTPUT LANGUAGE: Write natural Myanmar Unicode paired with clean English "
            "technical, business, finance, and academic terms (bilingual MM + EN)."
        )
    grounding_override = (
        "\n\nZERO-ASSUMPTION & STRICT TRANSCRIPT GROUNDING (MANDATORY FOR ALL MODES): "
        "Base EVERY single word strictly on what is explicitly stated in the Full Transcript above. "
        "Do NOT assume, guess, extrapolate, or inject outside facts from general knowledge, the Title hint, "
        "or filename. If the transcript does not explicitly contain enough information for a field "
        "(such as decisions, actionItems, keyTerms, examTips, or selfCheck), return an empty array [] "
        "instead of inventing or inferring content. Never pad missing details with assumptions."
    )
    burmese_quality_rule = (
        "\n\nBURMESE EDITORIAL QUALITY & ANTI-PADDING RULES (CRITICAL):\n"
        "1. NO FORCED ENGLISH FOR EVERYDAY/CULTURAL/RELIGIOUS TERMS: Even in MM+EN bilingual mode, "
        "keep English ONLY for genuine technical, business, finance, accounting, IT, engineering, medical, "
        "or specialized academic jargon (e.g., EBITDA, IFRS, WACC, API, SKU, Regression). "
        "NEVER leave ordinary everyday, family, cultural, or religious words in English (e.g., write ဗုဒ္ဓ / မြတ်စွာဘုရား "
        "NOT Buddha; မေတ္တာတရား NOT Loving Kindness; မျှော်လင့်ချက် NOT Expectation; စိတ်ဓာတ်/အတွေးအခေါ် NOT Mentality).\n"
        "2. ACCURATE CONCEPT PAIRING: Never merge two distinct Burmese concepts under one English label "
        "(e.g., မေတ္တာ != သည်းခံခြင်း; do not write 'မေတ္တာတရားနှင့် သည်းခံခြင်း (Loving Kindness)').\n"
        "3. NO REPETITION / SHORT-CLIP CAP: If the recording is under 5 minutes (approx. < 300s), extract at most "
        "4–5 distinct, non-overlapping key points. NEVER repeat the same core message in multiple bullets just to pad count.\n"
        "4. NATURAL BURMESE REGISTER & WORD CHOICE: Write smooth, idiomatic Burmese with ONE consistent tone "
        "(avoid stiff compounds like 'ဟောပြောချက်သင်ခန်းစာ' — use 'ဤဟောပြောချက်တွင်' or 'ယခုတရားတော်တွင်'; avoid awkward "
        "literals like 'အပြင်ပွဲများမှ ဖိစီးမှုများ' — use 'ပြင်ပမှ ဖိစီးမှုများ'; use context-appropriate gentle phrasing "
        "instead of harsh words like 'ဆိုးသွမ်း' for minor children behavior).\n"
        "5. DYNAMIC KEY TERMS (NO FORCED QUIZZES): In lecture mode, populate keyTerms ONLY when the speaker "
        "actually teaches/defines specialized academic, technical, or professional concepts. For sermons, motivational "
        "talks, or general reflections without specialized jargon, return keyTerms: [] instead of forcing everyday words."
    )
    prompt = prompt + lang_override + grounding_override + burmese_quality_rule

    resp = call_with_retry(
        lambda model_name: client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=16384,
                response_mime_type="application/json",
            ),
        )
    )
    raw_resp_text = resp.text or "{}"
    try:
        data = parse_json_safe(raw_resp_text)
    except json.JSONDecodeError:
        retry_prompt = (
            prompt
            + "\n\nCRITICAL JSON FORMATTING RETRY: Your previous output had a JSON syntax error. "
            "Return strictly valid RFC-8259 JSON ONLY. Escape any double quotes inside strings as \\\", "
            "include commas between ALL array elements and object fields, and avoid trailing commas."
        )
        retry_resp = call_with_retry(
            lambda model_name: client.models.generate_content(
                model=model_name,
                contents=retry_prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=16384,
                    response_mime_type="application/json",
                ),
            )
        )
        retry_text = retry_resp.text or raw_resp_text
        try:
            data = parse_json_safe(retry_text)
        except json.JSONDecodeError:
            data = _fallback_notes_from_raw(retry_text, title_hint)
    out = data.get("output", data)

    def _clean_item(val: Any) -> Any:
        if isinstance(val, str):
            return clean_text_artifacts(val)
        return val

    raw_actions = out.get("actionItems") or [] if mode == "meeting" else []
    clean_actions = []
    for a in raw_actions:
        if isinstance(a, dict):
            clean_actions.append({k: _clean_item(v) for k, v in a.items()})
        else:
            clean_actions.append(_clean_item(a))

    raw_terms = out.get("keyTerms") or [] if mode == "lecture" else []
    clean_terms = []
    for t in raw_terms:
        if isinstance(t, dict) and str(t.get("term", "")).strip():
            clean_terms.append({
                "term": clean_text_artifacts(str(t.get("term", ""))),
                "definition": clean_text_artifacts(str(t.get("definition", ""))),
            })

    clean_exam_tips = [_clean_item(x) for x in (out.get("examTips") or []) if str(x).strip()] if mode == "lecture" else []
    clean_self_check = []
    if mode == "lecture":
        for sc in (out.get("selfCheck") or []):
            if isinstance(sc, dict):
                q_txt = clean_text_artifacts(str(sc.get("q") or sc.get("question") or "")).strip()
                a_txt = clean_text_artifacts(str(sc.get("a") or sc.get("answer") or "")).strip()
                if q_txt:
                    clean_self_check.append({"q": q_txt, "a": a_txt})
            elif str(sc).strip():
                clean_self_check.append({"q": clean_text_artifacts(str(sc)).strip(), "a": ""})

    return {
        "title": clean_text_artifacts(str(data.get("title") or title_hint)),
        "output": {
            "summary": clean_text_artifacts(str(out.get("summary", ""))),
            "discussions": [_clean_item(x) for x in (out.get("discussions") or out.get("keyPoints") or [])],
            "decisions": [_clean_item(x) for x in (out.get("decisions") or [])] if mode == "meeting" else [],
            "actionItems": clean_actions,
            "keyTerms": clean_terms,
            "examTips": clean_exam_tips,
            "selfCheck": clean_self_check,
        },
    }


def process_job_worker(
    job_id: str,
    work_dir: Path,
    raw_files: List[Path],
    mode: str,
    language: str,
    filename: str,
    override_api_key: Optional[str] = None,
) -> None:
    job = JOBS[job_id]
    try:
        client = get_client(override_api_key)
        job["stage"] = "splitting"

        chunks_dir = work_dir / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)

        chunk_items: List[tuple[Path, int]] = []
        total_dur = 0
        if len(raw_files) == 1:
            raw_file = raw_files[0]
            total_dur = probe_duration_sec(raw_file)
            split_paths = split_audio_ffmpeg(raw_file, chunks_dir, CHUNK_SECONDS)
            for idx, sp in enumerate(split_paths):
                chunk_items.append((sp, idx * CHUNK_SECONDS))
        else:
            # Multi-chunk live recording: verify converted MP3 exists, otherwise fall back to original raw chunk
            offset = 0
            for idx, rf in enumerate(raw_files):
                if not rf.exists() or rf.stat().st_size == 0:
                    continue
                dur = probe_duration_sec(rf)
                out_mp3 = chunks_dir / f"live_chunk_{idx:04d}.mp3"
                chosen = None
                try:
                    convert_chunk_to_mp3_ffmpeg(rf, out_mp3)
                    if out_mp3.exists() and out_mp3.stat().st_size > 0:
                        chosen = out_mp3
                except Exception:
                    chosen = None
                if chosen is None:
                    chosen = rf
                if not chosen.exists() or chosen.stat().st_size == 0:
                    raise RuntimeError(f"Live audio chunk {idx + 1} is missing or empty ({rf.name}).")
                chunk_items.append((chosen, offset))
                actual_dur = dur or probe_duration_sec(chosen)
                offset += max(1, actual_dur)
                total_dur += max(1, actual_dur)

        if not chunk_items:
            raise RuntimeError("No valid audio chunks were received.")

        job["duration_sec"] = total_dur
        job["total_chunks"] = len(chunk_items)
        job["stage"] = "transcribing"

        all_transcript: List[Dict[str, str]] = []
        recent_norms: List[str] = []
        gender_map: Dict[str, str] = {}
        for idx, (cpath, offset_sec) in enumerate(chunk_items):
            prev_ctx = "\n".join(f"{t['speaker']}: {t['text']}" for t in all_transcript[-4:])
            roster = extract_speaker_roster(all_transcript)
            c_dur = probe_duration_sec(cpath) or CHUNK_SECONDS
            segs = transcribe_chunk(
                client,
                cpath,
                offset_sec,
                language,
                prev_ctx,
                roster,
                max_chunk_sec=max(CHUNK_SECONDS, c_dur),
                gender_map=gender_map,
            )
            # Cross-chunk deduplication to strip echoed prev_context lines
            for seg in segs:
                n_txt = norm_for_dedup(seg.get("text", ""))
                if len(n_txt) >= 12 and n_txt in recent_norms:
                    continue
                if n_txt:
                    recent_norms.append(n_txt)
                    if len(recent_norms) > 80:
                        recent_norms.pop(0)
                all_transcript.append(seg)
            job["completed_chunks"] = idx + 1
            job["transcript"] = all_transcript

        if not all_transcript:
            raise RuntimeError(
                "ဒီ audio/video ထဲမှာ စကားပြောသံ (speech) မတွေ့ရပါ — background music သီးသန့်ဖြစ်တာ သို့မဟုတ် အသံတိုးလွန်းတာ ဖြစ်နိုင်ပါတယ်။"
            )
        job["stage"] = "summarizing"
        synth = synthesize_notes(client, all_transcript, mode, filename, language=language)
        job["title"] = synth["title"]
        job["output"] = synth["output"]
        # Stage 2: Deduct minutes & unlock referral bonus if authenticated user job
        owner_id = job.get("user_id")
        if owner_id and _supabase_configured():
            used_min = max(1, int(math.ceil((job.get("duration_sec") or 60) / 60.0)))
            deduct_res = _supabase_rpc("deduct_minutes", {
                "p_user_id": owner_id,
                "p_minutes": used_min,
                "p_job_id": job_id,
                "p_mode": mode,
                "p_title": (synth["title"] or filename)[:160],
            })
            if deduct_res and isinstance(deduct_res, list) and deduct_res[0].get("success"):
                job["minutes_deducted"] = used_min
                job["remaining_minutes"] = deduct_res[0].get("remaining_minutes")
            _supabase_rpc("reward_referral_if_eligible", {
                "p_user_id": owner_id,
                "p_bonus_minutes": 30,
            })
        job["stage"] = "completed"
    except Exception as exc:
        job["stage"] = "failed"
        job["error"] = str(exc)
        if SENTRY_ACTIVE:
            sentry_sdk.capture_exception(exc)
        send_telegram_alert(
            f"Job Failed ({mode})",
            f"File: {filename}\nDuration: {job.get('duration_sec', 0)}s\nError: {type(exc).__name__}: {str(exc)[:600]}",
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    ffmpeg_ok = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
    return {
        "status": "ok",
        "version": app.version,
        "ffmpeg_available": ffmpeg_ok,
        "chunk_seconds": CHUNK_SECONDS,
        "passcode_required": bool(APP_PASSCODE),
        "server_has_key": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "sentry_enabled": SENTRY_ACTIVE,
        "telegram_alerts_enabled": bool(TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID),
        "supabase_configured": _supabase_configured(),
        "enforce_credits": ENFORCE_CREDITS,
    }


@app.get("/api/app-version")
def get_app_version():
    return {
        "latest_version": os.getenv("APP_LATEST_VERSION", "1.0.0").strip(),
        "min_supported_version": os.getenv("APP_MIN_VERSION", "1.0.0").strip(),
        "download_url": os.getenv(
            "APP_DOWNLOAD_URL",
            "https://github.com/zawooamk-art/Minuta_Mobile/releases/latest",
        ).strip(),
        "release_notes": os.getenv(
            "APP_RELEASE_NOTES",
            "Latest Minuta Beta release.",
        ).strip(),
        "support_url": os.getenv("APP_SUPPORT_URL", "").strip(),
    }


@app.post("/api/auth/verify")
def verify_auth(x_passcode: Optional[str] = Header(default=None)):
    verify_passcode(x_passcode)
    return {
        "authorized": True,
        "passcode_required": bool(APP_PASSCODE),
        "server_has_key": bool(os.getenv("GEMINI_API_KEY", "").strip()),
    }


@app.post("/api/jobs")
async def create_transcription_job(
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(default=None),
    files: Optional[List[UploadFile]] = File(default=None),
    mode: Literal["meeting", "summary", "lecture"] = Form("meeting"),
    language: Literal["bilingual", "my", "en"] = Form("bilingual"),
    x_passcode: Optional[str] = Header(default=None),
    x_gemini_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    auth_user = _resolve_optional_user(authorization, x_passcode)
    if not (x_gemini_key or "").strip() and not os.getenv("GEMINI_API_KEY", "").strip():
        raise HTTPException(
            status_code=400,
            detail="No Gemini API key configured on server or provided in X-Gemini-Key header.",
        )

    uploads: List[UploadFile] = []
    if files:
        uploads.extend([u for u in files if u is not None])
    elif file is not None:
        uploads.append(file)
    if not uploads:
        raise HTTPException(status_code=400, detail="No audio file uploaded.")

    job_id = str(uuid.uuid4())
    work_dir = Path(tempfile.mkdtemp(prefix=f"minuta_{job_id}_"))
    raw_paths: List[Path] = []
    for idx, up in enumerate(uploads):
        suffix = Path(up.filename or "audio.webm").suffix or ".webm"
        raw_path = work_dir / f"input_{idx:04d}{suffix}"
        with raw_path.open("wb") as out_f:
            while chunk := await up.read(1024 * 1024):
                out_f.write(chunk)
        raw_paths.append(raw_path)

    primary_name = uploads[0].filename or "Recorded Audio"

    if len(JOBS) >= MAX_STORED_JOBS:
        JOBS.popitem(last=False)

    JOBS[job_id] = {
        "job_id": job_id,
        "user_id": auth_user.get("id") if auth_user else None,
        "title": primary_name,
        "mode": mode,
        "language": language,
        "stage": "queued",
        "duration_sec": 0,
        "completed_chunks": 0,
        "total_chunks": 0,
        "transcript": [],
        "output": None,
        "error": None,
    }

    background_tasks.add_task(
        process_job_worker,
        job_id,
        work_dir,
        raw_paths,
        mode,
        language,
        primary_name,
        x_gemini_key,
    )
    return {"job_id": job_id, "status": "queued"}




class UrlJobRequest(BaseModel):
    url: str
    mode: Literal["meeting", "summary", "lecture"] = "summary"
    language: Literal["bilingual", "my", "en"] = "bilingual"
    title: Optional[str] = None


MAX_URL_AUDIO_BYTES = 60 * 1024 * 1024  # 60 MB safety cap
MAX_URL_DURATION_SEC = 7200             # 2 hours safety cap


def _validate_public_url(raw_url: str) -> str:
    import ipaddress
    import socket
    from urllib.parse import urlparse

    url = (raw_url or "").strip()
    if not url:
        raise HTTPException(status_code=400, detail="URL is required.")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(status_code=400, detail="Please provide a valid public http:// or https:// link.")
    host = parsed.hostname.lower().strip(".")
    if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1") or host.endswith(".local"):
        raise HTTPException(status_code=400, detail="Local or private URLs are not allowed.")
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
                raise HTTPException(status_code=400, detail="Private or internal IP addresses are not allowed.")
    except HTTPException:
        raise
    except socket.gaierror as exc:
        raise HTTPException(status_code=400, detail=f"Could not resolve hostname: {host}") from exc
    return url


def _download_audio_from_url(url: str, work_dir: Path) -> tuple[Path, str]:
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp is not installed on the server. Add yt-dlp to requirements.txt."
        ) from exc

    outtmpl = str(work_dir / "url_input.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 30,
        "retries": 2,
        "max_filesize": MAX_URL_AUDIO_BYTES,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "64",
            }
        ],
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if not info:
                raise RuntimeError("No media information found at this URL.")
            dur = info.get("duration") or 0
            if dur and dur > MAX_URL_DURATION_SEC:
                raise RuntimeError(
                    f"Video/audio is too long ({int(dur // 60)} min). Maximum supported link duration is 120 minutes."
                )
            title = str(info.get("title") or "Social Media Audio").strip()[:120]
            ydl.download([url])
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(
            "ဒီ link ကို server ကနေ တိုက်ရိုက်ဆွဲမရပါ (platform က block ထားတာ သို့မဟုတ် private link ဖြစ်နိုင်ပါတယ်)။ "
            "ဖုန်းထဲက download လုပ်ထားတဲ့ .mp4/.m4a/.mp3 ဖိုင်ကို Upload တင်ပေးပါ။"
        ) from exc

    candidates = sorted(
        [p for p in work_dir.glob("url_input.*") if p.is_file() and p.stat().st_size > 0],
        key=lambda p: (0 if p.suffix.lower() == ".mp3" else 1, -p.stat().st_size),
    )
    if not candidates:
        raise RuntimeError(
            "No downloadable audio stream was found at this link. Please download the video/audio and upload it directly."
        )
    chosen = candidates[0]
    if chosen.stat().st_size > MAX_URL_AUDIO_BYTES:
        raise RuntimeError("Downloaded audio exceeds the 60 MB limit for URL imports.")
    return chosen, title


def _process_url_job_worker(
    job_id: str,
    work_dir: Path,
    url: str,
    mode: str,
    language: str,
    title_override: Optional[str],
    x_gemini_key: Optional[str],
):
    job = JOBS.get(job_id)
    if not job:
        shutil.rmtree(work_dir, ignore_errors=True)
        return
    try:
        job["stage"] = "downloading"
        audio_path, fetched_title = _download_audio_from_url(url, work_dir)
        final_title = (title_override or fetched_title or "Social Media Audio").strip()
        job["title"] = final_title
        process_job_worker(
            job_id=job_id,
            work_dir=work_dir,
            raw_files=[audio_path],
            mode=mode,
            language=language,
            filename=final_title,
            override_api_key=x_gemini_key,
        )
    except Exception as exc:
        job["stage"] = "error"
        job["error"] = str(exc)
        send_telegram_alert(
            f"URL Job Failed ({mode})",
            f"URL: {url[:180]}\nError: {type(exc).__name__}: {str(exc)[:500]}",
        )
        shutil.rmtree(work_dir, ignore_errors=True)


@app.post("/api/jobs/from-url")
async def create_url_transcription_job(
    req: UrlJobRequest,
    background_tasks: BackgroundTasks,
    x_passcode: Optional[str] = Header(default=None),
    x_gemini_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    auth_user = _resolve_optional_user(authorization, x_passcode)
    if not (x_gemini_key or "").strip() and not os.getenv("GEMINI_API_KEY", "").strip():
        raise HTTPException(
            status_code=400,
            detail="No Gemini API key configured on server or provided in X-Gemini-Key header.",
        )
    safe_url = _validate_public_url(req.url)

    job_id = str(uuid.uuid4())
    work_dir = Path(tempfile.mkdtemp(prefix=f"minuta_url_{job_id}_"))

    if len(JOBS) >= MAX_STORED_JOBS:
        JOBS.popitem(last=False)

    initial_title = (req.title or "Social Media Audio").strip()
    JOBS[job_id] = {
        "job_id": job_id,
        "user_id": auth_user.get("id") if auth_user else None,
        "title": initial_title,
        "source_url": safe_url,
        "mode": req.mode,
        "language": req.language,
        "stage": "queued",
        "duration_sec": 0,
        "completed_chunks": 0,
        "total_chunks": 0,
        "transcript": [],
        "output": None,
        "error": None,
    }

    background_tasks.add_task(
        _process_url_job_worker,
        job_id,
        work_dir,
        safe_url,
        req.mode,
        req.language,
        req.title,
        x_gemini_key,
    )
    return {"job_id": job_id, "status": "queued"}

@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str, x_passcode: Optional[str] = Header(default=None)):
    verify_passcode(x_passcode)
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return JOBS[job_id]


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str, x_passcode: Optional[str] = Header(default=None)):
    verify_passcode(x_passcode)
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    del JOBS[job_id]
    return {"deleted": True}


@app.post("/api/summarize")
def resummarize(
    req: SummarizeRequest,
    x_passcode: Optional[str] = Header(default=None),
    x_gemini_key: Optional[str] = Header(default=None),
):
    verify_passcode(x_passcode)
    if not req.transcript:
        raise HTTPException(status_code=400, detail="Transcript is empty")
    try:
        client = get_client(x_gemini_key)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    transcript_dicts = [s.model_dump() for s in req.transcript]
    return synthesize_notes(client, transcript_dicts, req.mode, req.title or "Meeting Note", language=req.language)


class ExportDocxRequest(BaseModel):
    title: str = "Minuta Note"
    mode: Literal["meeting", "summary", "lecture"] = "meeting"
    duration_text: str = "00:00"
    output: Dict[str, Any] = {}
    transcript: List[Dict[str, Any]] = []
    transcript_only: bool = False


def _normalize_docx_text(text: str) -> str:
    import unicodedata

    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    s = re.sub(r"[\ufeff\u200e\u200f]", "", s)
    # Clean spacing between Myanmar punctuation / script and English words without touching decimals/times
    s = re.sub(r"([၊။])([^\s])", r"\1 \2", s)
    s = re.sub(r"([\u1000-\u109F])([A-Za-z])", r"\1 \2", s)
    s = re.sub(r"([A-Za-z])([\u1000-\u1049\u104C-\u109F])", r"\1 \2", s)
    s = re.sub(r"[ ]{2,}", " ", s)
    return s


def _set_run_font(
    run,
    latin_font: str = "Calibri",
    myanmar_font: str = "Myanmar Text",
    size_pt: float = 10.5,
    bold: bool = False,
    color_hex: str = "0F172A",
):
    from docx.shared import Pt, RGBColor
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    if run.text:
        run.text = _normalize_docx_text(run.text)

    run.font.name = latin_font
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.font.color.rgb = RGBColor.from_string(color_hex)

    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.get_or_add_rFonts()
    rFonts.set(qn("w:ascii"), latin_font)
    rFonts.set(qn("w:hAnsi"), latin_font)
    rFonts.set(qn("w:cs"), myanmar_font)
    rFonts.set(qn("w:eastAsia"), myanmar_font)

    half_pts = str(int(round(size_pt * 2)))
    szCs = rPr.find(qn("w:szCs"))
    if szCs is None:
        szCs = OxmlElement("w:szCs")
        rPr.append(szCs)
    szCs.set(qn("w:val"), half_pts)

    if bold:
        bCs = rPr.find(qn("w:bCs"))
        if bCs is None:
            bCs = OxmlElement("w:bCs")
            rPr.append(bCs)

    lang = rPr.find(qn("w:lang"))
    if lang is None:
        lang = OxmlElement("w:lang")
        rPr.append(lang)
    lang.set(qn("w:val"), "en-US")
    lang.set(qn("w:bidi"), "my-MM")


def _shade_paragraph(paragraph, fill_hex: str = "F8FAFC", left_border_hex: str = "4F46E5"):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    pPr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    pPr.append(shd)
    pBdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "18")
    left.set(qn("w:space"), "8")
    left.set(qn("w:color"), left_border_hex)
    pBdr.append(left)
    pPr.append(pBdr)


def _shade_cell(cell, fill_hex: str = "F1F5F9"):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def _build_real_docx_bytes(req: ExportDocxRequest) -> bytes:
    from docx import Document
    from docx.shared import Mm, Pt
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    doc = Document()
    section = doc.sections[0]
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.top_margin = Mm(15)
    section.bottom_margin = Mm(15)
    section.left_margin = Mm(14)
    section.right_margin = Mm(14)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    n_rPr = normal.element.get_or_add_rPr()
    rFonts = n_rPr.get_or_add_rFonts()
    rFonts.set(qn("w:ascii"), "Calibri")
    rFonts.set(qn("w:hAnsi"), "Calibri")
    rFonts.set(qn("w:cs"), "Myanmar Text")
    rFonts.set(qn("w:eastAsia"), "Myanmar Text")
    n_szCs = OxmlElement("w:szCs")
    n_szCs.set(qn("w:val"), "21")
    n_rPr.append(n_szCs)
    n_lang = OxmlElement("w:lang")
    n_lang.set(qn("w:val"), "en-US")
    n_lang.set(qn("w:bidi"), "my-MM")
    n_rPr.append(n_lang)

    mode_labels = {
        "meeting": "MEETING NOTE",
        "lecture": "LECTURE NOTE",
        "summary": "GENERAL SUMMARY",
    }
    label = "FULL TRANSCRIPT" if req.transcript_only else mode_labels.get(req.mode, "MEETING NOTE")

    p_brand = doc.add_paragraph()
    p_brand.paragraph_format.space_before = Pt(0)
    p_brand.paragraph_format.space_after = Pt(2)
    _set_run_font(p_brand.add_run(f"MINUTA · {label}"), size_pt=8.5, bold=True, color_hex="4F46E5")

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(4)
    _set_run_font(p_title.add_run(req.title or "Minuta Note"), size_pt=16, bold=True, color_hex="0F172A")

    date_str = datetime.now().strftime("%Y-%m-%d")
    p_meta = doc.add_paragraph()
    p_meta.paragraph_format.space_before = Pt(0)
    p_meta.paragraph_format.space_after = Pt(10)
    _set_run_font(
        p_meta.add_run(f"Duration: {req.duration_text}   •   Exported: {date_str}"),
        size_pt=9,
        color_hex="475569",
    )
    # Bottom indigo divider under header
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "12")
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), "4F46E5")
    pBdr.append(bottom)
    p_meta._p.get_or_add_pPr().append(pBdr)

    def add_section_heading(text: str):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.keep_with_next = True
        _set_run_font(p.add_run(text), size_pt=11.5, bold=True, color_hex="1E293B")
        bdr = OxmlElement("w:pBdr")
        bot = OxmlElement("w:bottom")
        bot.set(qn("w:val"), "single")
        bot.set(qn("w:sz"), "4")
        bot.set(qn("w:space"), "2")
        bot.set(qn("w:color"), "CBD5E1")
        bdr.append(bot)
        p._p.get_or_add_pPr().append(bdr)

    if not req.transcript_only:
        out = req.output or {}
        summary = str(out.get("summary") or "").strip()
        if summary:
            sum_heading = "Lecture Overview" if req.mode == "lecture" else "Executive Summary"
            add_section_heading(sum_heading)
            p_sum = doc.add_paragraph()
            p_sum.paragraph_format.left_indent = Mm(3)
            p_sum.paragraph_format.space_before = Pt(4)
            p_sum.paragraph_format.space_after = Pt(8)
            p_sum.paragraph_format.line_spacing = 1.35
            _shade_paragraph(p_sum, fill_hex="F8FAFC", left_border_hex="4F46E5")
            _set_run_font(p_sum.add_run(summary), size_pt=10.5, color_hex="0F172A")

        discussions = [str(d).strip() for d in (out.get("discussions") or []) if str(d).strip()]
        if discussions:
            pts_heading = (
                "Key Concepts & Examples"
                if req.mode == "lecture"
                else ("Key Takeaways" if req.mode == "summary" else "Key Points")
            )
            add_section_heading(pts_heading)
            for item in discussions:
                p = doc.add_paragraph(style="List Bullet")
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(4)
                p.paragraph_format.line_spacing = 1.4
                m = re.match(r"^\[([^\]]+)\]\s*(.*)$", item, flags=re.S)
                if m:
                    _set_run_font(p.add_run(f"{m.group(1).strip()}: "), size_pt=10.2, bold=True, color_hex="0F172A")
                    _set_run_font(p.add_run(m.group(2).strip()), size_pt=10.2, color_hex="334155")
                else:
                    _set_run_font(p.add_run(item), size_pt=10.2, color_hex="334155")

        if req.mode == "meeting":
            decisions = [str(d).strip() for d in (out.get("decisions") or []) if str(d).strip()]
            if decisions:
                add_section_heading("Key Decisions")
                for d in decisions:
                    p = doc.add_paragraph()
                    p.paragraph_format.left_indent = Mm(3)
                    p.paragraph_format.space_before = Pt(2)
                    p.paragraph_format.space_after = Pt(4)
                    p.paragraph_format.line_spacing = 1.4
                    _shade_paragraph(p, fill_hex="ECFDF5", left_border_hex="059669")
                    _set_run_font(p.add_run(d), size_pt=10.2, color_hex="064E3B")

            actions = out.get("actionItems") or []
            if actions:
                add_section_heading("Action Items")
                table = doc.add_table(rows=1, cols=3)
                table.style = "Table Grid"
                headers = [("Owner", Mm(40)), ("Task", Mm(108)), ("Deadline", Mm(34))]
                hdr_cells = table.rows[0].cells
                for idx, (htxt, hwidth) in enumerate(headers):
                    hdr_cells[idx].width = hwidth
                    _shade_cell(hdr_cells[idx], "F1F5F9")
                    p = hdr_cells[idx].paragraphs[0]
                    p.paragraph_format.space_before = Pt(2)
                    p.paragraph_format.space_after = Pt(2)
                    _set_run_font(p.add_run(htxt), size_pt=9.5, bold=True, color_hex="334155")
                for a in actions:
                    row_cells = table.add_row().cells
                    owner = str(a.get("owner") or "-")
                    task = str(a.get("task") or a.get("item") or "-")
                    deadline = str(a.get("deadline") or a.get("due") or "TBD")
                    vals = [(owner, True), (task, False), (deadline, False)]
                    for idx, (val, is_bold) in enumerate(vals):
                        row_cells[idx].width = headers[idx][1]
                        p = row_cells[idx].paragraphs[0]
                        p.paragraph_format.space_before = Pt(2)
                        p.paragraph_format.space_after = Pt(2)
                        p.paragraph_format.line_spacing = 1.35
                        _set_run_font(p.add_run(val), size_pt=9.5, bold=is_bold, color_hex="0F172A")

        elif req.mode == "lecture":
            terms = out.get("keyTerms") or []
            if terms:
                add_section_heading("Key Terms & Definitions")
                for t in terms:
                    p = doc.add_paragraph(style="List Bullet")
                    p.paragraph_format.space_after = Pt(3)
                    _set_run_font(p.add_run(f"{t.get('term', '')}: "), size_pt=10.2, bold=True, color_hex="0F172A")
                    _set_run_font(p.add_run(str(t.get("definition", ""))), size_pt=10.2, color_hex="334155")

            tips = [str(x).strip() for x in (out.get("examTips") or []) if str(x).strip()]
            if tips:
                add_section_heading("Exam Tips & Watch-Outs")
                for tip in tips:
                    p = doc.add_paragraph()
                    p.paragraph_format.left_indent = Mm(3)
                    p.paragraph_format.space_after = Pt(4)
                    _shade_paragraph(p, fill_hex="ECFDF5", left_border_hex="059669")
                    _set_run_font(p.add_run(tip), size_pt=10.2, color_hex="064E3B")

            self_check = out.get("selfCheck") or []
            if self_check:
                add_section_heading("Quick Self-Check")
                for idx, item in enumerate(self_check, 1):
                    p = doc.add_paragraph()
                    p.paragraph_format.space_after = Pt(4)
                    if isinstance(item, dict):
                        q = str(item.get("q") or item.get("question") or "")
                        a = str(item.get("a") or item.get("answer") or "")
                        _set_run_font(p.add_run(f"{idx}. {q}"), size_pt=10.2, bold=True, color_hex="0F172A")
                        if a:
                            p_a = doc.add_paragraph()
                            p_a.paragraph_format.left_indent = Mm(5)
                            p_a.paragraph_format.space_after = Pt(4)
                            _set_run_font(p_a.add_run(f"→ {a}"), size_pt=9.8, color_hex="334155")
                    else:
                        _set_run_font(p.add_run(f"{idx}. {item}"), size_pt=10.2, color_hex="0F172A")
    else:
        for seg in req.transcript or []:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.25
            t_str = str(seg.get("time") or "")
            s_str = str(seg.get("speaker") or "")
            txt = str(seg.get("text") or "")
            _set_run_font(p.add_run(f"[{t_str}] {s_str}: "), size_pt=9, bold=True, color_hex="3730A3")
            _set_run_font(p.add_run(txt), size_pt=9, color_hex="0F172A")

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


@app.post("/api/export-docx")
def export_docx(
    req: ExportDocxRequest,
    x_passcode: Optional[str] = Header(default=None),
):
    verify_passcode(x_passcode)
    try:
        docx_bytes = _build_real_docx_bytes(req)
    except ImportError as exc:
        raise HTTPException(
            status_code=500,
            detail="python-docx is not installed on the server. Add python-docx to requirements.txt.",
        ) from exc
    from urllib.parse import quote
    safe_base = re.sub(r'[\\/:*?"<>|\r\n]+', "_", (req.title or "minuta_note")).strip()[:60] or "minuta_note"
    filename = f"{safe_base}_Transcript.docx" if req.transcript_only else f"{safe_base}.docx"
    ascii_base = re.sub(r"[^A-Za-z0-9._-]+", "_", safe_base).strip("._-") or "minuta_note"
    ascii_filename = f"{ascii_base}_Transcript.docx" if req.transcript_only else f"{ascii_base}.docx"
    utf8_filename = quote(filename, safe="")
    return Response(
        content=docx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={
            "Content-Disposition": f'attachment; filename="{ascii_filename}"; filename*=UTF-8\'\'{utf8_filename}'
        },
    )


# ============================================================================
# STAGE 2: Supabase Auth, Option A Credits, Referral & KBZPay/WavePay Top-ups
# ============================================================================
SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "").strip()
ENFORCE_CREDITS = os.getenv("ENFORCE_CREDITS", "false").strip().lower() in ("1", "true", "yes")


def _supabase_configured() -> bool:
    return bool(SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY)


def _supabase_request(
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    bearer_token: Optional[str] = None,
    timeout: int = 12,
) -> Any:
    import urllib.request
    import urllib.error

    if not _supabase_configured():
        return None
    url = f"{SUPABASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "apikey": SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": f"Bearer {bearer_token or SUPABASE_SERVICE_ROLE_KEY}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Prefer": "return=representation",
    }
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:300]
        print(f"[Supabase HTTP {exc.code}] {method} {path}: {err_body}")
        return None
    except Exception as exc:
        print(f"[Supabase Error] {method} {path}: {exc}")
        return None


def _supabase_rpc(fn_name: str, params: Dict[str, Any]) -> Any:
    return _supabase_request("POST", f"/rest/v1/rpc/{fn_name}", payload=params)


def _verify_supabase_user(authorization: Optional[str]) -> Dict[str, Any]:
    if not _supabase_configured():
        raise HTTPException(status_code=503, detail="Supabase is not configured on this server.")
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing Authorization Bearer token.")
    token = authorization.split(" ", 1)[1].strip()
    if not token:
        raise HTTPException(status_code=401, detail="Empty Authorization Bearer token.")
    user = _supabase_request("GET", "/auth/v1/user", bearer_token=token)
    if not isinstance(user, dict) or not user.get("id"):
        raise HTTPException(status_code=401, detail="Invalid or expired session token.")
    return user


def _resolve_optional_user(
    authorization: Optional[str],
    x_passcode: Optional[str],
) -> Optional[Dict[str, Any]]:
    """Allow Stage 1 Beta passcode when ENFORCE_CREDITS=false; enforce Supabase JWT + balance when true."""
    has_bearer = bool(authorization and authorization.lower().startswith("bearer "))
    if has_bearer and _supabase_configured():
        user = _verify_supabase_user(authorization)
        if ENFORCE_CREDITS:
            rows = _supabase_request("GET", f"/rest/v1/profiles?id=eq.{user['id']}&select=minutes_balance")
            bal = int(rows[0].get("minutes_balance", 0)) if isinstance(rows, list) and rows else 0
            if bal <= 0:
                raise HTTPException(
                    status_code=402,
                    detail="Insufficient minutes balance. Please top up a credit pack to continue.",
                )
        return user
    if ENFORCE_CREDITS:
        raise HTTPException(status_code=401, detail="Please sign in to transcribe audio.")
    verify_passcode(x_passcode)
    return None


def _verify_admin(x_admin_key: Optional[str]) -> None:
    if not ADMIN_API_KEY:
        raise HTTPException(status_code=503, detail="ADMIN_API_KEY is not configured on the server.")
    provided = (x_admin_key or "").strip()
    if not provided or not hmac.compare_digest(provided.encode("utf-8"), ADMIN_API_KEY.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Key header.")


class ReferralApplyRequest(BaseModel):
    referral_code: str


class TopupSubmitRequest(BaseModel):
    pack_code: str
    payment_method: Literal["kpay", "wavepay", "aya_pay", "bank"] = "kpay"
    transaction_ref: str
    amount_mmk: Optional[int] = None


class AdminTopupActionRequest(BaseModel):
    admin_note: Optional[str] = "Verified"


@app.get("/api/me")
def get_my_profile(authorization: Optional[str] = Header(default=None)):
    user = _verify_supabase_user(authorization)
    rows = _supabase_request(
        "GET",
        f"/rest/v1/profiles?id=eq.{user['id']}&select=id,email,display_name,plan_tier,minutes_balance,referral_code,referred_by,referral_rewarded,lifetime_purchased_minutes,role",
    )
    if not isinstance(rows, list) or not rows:
        raise HTTPException(status_code=404, detail="Profile not found.")
    return rows[0]


@app.get("/api/credit-packs")
def list_credit_packs():
    if _supabase_configured():
        rows = _supabase_request(
            "GET",
            "/rest/v1/credit_packs?is_active=eq.true&order=sort_order.asc&select=code,name,minutes,price_usd,price_mmk,sort_order",
        )
        if isinstance(rows, list) and rows:
            return {"packs": rows}
    # Safe FX-Safe Option A fallback catalog (ready up to 7,000 MMK/USD)
    return {
        "packs": [
            {"code": "pack_3h", "name": "Starter 3 Hours", "minutes": 180, "price_usd": 0.79, "price_mmk": 5500, "sort_order": 1},
            {"code": "pack_6h", "name": "Standard 6 Hours", "minutes": 360, "price_usd": 1.43, "price_mmk": 10000, "sort_order": 2},
            {"code": "pack_15h", "name": "Plus 15 Hours", "minutes": 900, "price_usd": 3.29, "price_mmk": 23000, "sort_order": 3},
            {"code": "pack_30h", "name": "Power 30 Hours", "minutes": 1800, "price_usd": 6.29, "price_mmk": 44000, "sort_order": 4},
            {"code": "pack_50h", "name": "Max / Team 50 Hrs", "minutes": 3000, "price_usd": 10.00, "price_mmk": 70000, "sort_order": 5},
        ]
    }


@app.post("/api/referral/apply")
def apply_referral(
    req: ReferralApplyRequest,
    authorization: Optional[str] = Header(default=None),
):
    user = _verify_supabase_user(authorization)
    res = _supabase_rpc("apply_referral_code", {
        "p_user_id": user["id"],
        "p_referral_code": req.referral_code.strip().upper(),
    })
    if not isinstance(res, list) or not res:
        raise HTTPException(status_code=500, detail="Could not apply referral code right now.")
    row = res[0]
    if not row.get("success"):
        raise HTTPException(status_code=400, detail=row.get("message", "Invalid referral code."))
    return row


@app.post("/api/topup-request")
def submit_topup_request(
    req: TopupSubmitRequest,
    authorization: Optional[str] = Header(default=None),
):
    user = _verify_supabase_user(authorization)
    tx_ref = (req.transaction_ref or "").strip()
    if len(tx_ref) < 4:
        raise HTTPException(status_code=400, detail="Please enter a valid payment transaction ID / reference.")
    packs = _supabase_request(
        "GET",
        f"/rest/v1/credit_packs?code=eq.{req.pack_code}&is_active=eq.true&select=code,name,minutes,price_mmk",
    )
    if not isinstance(packs, list) or not packs:
        raise HTTPException(status_code=404, detail="Selected credit pack not found.")
    pack = packs[0]
    created = _supabase_request("POST", "/rest/v1/topup_requests", payload={
        "user_id": user["id"],
        "pack_code": pack["code"],
        "minutes_requested": int(pack["minutes"]),
        "amount_mmk": req.amount_mmk if req.amount_mmk is not None else pack.get("price_mmk"),
        "payment_method": req.payment_method,
        "transaction_ref": tx_ref,
        "status": "pending",
    })
    if not isinstance(created, list) or not created:
        raise HTTPException(status_code=500, detail="Failed to submit top-up request.")
    row = created[0]
    send_telegram_alert(
        "New Top-Up Request",
        f"User: {user.get('email') or user['id']}\n"
        f"Pack: {pack['name']} ({pack['minutes']} min)\n"
        f"Amount: {row.get('amount_mmk')} MMK\n"
        f"Method: {req.payment_method.upper()}\n"
        f"Ref: {tx_ref}\n"
        f"ID: {row.get('id')}",
    )
    return {"status": "pending", "request": row}


@app.get("/api/admin/topup-requests")
def admin_list_topups(
    status: str = "pending",
    x_admin_key: Optional[str] = Header(default=None),
):
    _verify_admin(x_admin_key)
    if not _supabase_configured():
        raise HTTPException(status_code=503, detail="Supabase is not configured.")
    rows = _supabase_request(
        "GET",
        f"/rest/v1/topup_requests?status=eq.{status}&order=created_at.desc&select=*",
    )
    return {"requests": rows if isinstance(rows, list) else []}


@app.post("/api/admin/topup-requests/{topup_id}/approve")
def admin_approve_topup(
    topup_id: str,
    req: AdminTopupActionRequest,
    x_admin_key: Optional[str] = Header(default=None),
):
    _verify_admin(x_admin_key)
    res = _supabase_rpc("approve_topup", {
        "p_topup_id": topup_id,
        "p_admin_note": (req.admin_note or "Verified").strip(),
    })
    if not isinstance(res, list) or not res:
        raise HTTPException(status_code=500, detail="Failed to approve top-up.")
    row = res[0]
    if not row.get("success"):
        raise HTTPException(status_code=400, detail=row.get("message", "Could not approve top-up."))
    return row


@app.post("/api/admin/topup-requests/{topup_id}/reject")
def admin_reject_topup(
    topup_id: str,
    req: AdminTopupActionRequest,
    x_admin_key: Optional[str] = Header(default=None),
):
    _verify_admin(x_admin_key)
    res = _supabase_rpc("reject_topup", {
        "p_topup_id": topup_id,
        "p_admin_note": (req.admin_note or "Payment reference not found").strip(),
    })
    if not isinstance(res, list) or not res:
        raise HTTPException(status_code=500, detail="Failed to reject top-up.")
    row = res[0]
    if not row.get("success"):
        raise HTTPException(status_code=400, detail=row.get("message", "Could not reject top-up."))
    return row