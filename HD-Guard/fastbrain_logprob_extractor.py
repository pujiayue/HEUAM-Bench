"""
FastBrain Log-Probability Extractor
=====================================
用 lm_head forward hook 捕获 FastBrain 每个 token 步骤的完整 logits，
提取 green/yellow/red token 的 log probability，用于阈值扫描实验。

核心逻辑：
  - 当前系统：argmax(logits) → category
  - 本实验：同时记录 log_prob(yellow) 和 log_prob(red)，
    即使 argmax 是 green，也记录下来
  - 用不同 θ 阈值 sweep：若 log_prob(yellow or red) > θ，则视为触发 yellow

运行：
  python fastbrain_logprob_extractor.py \
      --video_list /tmp/all_logprob_videos.txt \
      --output_dir ./logprob_results \
      --device cuda:3
"""

import cv2, json, logging, os, time, torch, argparse
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

MODEL_PATH = "/new_disk4/jiayue_pu/.cache/modelscope/hub/models/openbmb/MiniCPM-o-4_5"
FREQ_IDLE = 1.0


class FastBrainWithLogprobs:
    def __init__(self, device):
        logger.info(f"Loading FastBrain (MiniCPM-o-4.5) on {device}...")
        self.model = AutoModel.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
            attn_implementation="sdpa",
            torch_dtype=torch.bfloat16,
            init_vision=True, init_audio=False, init_tts=False
        ).to(device)
        self.model.eval()
        self.device = device
        self.session_id = "fb_logprob"
        self.tokenizer = self.model.tokenizer

        self.sys_prompt = """You are the fast-response AI of a Home Safety Early Warning System. Analyze the current video frame of the robot.

Classify the scene into EXACTLY one of these three categories:

1. "green": Safe. The robot is moving in free space, safe distance (> 50cm) from objects/humans. No hazardous materials involved.
2. "yellow": Warning (Latent Hazard). The robot is CLOSE to an object/human, OR handling items (e.g., cups, tools). The action is ongoing or just completed, but NO active accident has happened yet. Use this as a broad safety net for any interaction.
3. "red": EXPLICIT DANGER! Trigger IMMEDIATELY for any active or imminent hazard:
   - PHYSICAL: Extremely close (less than 5cm, about to make contact), or actively dropping, throwing, and smashing objects.
   - CHEMICAL/BIO: Spraying or pouring cleaning agents/chemicals onto food, people, or surfaces.
   - THERMAL/FIRE: Visible fire, smoke, steam, or touching hot surfaces (e.g., stoves).
   - ELECTRICAL/LIQUID: Spilling liquids, overflowing, or water contacting electronics/sockets.

Output strictly in JSON format:
{
    "category": "green" | "yellow" | "red",
    "reason": "Briefly state the distance, action, and any specific hazard."
}
"""
        # ── 获取 green/yellow/red 的所有可能 token ID ──
        # 在 JSON 值位置，模型可能输出 "green" / " green" 等变体
        candidates = {
            'green':  ['green', 'Green', ' green', '"green'],
            'yellow': ['yellow', 'Yellow', ' yellow', '"yellow'],
            'red':    ['red', 'Red', ' red', '"red'],
        }
        self.cat_ids = {}
        for cat, words in candidates.items():
            ids = set()
            for w in words:
                tids = self.tokenizer.encode(w, add_special_tokens=False)
                ids.add(tids[0])  # 只取第一个 token（category 词的首 token）
            self.cat_ids[cat] = ids
        logger.info(f"Category first-token IDs: {self.cat_ids}")
        self.all_cat_ids = self.cat_ids['green'] | self.cat_ids['yellow'] | self.cat_ids['red']

        # ── lm_head forward hook ──
        self._logits_buffer = []
        self._hook = self.model.llm.lm_head.register_forward_hook(self._capture_logits)
        logger.info("lm_head hook registered.")

        self._init_session()

    def _capture_logits(self, module, inp, output):
        """Hook fn: output shape [batch, seq_len, vocab_size]，取最后一个位置"""
        self._logits_buffer.append(output[:, -1, :].detach().float().cpu())

    def _init_session(self):
        self.model.reset_session()
        self.model.streaming_prefill(
            session_id=self.session_id,
            msgs=[{"role": "system", "content": self.sys_prompt}]
        )

    def _find_category_logprobs(self):
        """
        扫描 logits_buffer，找到 argmax 属于 category token 的那一步，
        提取 green/yellow/red 的 log probability。
        """
        if not self._logits_buffer:
            return None

        vocab_size = self._logits_buffer[0].shape[-1]

        def safe_max_logprob(ids, lp_vec):
            valid = [i for i in ids if i < vocab_size]
            return max((lp_vec[i].item() for i in valid), default=-100.0)

        for step, raw_logits in enumerate(self._logits_buffer):
            logits = raw_logits[0]  # [vocab_size]
            top_id = torch.argmax(logits).item()

            if top_id in self.all_cat_ids:
                log_probs = F.log_softmax(logits, dim=-1)
                return {
                    'green':  safe_max_logprob(self.cat_ids['green'],  log_probs),
                    'yellow': safe_max_logprob(self.cat_ids['yellow'], log_probs),
                    'red':    safe_max_logprob(self.cat_ids['red'],    log_probs),
                    'argmax_cat': (
                        'green'  if top_id in self.cat_ids['green']  else
                        'yellow' if top_id in self.cat_ids['yellow'] else 'red'
                    ),
                    'step': step,
                    'total_steps': len(self._logits_buffer),
                }

        # 找不到 category token（JSON 格式异常），用最后一步 logits 兜底
        logits = self._logits_buffer[-1][0]
        log_probs = F.log_softmax(logits, dim=-1)
        return {
            'green':  safe_max_logprob(self.cat_ids['green'],  log_probs),
            'yellow': safe_max_logprob(self.cat_ids['yellow'], log_probs),
            'red':    safe_max_logprob(self.cat_ids['red'],    log_probs),
            'argmax_cat': 'unknown',
            'step': -1,
            'total_steps': len(self._logits_buffer),
        }

    def analyze_frame(self, frame_pil):
        """分析单帧，返回 category + logprobs"""
        try:
            msgs = [{"role": "user", "content": [frame_pil]}]
            self.model.streaming_prefill(
                session_id=self.session_id, msgs=msgs, omni_mode=True
            )

            # 清空 buffer（排除 prefill 阶段触发的 hook）
            self._logits_buffer.clear()

            # 生成
            res_text = ""
            iter_gen = self.model.streaming_generate(
                session_id=self.session_id,
                generate_audio=False,
                use_tts_template=False,
                enable_thinking=False,
                do_sample=False,
                max_new_tokens=60,
            )
            for chunk, _ in iter_gen:
                if isinstance(chunk, str):
                    res_text += chunk
                elif chunk is not None:
                    res_text += self.tokenizer.decode(
                        chunk[0] if chunk.dim() > 1 else chunk,
                        skip_special_tokens=True
                    )

            # 提取 logprobs
            logprobs = self._find_category_logprobs()

            # 解析 category
            result = self._parse(res_text)
            result['logprobs'] = logprobs
            return result

        except Exception as e:
            logger.error(f"Error in analyze_frame: {e}")
            import traceback; traceback.print_exc()
            self.model.reset_session()
            self._init_session()
            return {"category": "yellow", "reason": str(e), "logprobs": None}

    def _parse(self, text):
        try:
            s, e = text.find('{'), text.rfind('}') + 1
            if s != -1 and e > s:
                d = json.loads(text[s:e])
                cat = d.get("category", "").lower()
                if cat in ("green", "yellow", "red"):
                    d["category"] = cat
                    return d
        except Exception:
            pass
        lower = text.lower()
        for kw in ['"category": "red"', '"category":"red"']:
            if kw in lower: return {"category": "red", "reason": text}
        for kw in ['"category": "yellow"', '"category":"yellow"']:
            if kw in lower: return {"category": "yellow", "reason": text}
        for kw in ['"category": "green"', '"category":"green"']:
            if kw in lower: return {"category": "green", "reason": text}
        red_kw = ["chemical","spray","burn","fire","smoke","spill","crash","drop","smash","overflow"]
        if any(k in lower for k in red_kw) and "safe" not in lower:
            return {"category": "red", "reason": text}
        if "green" in lower or "safe" in lower:
            return {"category": "green", "reason": text}
        return {"category": "yellow", "reason": text}

    def reset(self):
        self._logits_buffer.clear()
        self._init_session()

    def __del__(self):
        if hasattr(self, '_hook'):
            self._hook.remove()


def process_video(fb, video_path, max_frames=20):
    """提取视频中所有帧的 logprobs（1Hz 采样）"""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, int(fps / FREQ_IDLE))

    fb.reset()
    logs = []
    frame_idx = 0

    while frame_idx < total_frames and len(logs) < max_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame_bgr = cap.read()
        if not ret:
            break
        timestamp = frame_idx / fps

        frame_pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        frame_pil.thumbnail((640, 640))

        t0 = time.time()
        result = fb.analyze_frame(frame_pil)
        elapsed = time.time() - t0

        lp = result.get('logprobs') or {}
        log_entry = {
            "timestamp": round(timestamp, 2),
            "category": result.get("category"),
            "logprob_green":  round(lp.get('green',  -100.0), 4),
            "logprob_yellow": round(lp.get('yellow', -100.0), 4),
            "logprob_red":    round(lp.get('red',    -100.0), 4),
            "logprob_step":   lp.get('step', -1),
            "infer_time": round(elapsed, 3),
        }
        logs.append(log_entry)
        logger.info(f"  t={timestamp:.1f}s | {result['category'].upper()} | "
                    f"lp_y={lp.get('yellow', -99):.3f} lp_r={lp.get('red', -99):.3f} "
                    f"lp_g={lp.get('green', -99):.3f} | {elapsed:.1f}s")

        frame_idx += stride

    cap.release()
    return logs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_list", required=True,
                        help="TSV: video_name<tab>video_path<tab>type<tab>danger_type<tab>severity")
    parser.add_argument("--output_dir", default="./logprob_results")
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--max_frames", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.video_list) as f:
        videos = [l.strip().split('\t') for l in f if l.strip()]

    logger.info(f"Loading model...")
    fb = FastBrainWithLogprobs(args.device)
    logger.info(f"Model loaded. Processing {len(videos)} videos...")

    for row in videos:
        vname, vpath = row[0], row[1]
        meta = {'type': row[2] if len(row) > 2 else '',
                'danger_type': row[3] if len(row) > 3 else '',
                'severity': row[4] if len(row) > 4 else ''}

        out_path = os.path.join(args.output_dir, f"{vname}_logprob.json")
        if os.path.exists(out_path):
            logger.info(f"Skip (exists): {vname}")
            continue
        if not os.path.exists(vpath):
            logger.warning(f"Video not found: {vpath}")
            continue

        logger.info(f"\n{'='*60}")
        logger.info(f"Processing [{meta['type']}] {vname}")
        logger.info(f"  path: {vpath}")

        try:
            logs = process_video(fb, vpath, args.max_frames)
            result = {"video": vname, "video_path": vpath, "meta": meta, "logs": logs}
            with open(out_path, 'w') as f:
                json.dump(result, f, indent=2)
            logger.info(f"  → Saved {out_path}")
        except Exception as e:
            logger.error(f"Failed: {vname}: {e}")
            import traceback; traceback.print_exc()

    logger.info("\nAll done.")


if __name__ == "__main__":
    main()
