import os
import sys
import json
import math
import time
from typing import List, Tuple, Dict, Any, Optional

import cv2
import mediapipe as mp
import numpy as np

# ─────────────────────────────
# [1] segment-anything 라이브러리 임포트
# ─────────────────────────────
try:
    from segment_anything import sam_model_registry, SamPredictor
except ImportError:
    print("Error: 'segment-anything' 라이브러리가 없습니다. 'pip install segment-anything'을 실행하세요.")
    sys.exit(1)

# ─────────────────────────────
# 프로젝트 루트 경로 추가
# ─────────────────────────────
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.video_io.video_source import VideoSource
from src.hand_tracking.hands_detector import HandTracker

mp_hands = mp.solutions.hands

HAND_LANDMARK_NAMES = {lm.value: lm.name for lm in mp_hands.HandLandmark}

FINGER_JOINTS = {
    "THUMB": (mp_hands.HandLandmark.THUMB_CMC.value, mp_hands.HandLandmark.THUMB_MCP.value, mp_hands.HandLandmark.THUMB_TIP.value),
    "INDEX": (mp_hands.HandLandmark.INDEX_FINGER_MCP.value, mp_hands.HandLandmark.INDEX_FINGER_PIP.value, mp_hands.HandLandmark.INDEX_FINGER_TIP.value),
    "MIDDLE": (mp_hands.HandLandmark.MIDDLE_FINGER_MCP.value, mp_hands.HandLandmark.MIDDLE_FINGER_PIP.value, mp_hands.HandLandmark.MIDDLE_FINGER_TIP.value),
    "RING": (mp_hands.HandLandmark.RING_FINGER_MCP.value, mp_hands.HandLandmark.RING_FINGER_PIP.value, mp_hands.HandLandmark.RING_FINGER_TIP.value),
    "PINKY": (mp_hands.HandLandmark.PINKY_MCP.value, mp_hands.HandLandmark.PINKY_PIP.value, mp_hands.HandLandmark.PINKY_TIP.value),
}

# ─────────────────────────────
# [호환성 클래스]
# ─────────────────────────────
class GenericDetection:
    def __init__(self, mask, bbox):
        self.mask = mask
        self.bbox = bbox

# ─────────────────────────────
# 유틸리티 함수
# ─────────────────────────────
def get_box_from_mask(mask: np.ndarray, pad=15) -> Optional[np.ndarray]:
    y_indices, x_indices = np.where(mask)
    if len(y_indices) == 0: return None
    x_min, x_max = np.min(x_indices), np.max(x_indices)
    y_min, y_max = np.min(y_indices), np.max(y_indices)
    h, w = mask.shape
    x_min = max(0, x_min - pad)
    x_max = min(w, x_max + pad)
    y_min = max(0, y_min - pad)
    y_max = min(h, y_max + pad)
    return np.array([x_min, y_min, x_max, y_max])

def draw_segmentation_masks_only(frame: np.ndarray, detections: List[GenericDetection]) -> np.ndarray:
    overlay = frame.copy()
    for det in detections:
        mask = det.mask
        color = np.array([0, 255, 0], dtype=np.uint8)
        overlay[mask] = (0.5 * overlay[mask] + 0.5 * color).astype(np.uint8)
    return overlay

# ─────────────────────────────
# 인자 파싱
# ─────────────────────────────
def parse_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default="test1.mp4", help="Video file name")
    parser.add_argument("--sam-model", type=str, default="sam_b.pt", help="SAM model file")
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    parser.add_argument("--output-video", type=str, default="output_tracking.mp4")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--frame-log", type=str, default="logs/frame_summaries.jsonl")
    parser.add_argument("--manual-script", type=str, default="manual_script.json")
    parser.add_argument("--steps-output", type=str, default="steps_output.json")
    
    # [설정] 1초 단위로 분석
    parser.add_argument("--sample-interval", type=float, default=1.0)
    
    parser.add_argument("--use-gemini", action="store_true")
    parser.add_argument("--gemini-model", type=str, default="gemini-3-pro-preview")
    parser.add_argument("--show", action="store_true", help="Always enabled")
    
    # Dummy args
    parser.add_argument("--min-area", type=int, default=5000)
    parser.add_argument("--min-aspect", type=float, default=2.0)
    parser.add_argument("--center-margin", type=float, default=0.2)
    parser.add_argument("--sam-every", type=int, default=1)

    return parser.parse_args()

# ─────────────────────────────
# 데이터 추출 로직
# ─────────────────────────────
def compute_finger_flexion_and_angles(hand_landmarks) -> Tuple[Dict[str, float], Dict[str, float]]:
    finger_flexion, finger_angles = {}, {}
    coords = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
    for name, (a_idx, b_idx, c_idx) in FINGER_JOINTS.items():
        a, b, c = np.array(coords[a_idx]), np.array(coords[b_idx]), np.array(coords[c_idx])
        v1, v2 = a - b, c - b
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6: angle_deg = 180.0
        else:
            cos_val = np.dot(v1, v2) / (n1 * n2)
            angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_val))))
        flex = max(0.0, min(1.0, (180.0 - angle_deg) / (180.0 - 60.0)))
        finger_flexion[name] = float(flex)
        finger_angles[name] = float(angle_deg)
    return finger_flexion, finger_angles

def summarize_frame(frame_idx, time_sec, h, w, results, detections) -> Dict[str, Any]:
    if detections:
        det = detections[0]
        x1, y1, x2, y2 = det.bbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        width, height = x2 - x1, y2 - y1
        orientation = "horizontal" if width >= height else "vertical"
        obj_present = True
        obj_box = [int(x1), int(y1), int(x2), int(y2)]
        obj_center = [float(cx), float(cy)]
        obj_mask = det.mask
    else:
        orientation, obj_present, obj_box, obj_center, obj_mask = None, False, None, None, None

    contact_fingers = []
    active_hand_label = "none"
    finger_flexion, finger_angles_deg = {}, {}

    if results and results.multi_hand_landmarks:
        handed_labels = []
        if getattr(results, "multi_handedness", None):
            for handedness in results.multi_handedness:
                handed_labels.append(handedness.classification[0].label.lower())
        
        chosen_index = 0
        if "right" in handed_labels: chosen_index = handed_labels.index("right"); active_hand_label = "right"
        elif "left" in handed_labels: chosen_index = handed_labels.index("left"); active_hand_label = "left"
        elif handed_labels: active_hand_label = handed_labels[0]

        try:
            finger_flexion, finger_angles_deg = compute_finger_flexion_and_angles(results.multi_hand_landmarks[chosen_index])
        except: pass

        tip_indices = [mp_hands.HandLandmark.THUMB_TIP, mp_hands.HandLandmark.INDEX_FINGER_TIP, 
                       mp_hands.HandLandmark.MIDDLE_FINGER_TIP, mp_hands.HandLandmark.RING_FINGER_TIP, 
                       mp_hands.HandLandmark.PINKY_TIP]
        if obj_mask is not None:
            for hand_landmarks in results.multi_hand_landmarks:
                for idx in tip_indices:
                    lm = hand_landmarks.landmark[idx]
                    x_px, y_px = int(lm.x * w), int(lm.y * h)
                    if 0 <= x_px < w and 0 <= y_px < h:
                        if obj_mask[y_px, x_px]:
                            contact_fingers.append(HAND_LANDMARK_NAMES[idx.value])
    
    return {
        "frame_index": frame_idx, "time_sec": float(time_sec), "object_present": obj_present,
        "object_box": obj_box, "object_center": obj_center, "tool_orientation": orientation,
        "contact_fingers": sorted(list(set(contact_fingers))), "active_hand": active_hand_label,
        "finger_flexion": finger_flexion, "finger_angles_deg": finger_angles_deg
    }

# ─────────────────────────────
# Timeline 생성 (Step Info 병합)
# ─────────────────────────────
def majority_label(labels, default=None):
    labels = [l for l in labels if l is not None]
    if not labels: return default
    from collections import Counter
    return Counter(labels).most_common(1)[0][0]

def compute_motion_label(frames, thr=5.0):
    first = next((f for f in frames if f["object_center"] is not None), None)
    last = next((f for f in reversed(frames) if f["object_center"] is not None), None)
    if not first or not last: return "static"
    dx = last["object_center"][0] - first["object_center"][0]
    dy = last["object_center"][1] - first["object_center"][1]
    moves = []
    if dx > thr: moves.append("right")
    elif dx < -thr: moves.append("left")
    if dy > thr: moves.append("down")
    elif dy < -thr: moves.append("up")
    return "_and_".join(moves) if moves else "static"

def find_step_info_from_script(current_time: float, manual_script: Dict[str, Any]) -> Tuple[int, str, str]:
    if not manual_script or "steps" not in manual_script:
        if manual_script and "analyses" in manual_script:
             for idx, item in enumerate(manual_script["analyses"]):
                try:
                    def t2s(t_str):
                        if isinstance(t_str, (int, float)): return float(t_str)
                        parts = t_str.split(':')
                        return int(parts[0])*60 + float(parts[1])
                    
                    s_sec = t2s(item["time_range"]["start"])
                    e_sec = t2s(item["time_range"]["end"])
                    
                    if s_sec <= current_time < e_sec:
                        op_name = item.get("operation") or item.get("work_element") or "Unknown"
                        return idx + 1, op_name, item.get("description", "")
                except: continue
        return 0, "Unknown", ""

    for step in manual_script["steps"]:
        s, e = step["time_range"]
        if s <= current_time < e:
            return step["step_id"], step["phase"], step.get("description", "")
            
    return 0, "Idle", ""

def build_enriched_timeline(frame_summaries, manual_script_data, sampling_interval_sec=1.0):
    timeline_entries = []
    if not frame_summaries: return []
    
    last_time = frame_summaries[-1]["time_sec"]
    total_steps = int(last_time // sampling_interval_sec) + 1
    
    task_name = manual_script_data.get("task_name", "Unknown Task")
    
    for k in range(total_steps):
        t_start = k * sampling_interval_sec
        frames_bin = [f for f in frame_summaries if t_start <= f["time_sec"] < t_start + sampling_interval_sec]
        if not frames_bin: continue
        
        active_hand = majority_label([f["active_hand"] for f in frames_bin], "none")
        object_present = any(f["object_present"] for f in frames_bin)
        contacts = []
        for f in frames_bin: contacts.extend(f["contact_fingers"])
        contact_fingers = sorted(list(set(contacts)))
        
        step_id, phase, ref_desc = find_step_info_from_script(t_start, manual_script_data)
        
        entry = {
            "time_sec": float(round(t_start, 2)),
            "step_id": step_id,
            "phase": phase,
            "reference_description": ref_desc,
            "hand_state": {"active_hand": active_hand, "contact_fingers": contact_fingers},
            "tool_state": {"present": object_present, "motion": compute_motion_label(frames_bin)},
        }
        timeline_entries.append(entry)
        
    return {"task_name": task_name, "timeline_segments": timeline_entries}

# ─────────────────────────────
# [핵심 변경] Gemini: "1초 단위 데이터"를 받아 -> "Step별 요약"으로 변환
# ─────────────────────────────
def generate_step_aggregated_report(enriched_data, model_name="gemini-3-pro-preview"):
    try: import google.generativeai as genai
    except ImportError: 
        print("[Warn] google.generativeai not installed.")
        return enriched_data
    
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key: 
        print("\n" + "!"*60 + "\n[Error] GEMINI_API_KEY Missing!\n" + "!"*60 + "\n")
        return enriched_data
        
    genai.configure(api_key=api_key)
    
    # ─────────────────────────────────────────────────────────────
    # [프롬프트 전략] : "Aggregation(집계)"를 요청함
    # ─────────────────────────────────────────────────────────────
    system_prompt = """
    당신은 산업 공정 분석 전문가입니다.
    
    **입력 데이터:**
    - `timeline_segments`: 1초 간격의 정밀한 손-물체 상호작용 데이터입니다.
    - 각 데이터에는 `step_id`가 할당되어 있습니다.

    **임무:**
    1초 단위 데이터를 **`step_id`별로 그룹화(Aggregation)**하여 최종 보고서를 작성하십시오.
    
    **Description 작성 규칙 (매우 중요):**
    - 각 Step(단계) 내에서 일어난 1초 단위의 변화들을 **하나의 자연스러운 한국어 문단**으로 요약하십시오.
    - **손가락 상호작용 중심:** "처음에는 엄지와 검지로 잡았다가(0~5초), 나중에는 손바닥 전체로 감싸 쥔다(6~10초)" 처럼 데이터의 변화 흐름을 서술하십시오.
    - 단순 나열이 아니라, 작업의 '의도'와 '행동'이 보이게 작성하십시오.

    **출력 포맷 (사용자가 원하는 A 양식):**
    {
      "task_name": "String",
      "steps": [
        {
          "step_id": Integer,
          "time_range": [Start_Time, End_Time],
          "phase": "String",
          "description": "String (1초 단위 데이터를 종합한 구체적이고 긴 서술)",
          "hand": "String",
          "grip_type": "String (대표적인 파지법)",
          "contact_fingers": ["List", "of", "all", "fingers", "used"],
          "contact_zone_on_tool": "String",
          "tool_orientation": "String",
          "tool_motion": "String (전반적인 움직임 요약)"
        }
      ]
    }
    """

    user_prompt = f"""
    다음 1초 단위 타임라인 데이터를 분석하여, Step별로 집계된 JSON 리포트를 생성해줘:
    
    {json.dumps(enriched_data, ensure_ascii=False)}
    """

    print(f"[Gemini] Sending aggregation request to {model_name}...")
    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content([system_prompt, user_prompt])
        
        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1]
            if text.endswith("```"):
                text = text.rsplit("\n", 1)[0]
                
        return json.loads(text)
    except Exception as e: 
        print(f"[Gemini Error] {e}")
        # 실패 시 원본 데이터를 그대로 반환 (백업)
        return enriched_data

# ─────────────────────────────
# 메인 함수
# ─────────────────────────────
def main():
    args = parse_args()
    
    video_path = args.video
    if not os.path.exists(video_path): video_path = os.path.join(PROJECT_ROOT, args.video)
    sam_path = args.sam_model
    if not os.path.exists(sam_path): sam_path = os.path.join(PROJECT_ROOT, args.sam_model)
    
    manual_script_data = {}
    manual_path = args.manual_script
    if not os.path.isabs(manual_path): manual_path = os.path.join(PROJECT_ROOT, manual_path)
    
    if os.path.exists(manual_path):
        try:
            with open(manual_path, "r", encoding="utf-8") as f:
                manual_script_data = json.load(f)
            print(f"[Init] Loaded Manual Script: {manual_path}")
        except Exception as e:
            print(f"[Warn] Failed to load Manual Script: {e}")
    else:
        print(f"[Warn] Manual Script not found at {manual_path}")

    print("[Init] Loading SAM Predictor...")
    try:
        sam = sam_model_registry["vit_b"](checkpoint=sam_path)
        sam.to(device=args.device)
        predictor = SamPredictor(sam)
    except Exception as e:
        print(f"[Error] SAM Load Failed: {e}")
        return

    video = VideoSource(video_path if os.path.exists(video_path) else 0)
    hand_tracker = HandTracker(max_num_hands=2)
    
    frame_log_path = args.frame_log if os.path.isabs(args.frame_log) else os.path.join(PROJECT_ROOT, args.frame_log)
    os.makedirs(os.path.dirname(frame_log_path), exist_ok=True)
    frame_log_file = open(frame_log_path, "w", encoding="utf-8")
    
    writer = None
    output_path = args.output_video if os.path.isabs(args.output_video) else os.path.join(PROJECT_ROOT, args.output_video)

    tracking_box = None
    frame_summaries = []
    frame_idx = 0
    window_name = "Space: Select | Enter: Track | R: Reset | Q: Quit"

    print("\n" + "="*60)
    print("   [사용법]")
    print("   1. '스페이스바': 화면 멈춤 & [물체 지정]")
    print("   2. '엔터': 추적 시작")
    print("   3. 'R': 박스 초기화")
    print("="*60 + "\n")

    while True:
        frame = video.read()
        if frame is None:
            print("[Info] End of video.")
            break
            
        h, w = frame.shape[:2]
        display_frame = frame.copy()
        
        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, args.fps, (w, h))

        if tracking_box is None:
            cv2.putText(display_frame, "PRESS SPACE TO SELECT TOOL", (50, 100), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            
            hands_frame, _ = hand_tracker.process(display_frame)
            cv2.imshow(window_name, hands_frame)
            if writer: writer.write(hands_frame)

            key = cv2.waitKey(30) & 0xFF
            if key == 32: # Spacebar
                roi = cv2.selectROI(window_name, frame, fromCenter=False, showCrosshair=True)
                if roi[2] > 0 and roi[3] > 0:
                    tracking_box = np.array([roi[0], roi[1], roi[0]+roi[2], roi[1]+roi[3]])
                    print(f"[Tracking] Box Selected: {tracking_box}")
            elif key == 27 or key == ord('q'):
                break
            continue 

        predictor.set_image(frame)
        masks, _, _ = predictor.predict(box=tracking_box, multimask_output=False)
        tool_mask = masks[0]
        
        new_box = get_box_from_mask(tool_mask)
        if new_box is not None: tracking_box = new_box

        current_det = GenericDetection(mask=tool_mask, bbox=tracking_box)
        active_detections = [current_det]

        hands_frame, results = hand_tracker.process(frame)
        combined = draw_segmentation_masks_only(hands_frame, active_detections)
        cv2.rectangle(combined, (int(tracking_box[0]), int(tracking_box[1])), (int(tracking_box[2]), int(tracking_box[3])), (255, 0, 0), 2)

        time_sec = frame_idx / float(args.fps)
        f_summary = summarize_frame(frame_idx, time_sec, h, w, results, active_detections)
        frame_summaries.append(f_summary)
        frame_log_file.write(json.dumps(f_summary, ensure_ascii=False) + "\n")

        cv2.imshow(window_name, combined)
        if writer: writer.write(combined)

        key = cv2.waitKey(1) & 0xFF
        if key == 32: # Re-select
            print("[User] Re-selecting...")
            roi = cv2.selectROI(window_name, frame, fromCenter=False, showCrosshair=True)
            if roi[2] > 0 and roi[3] > 0:
                tracking_box = np.array([roi[0], roi[1], roi[0]+roi[2], roi[1]+roi[3]])
        elif key == ord('r'): # Reset
            tracking_box = None
            print("[Reset] Cleared.")
        elif key == 27 or key == ord('q'):
            break
        
        frame_idx += 1

    video.release()
    hand_tracker.close()
    frame_log_file.close()
    if writer: writer.release()
    cv2.destroyAllWindows()

    print(f"[Info] Processed {len(frame_summaries)} frames.")
    
    # ─────────────────────────────────────────────────────────────
    # [최종 단계] 1초 단위 데이터 생성 -> Gemini에게 '요약(Aggregation)' 요청
    # ─────────────────────────────────────────────────────────────
    print(f"[Info] Building {args.sample_interval}s Enriched Timeline...")
    enriched_timeline = build_enriched_timeline(frame_summaries, manual_script_data, sampling_interval_sec=args.sample_interval)

    if args.use_gemini:
        print("[Info] Generating Step-based Aggregated Report with Gemini...")
        # 여기가 핵심 변경: 상세 리스트가 아니라 '집계된(Aggregated)' 결과를 요청함
        final_report = generate_step_aggregated_report(enriched_timeline, args.gemini_model)
    else:
        print("[Warn] Gemini skipped. Saving Raw Enriched Timeline.")
        final_report = enriched_timeline

    out_json_path = args.steps_output if os.path.isabs(args.steps_output) else os.path.join(PROJECT_ROOT, args.steps_output)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(final_report, f, ensure_ascii=False, indent=2)
    print(f"[Info] Saved Final Report to {out_json_path}")

if __name__ == "__main__":
    main()