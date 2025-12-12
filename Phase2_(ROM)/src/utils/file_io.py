import json
import os

def load_json(file_path):
    """JSON 파일을 읽어서 파이썬 객체로 반환"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        try:
            data = json.load(f)
            return data
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON format in {file_path}: {e}")

def save_json(data, file_path):
    """파이썬 객체를 JSON 파일로 저장"""
    # 디렉토리가 없으면 생성
    directory = os.path.dirname(file_path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory)
        
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"File saved successfully: {file_path}")

# --- 간단 테스트 ---
if __name__ == "__main__":
    test_data = {"test": "data", "value": 123}
    save_json(test_data, "test_output.json")
    loaded = load_json("test_output.json")
    print(f"Test Load: {loaded}")
    os.remove("test_output.json") # 테스트 파일 삭제