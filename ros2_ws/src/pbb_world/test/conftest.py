# 소스에서 바로 시험하도록 패키지 경로 추가
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
