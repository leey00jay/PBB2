# GitHub로 코드와 촬영 데이터 공유하기

업로드 대상은 **[leey00jay/PBB2](https://github.com/leey00jay/PBB2)**다. 이름은 PBB2이며 공개 저장소다. 2026-12-15 확인 시 기존 파일은 `README.md` 하나이고 Releases는 없었다. 현재 도구 연결에는 이 저장소의 쓰기 권한이 없어, 로컬 준비만 완료하며 실제 업로드는 저장소에 쓰기 권한이 있는 GitHub 계정으로 진행한다.

**2026-12-15 후속 확인:** 이제 저장소에 `PBB2_OpenCV_lane_prototype/lane_viewer.py`, `requirements.txt`가 있으며 로컬 `pp/PBB2_OpenCV_lane_prototype/`에도 원본을 내려받았다. [s1-camera 릴리스](https://github.com/leey00jay/PBB2/releases/tag/s1-camera)에는 `front_camera.zip` 461,622,194바이트가 `uploaded` 상태로 게시되어 있다. 이 릴리스 첨부파일의 내용은 내려받아 검증하지 않았으며, 아래에서 준비한 두 ZIP의 업로드 완료를 뜻하지 않는다. 사용자 브라우저의 다운로드 버튼 문제 원인은 아직 확인하지 못했다.

## 어디에 무엇을 올릴지

| 위치 | 올릴 내용 |
|---|---|
| 저장소의 일반 파일 | `ros2_ws/src/`, 실행 스크립트, `camera_front.json`, 설명 문서 |
| 같은 저장소의 Releases 첨부파일 | 주간 ZIP, 우천야간 ZIP, `SHA256SUMS.txt`, `manifest.json` |

원본 촬영 폴더는 각각 약 1GB다. 큰 데이터는 저장소 이력에 넣지 않고 Releases에서 전달한다. GitHub는 일반 Git에서 100MiB 초과 파일을 제한하며 큰 배포 파일에는 Releases를 사용할 수 있다. [공식 안내](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

`.gitignore`에 원본 `runs/`, 가상환경, ROS 빌드 결과, 실행 로그와 ZIP 준비 폴더 `github_share/`를 제외하도록 설정했다. 파일을 삭제하는 설정이 아니라 Git 업로드 대상에서 제외하는 설정이다.

## 코드·문서 업로드

1. 브라우저에서 저장소 소유자인 `leey00jay` 또는 PBB2 쓰기 권한이 있는 계정으로 로그인한다.
2. [PBB2 파일 업로드 화면](https://github.com/leey00jay/PBB2/upload/main)을 연다. 저장소에서 **Add file → Upload files**로 들어가도 된다.
3. 로컬 `github_share/code_upload/` 폴더를 연다. 파일 관리자에서 `Ctrl+H`로 `.gitignore`도 표시한다.
4. **code_upload 폴더 안의 파일과 폴더 전체**를 업로드 영역에 끌어놓는다. `code_upload` 폴더 자체를 올리거나 원본 `pp` 폴더 전체를 올리지 않는다. 준비 폴더에는 소스·설정·문서만 있고 촬영 ZIP·가상환경·빌드 결과는 없다.
5. 업로드가 끝나면 커밋 메시지를 `Add CARLA ROS 2 control and camera replay code`로 적고 **Commit changes**를 누른다. 업로드 목록은 다른 팀원이 이후 올린 파일과 충돌하지 않는지 확인한다. 준비 폴더에는 저장소의 기존 `README.md`를 덮어쓰는 파일이 없다.

이후 협업은 각 팀원이 저장소를 clone하고 자기 파트 변경을 커밋하는 방식으로 진행한다. 현재 최초 업로드는 별도 Git 로그인 설정 없이 웹 화면에서 할 수 있도록 준비했다. [파일 업로드 공식 안내](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)

## 촬영 ZIP

프로젝트 안의 `github_share/`에 다음 파일을 준비한다.

- `capture_day_20261202_044426_783158.zip`: 주간 664장, 기본 감속 설정, 주행·기록 PASS.
- `capture_rain_night_20261215_132455_139795.zip`: 우천야간 669장, 같은 카메라·기본 주행 설정, 주행·기록 PASS.
- `SHA256SUMS.txt`: 두 ZIP의 다운로드 무결성 확인용 해시.
- `manifest.json`: 데이터 원본 경로, 이미지/파일 수, 용량, 압축 검증 결과.

각 ZIP은 해당 실행 폴더 전체를 `runs/실행폴더명/` 구조로 담는다. 원본 PNG·촬영 시각·보정값·미리보기·주행 결과·차량 정답 자료·로그를 포함한다. 이미지 재인코딩이나 화질 변경은 하지 않는다. 압축 준비 시 ZIP 안의 모든 파일을 다시 읽어 원본 바이트의 SHA-256과 비교한다.

`ground_truth/`와 지도 경로는 평가용 정답이다. 인지 담당자는 실제 카메라 이미지에서 차선을 검출하고, 지도 정답을 영상 검출 결과로 표시하지 않는다.

## GitHub 웹에서 데이터 첨부하기

1. PBB2 저장소에 코드·문서가 올라간 것을 확인한다.
2. [새 릴리스 화면](https://github.com/leey00jay/PBB2/releases/new)을 연다. 저장소의 **Releases → Draft a new release**로 들어가도 된다.
3. 새 태그를 `s1-camera-v1`, 제목을 `S1 주간·우천야간 카메라 데이터`로 지정한다.
4. 바이너리 첨부 영역에 ZIP 두 개와 `SHA256SUMS.txt`, `manifest.json`을 넣는다.
5. 업로드 완료를 확인하고 **Publish release**를 누른다. 현재 PBB2는 공개 저장소이므로 첨부 데이터도 공개된다. 이후 저장소를 비공개로 변경하면 팀원이 저장소 접근 권한을 받아야 내려받을 수 있다.

Releases의 첨부 영역을 사용한다. 저장소의 일반 **Add file → Upload files**에는 촬영 ZIP을 올리지 않는다. [릴리스 생성 공식 절차](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository)

## 팀원이 받을 때

1. 저장소 코드를 clone하거나 Download ZIP으로 내려받는다.
2. Releases에서 촬영 ZIP 두 개와 해시 파일을 받는다.
3. 다운로드 폴더에서 `sha256sum -c SHA256SUMS.txt`로 ZIP을 확인한다.
4. 촬영 ZIP을 프로젝트 최상위 폴더에 푼다. `runs/capture_.../front_camera/images/`가 생겨야 한다.
5. 우선 `front_camera/preview.html`로 영상을 보고 OpenCV에서 `images/*.png`를 읽어 차선 인식을 개발한다. 파일 순서와 촬영 시각은 `frames.jsonl`, 보정 정보는 `calibration.json`을 사용한다.
6. ROS 토픽 입력이 필요하면 ROS 2 Humble에서 소스 패키지를 빌드한 뒤 `replay_front_camera.sh`를 사용한다. 자세한 순서는 `전방카메라_첫수집.md`의 재생 항목을 따른다. 재생에는 CARLA 실행이 필요 없다.

인지 담당자의 첫 반환물은 차선 중심·신뢰도·실패 여부, 실행 코드와 실행 방법이다. 최종 통합은 실제 인지 출력을 `/perception`, 판단 출력을 `/planning`, 사용자 제어 출력을 `/control`로 연결한다. Autoware는 사용하지 않는다.
