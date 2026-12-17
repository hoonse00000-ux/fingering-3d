# 운지 3D — 바이올린 · 플루트

Blender로 만든 3D 악기와 리깅된 두 손으로 운지를 보여 주는 연습 도구입니다. 건반에서 음을 누르면 손가락이 그 운지를 직접 누르고, 실제 악기 녹음이 재생됩니다.

- **바이올린**: 1포지션 지판 운지표, 줄이 지판으로 휘는 모습, 활 긋기(방향 전환이 끊기지 않음), 무광 나무 재질.
- **플루트**: 키 운지표(3옥타브), 양손 운지, 음별 키 동작.

## 폴더

| 폴더 | 내용 |
|---|---|
| `site/` | 완성된 웹 앱. `index.html`에서 바이올린·플루트 중 하나를 고릅니다. |
| `violin/` | 바이올린 Blender 빌드 스크립트, 손 자세 맞춤, 웹 템플릿, 결과물 (자세한 내용은 `violin/README.md`) |
| `flute/` | 플루트 Blender 빌드 스크립트, 웹 템플릿, 결과물 (자세한 내용은 `flute/README.md`) |

## 실행

웹 앱은 정적 파일이라 아무 웹 서버로나 열 수 있습니다(파일을 직접 열면 브라우저가 모델 불러오기를 막습니다).

```bash
python3 -m http.server 8000 -d site
```

그런 다음 브라우저에서 `http://localhost:8000` 을 엽니다.

## 인터넷 주소로 열기 (GitHub Pages)

`site/`가 바뀌어 main에 올라가면 `.github/workflows/pages.yml`이 자동으로 GitHub Pages에 올립니다. 처음 한 번만 저장소 **Settings → Pages → Source**를 **GitHub Actions**로 바꿔 두면 됩니다. 주소는 `https://<계정>.github.io/fingering-3d/` 입니다.

## 다시 빌드

Blender 5.x를 파이썬 모듈(`bpy`)로 설치한 환경에서:

```bash
cd violin && python blender/build.py --export --save && python web/assemble.py
```

```bash
cd flute && python blender/build.py --export --save && python web/assemble.py
```

## 출처와 라이선스

- 손 메시: WebXR Input Profiles `generic-hand` (Amazon, MIT) — `*/assets/LICENSE-webxr-input-profiles.md`
- 악기 소리: VSCO 2 Community Edition (CC0)
- 3D 렌더링: three.js (MIT, CDN에서 불러옴)
