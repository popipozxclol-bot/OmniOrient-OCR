# OmniOrient OCR Screen Overlay (Rust)

Лёгкий нативный оверлей на Rust для распознавания текста на экране (`v4_mobile_det` + `v0_eslav_rec` через `onnxruntime.dll`) и мгновенного перевода по `Alt + LeftClick`:

1. **Оверлей рабочего стола / Borderless-окон:** прозрачное click-through окно (`WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST`).
2. **Внедрение в DX11 SwapChain (`ocr_dxgi_hook.dll`):** перехватывает `IDXGISwapChain::Present`, `Present1` и `ResizeBuffers`, рисуя полупрозрачные рамки и карточку перевода поверх **Exclusive Fullscreen** Direct3D 11 игр (по аналогии с оверлеем Discord/Steam).
   - Горячая клавиша **`Ctrl + Alt + O`** (или `--attach <pid|exe>`) подключает `ocr_dxgi_hook.dll` к активному процессу (кроме системных процессов и известных античитов).
   - Пока окно игры активно и хук присылает heartbeat, десктоп-оверлей автоматически скрывается, чтобы не дублировать рамки.

## Сборка

```powershell
cd C:\Users\хз\.gemini\antigravity\scratch\ocr-omniorient\rust\ocr-overlay
cargo build --release -j 2
```

Артефакты в `target\release\`:
- `ocr-overlay.exe`
- `ocr_dxgi_hook.dll`

## Запуск

```powershell
# Обычный режим (захват каждые 900 мс при изменении экрана, dirty-проверка каждые 180 мс)
.\target\release\ocr-overlay.exe --det-side 640 --interval-ms 900 --threads 2 --sl auto --tl ru

# Подключение к окну/игре в Exclusive Fullscreen (или в процессе работы нажмите Ctrl+Alt+O)
.\target\release\ocr-overlay.exe --attach game.exe

# Безголовый тест и замер скорости на скриншоте
.\target\release\ocr-overlay.exe --det-side 640 --bench "C:\Users\хз\Pictures\Screenshots\Снимок экрана (72).png"
```
