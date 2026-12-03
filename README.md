# TradeAssitant — bot BTC theo xu hướng cho Binance

Trợ lý giao dịch BTCUSDT: xem dữ liệu thị trường real-time, bắt tín hiệu, chạy **paper trading**
(tiền ảo) và — tuỳ chọn, mặc định TẮT — **tự đặt lệnh** lên Binance Futures (testnet trước).

> Đây là công cụ cá nhân, không phải lời khuyên đầu tư. Kết quả backtest không bảo đảm lợi nhuận tương lai.
> Futures có đòn bẩy có thể mất nhiều tiền nhanh.

## Chiến thuật đang dùng (`config.toml`)

- **Coin / khung:** BTCUSDT futures, tín hiệu xét trên nến **6h** (dữ liệu 1h để theo dõi stop).
- **Vào lệnh:** giá đóng nến 6h phá đỉnh 60 nến (mua) / đáy 60 nến (bán khống), cùng chiều EMA200.
- **Bộ lọc funding (C):** bỏ lệnh khi đám đông đã dồn về một phía (funding trung bình 3 ngày).
- **Stop:** ban đầu 2×ATR, sau đó kéo theo 4×ATR từ đỉnh/đáy tốt nhất (chỉ siết lại, không nới).
- **Thêm vào lệnh thắng:** tối đa 2 lần, mỗi khi giá đi thêm 1R, mỗi lần ½ khối lượng đầu, tổng rủi ro không vượt mức ban đầu.
- **Rủi ro:** 3% vốn mỗi lệnh. Phí 0,05% + trượt giá 0,02% mỗi chiều đã tính vào backtest.

Kiểm chứng walk-forward (chọn tham số trên 2021-24, kiểm tra trên 2024-26 chưa thấy):
chọn +290% / sụt tối đa 13%; kiểm tra +53% / sụt 26%. Tối ưu lại mỗi quý (`research/rolling.py`):
+125% / sụt 21% trong 3 năm. Tỉ lệ thắng ~22–28%: thua nhiều lệnh nhỏ (~−0,85R), thắng ít lệnh lớn (~+6R).

## Cài đặt

```powershell
git clone --recurse-submodules https://github.com/benjamin57davis3167-byte/TradeAssitant
cd TradeAssitant
uv sync
uv run pytest -q
```

## Chạy

```powershell
uv run binance-watcher                       # watcher + paper trading (+ live nếu bật)
uv run binance-backtest --walk-forward       # backtest / walk-forward
uv run python research/rolling.py            # tối ưu lại theo quý (chạy mỗi quý một lần)
```

Đầu ra stdout mỗi dòng một sự kiện: `READY`, `SIGNAL`, `PAPER` (lệnh tiền ảo), `LIVE` (lệnh gửi lên sàn),
`RECONNECT`, `ERROR`. File: `data/paper.json`, `data/state.json`, `data/signals.jsonl`, `data/watcher.log`.

## Tự đặt lệnh (`[live]` trong `config.toml`)

Mặc định `enabled = false`. Bot dùng đúng engine của paper/backtest, rồi đồng bộ sàn theo vị thế của engine:

- Mở / thêm / giảm / đóng bằng lệnh MARKET.
- Luôn có đúng **một lệnh STOP_MARKET đóng toàn bộ vị thế nằm trên sàn** (Algo Service, giá mark).
  Máy tắt thì vị thế vẫn được stop bảo vệ. Khi stop dời, bot đặt stop mới trước rồi mới huỷ stop cũ.
- Nếu stop trên sàn đã khớp, bot không mở lại lệnh.
- An toàn:
  - Testnet mặc định; chỉ chạy One-way mode.
  - Có trần giá trị vị thế (`max_notional_usdt`) và vốn tối đa bot dùng (`capital_usdt`).
  - Ngắt khẩn cấp: số dư giảm `kill_drawdown_pct`% từ đỉnh thì ngừng vào lệnh mới.

**Chạy thử trên testnet:**

1. Tạo API key Futures testnet: đăng nhập vào trang demo/testnet Futures của Binance, mục API Management.
2. Copy `.env.example` thành `.env`, tự điền `BINANCE_TESTNET_API_KEY` và `BINANCE_TESTNET_API_SECRET`.
3. Trong `config.toml` đặt `[live] enabled = true` (giữ `testnet = true`). Chạy `uv run binance-watcher`.
4. Nếu không kết nối được, đổi `testnet_base` sang `https://testnet.binancefuture.com`.

**Tiền thật** (tự bạn quyết định và tự làm):
- Key thật chỉ bật quyền Futures trading, **không bật rút tiền**, giới hạn IP.
- Điền `BINANCE_API_KEY` / `BINANCE_API_SECRET` vào `.env`.
- Đặt `testnet = false` **và** biến môi trường `LIVE_TRADING_CONFIRM=I_UNDERSTAND_REAL_MONEY`. Thiếu một trong hai, bot từ chối chạy.

Không bao giờ commit file `.env`.

## Telegram (tuỳ chọn)

Điền `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` trong `.env`, đặt `telegram = true` trong `config.toml`.

## Bộ skill cho Claude Code (`skills/`)

Hai bộ skill liên kết dạng git submodule. Code không chép vào repo này; mỗi bộ giữ license và nguồn gốc của nó:

| Thư mục | Nguồn | Nội dung |
|---|---|---|
| `skills/binance-skills-hub` | fork [binance-skills-hub](https://github.com/benjamin57davis3167-byte/binance-skills-hub) (gốc: binance/binance-skills-hub) | 22 skill: giao dịch Binance qua API, ví Web3, kiểm tra token, tín hiệu on-chain, Binance Square, P2P/fiat, `perp-risk` |
| `skills/claude-trading-skills` | [agiprolabs/claude-trading-skills](https://github.com/agiprolabs/claude-trading-skills) (MIT) | 68 skill: backtest (backtrader, vectorbt, walk-forward), chỉ báo (ta-lib, pandas-ta), quản lý rủi ro, position sizing, regime, API dữ liệu (CoinGecko, DefiLlama, DexScreener…), Solana/DEX, prediction market, thuế |

Cài vào Claude Code (copy vào `~/.claude/skills`):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install-skills.ps1
```

## Cấu trúc

```
src/binance_watcher/
  __init__.py   watcher: WebSocket → chỉ báo → tín hiệu → paper → live
  strategy.py   tín hiệu vào lệnh (trend_follow và các chiến thuật đã thử)
  trading.py    engine dùng chung: khối lượng, stop kéo theo, pyramiding, phí
  paper.py      paper trading (tiền ảo), cùng engine với backtest
  executor.py   đồng bộ vị thế engine lên sàn (live)
  exchange.py   client REST Binance USDⓈ-M Futures (ký HMAC)
  backtest.py   backtest + walk-forward
  portfolio.py  backtest nhiều coin dùng chung vốn
  sentiment.py  funding, Fear & Greed;  events.py  lịch FOMC/CPI
research/       các script nghiên cứu (walk-forward, rolling quarterly…)
tests/          pytest (exchange giả, không cần mạng/key)
skills/         submodule bộ skill Claude Code
```
