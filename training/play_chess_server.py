"""
Playable Local Web Chessboard for V9 Zero-Softmax Metacognitive Bayesian Chess
==============================================================================
Run: python play_chess_server.py [--ckpt chess_v9_tower10m_model.pt] [--port 8765]
Shows live:
  - Interactive click 8x8 chessboard (play White or Black, flip, force AI move, reset)
  - Live Bayesian expected outcome mu(s') eval bar
  - Live exact 806x806 Bayesian Epistemic Uncertainty sigma^2 meter
  - Live System-2 Metacognitive wake badge (S1 fast guard vs S2 deep d=11+q6 Alpha-Beta)
  - Nodes searched & ms/move readout (~8M nodes/sec on 1 CPU core!)
"""

import argparse
import ctypes
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import chess
import numpy as np
import torch

from chess_v11_nnue import (
    DEVICE,
    ExactBayesianHead846,
    HalfKPResidualNNUE,
    sync_weights_v11,
)
from exp_h28_h30_v13_search import load_cpp_v13

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>V9 Zero-Softmax Metacognitive Bayesian Chess</title>
<style>
  :root {
    --bg: #0b0e14; --panel: #131823; --card: #181f2e; --border: #26324a;
    --text: #e6edf7; --muted: #8b9bb8; --green: #34d399; --red: #f87171;
    --amber: #fbbf24; --blue: #60a5fa; --light: #d7dfec; --dark: #63799b;
    --sel: #fbbf24; --last: rgba(96,165,250,.48);
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--text); padding: 20px; }
  .wrap { max-width: 1120px; margin: 0 auto; display: grid; grid-template-columns: auto 1fr; gap: 24px; align-items: start; }
  @media (max-width: 900px) { .wrap { grid-template-columns: 1fr; } }
  .board-wrap { display: flex; gap: 12px; align-items: stretch; }
  .eval-bar { width: 22px; background: #1e293b; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; display: flex; flex-direction: column; justify-content: flex-end; position: relative; }
  .eval-fill { width: 100%; background: linear-gradient(180deg, #e2e8f0, #94a3b8); transition: height .25s ease; }
  .board { display: grid; grid-template-columns: repeat(8, 66px); grid-template-rows: repeat(8, 66px); border: 2px solid var(--border); border-radius: 8px; overflow: hidden; user-select: none; box-shadow: 0 14px 36px rgba(0,0,0,.45); }
  .sq { width: 66px; height: 66px; display: flex; align-items: center; justify-content: center; font-size: 44px; cursor: pointer; position: relative; }
  .sq.light { background: var(--light); color: #111; }
  .sq.dark { background: var(--dark); color: #111; }
  .sq.selected { box-shadow: inset 0 0 0 4px var(--sel); }
  .sq.last { box-shadow: inset 0 0 0 50px var(--last); }
  .sq.legal::after { content: ''; width: 18px; height: 18px; border-radius: 50%; background: rgba(15,23,42,.38); position: absolute; }
  .sq.legal.occ::after { width: 54px; height: 54px; background: transparent; border: 5px solid rgba(15,23,42,.45); }
  .coord { position: absolute; font-size: 10px; font-weight: 700; opacity: .65; pointer-events: none; }
  .coord.rk { top: 2px; left: 3px; }
  .coord.fl { bottom: 2px; right: 3px; }
  .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 18px; display: flex; flex-direction: column; gap: 14px; }
  h1 { margin: 0; font-size: 20px; }
  .sub { color: var(--muted); font-size: 13px; margin: 2px 0 0; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  button, select { background: #1c2436; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; font-size: 13px; font-weight: 600; cursor: pointer; }
  button:hover { border-color: var(--blue); }
  .kpis { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }
  .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .kpi .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
  .kpi .v { font-size: 20px; font-weight: 700; margin-top: 3px; }
  .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }
  .badge.s1 { background: rgba(52,211,153,.16); color: var(--green); border: 1px solid rgba(52,211,153,.35); }
  .badge.s2 { background: rgba(251,191,36,.16); color: var(--amber); border: 1px solid rgba(251,191,36,.35); }
  .moves { background: #0e131e; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; max-height: 150px; overflow-y: auto; color: #cbd5e1; }
  .status { font-weight: 700; font-size: 15px; color: var(--blue); }
</style>
</head>
<body>
<div class="wrap">
  <div class="board-wrap">
    <div class="eval-bar" title="Bayesian expected outcome mu"><div id="evalFill" class="eval-fill" style="height:50%"></div></div>
    <div id="board" class="board"></div>
  </div>
  <div class="panel">
    <div>
      <h1>V13 Zero-Softmax Bayesian HalfKP Chess (~2,540 1T / ~2,680 8T Elo)</h1>
      <div class="sub">100% Pure RL (+1/0/−1 checkmate only, zero softmax, zero hardcoded piece values, Lazy int16 AVX2 HalfKP + H27 Constant Cholesky + O(1) Epistemic LMR + H29b Improving/IIR/Razoring + 8T Lazy SMP)</div>
    </div>
    <div id="status" class="status">Your move (White)</div>
    <div class="controls">
      <button onclick="resetGame()">New Game</button>
      <button onclick="flipBoard()">Flip Board</button>
      <button onclick="aiMoveNow()">Force AI Move</button>
      <select id="modeSel">
        <option value="meta" selected>Metacognitive S1+S2 (8T SMP d=18)</option>
        <option value="s2">Always System 2 (8T SMP d=18+q6)</option>
        <option value="s1">Pure System 1 (0-ply)</option>
      </select>
    </div>
    <div class="kpis">
      <div class="kpi"><div class="k">Last Engine Decision</div><div id="wakeBadge" class="v"><span class="badge s1">READY</span></div></div>
      <div class="kpi"><div class="k">Bayesian Value μ</div><div id="valMu" class="v" style="color:var(--blue)">0.000</div></div>
      <div class="kpi"><div class="k">Epistemic Uncertainty σ²</div><div id="valVar" class="v" style="color:var(--amber)">—</div></div>
      <div class="kpi"><div class="k">Search Speed</div><div id="valSpeed" class="v" style="color:var(--green)">—</div></div>
    </div>
    <div class="moves" id="moveLog">Game started.</div>
  </div>
</div>

<script>
const UNI = {P:'♙',N:'♘',B:'♗',R:'♖',Q:'♕',K:'♔',p:'♟',n:'♞',b:'♝',r:'♜',q:'♛',k:'♚'};
let state = { fen: '', legal: [], turn: 'w', over: false, result: '', last: '' };
let selected = null;
let flipped = false;
let moveHistory = [];

async function api(path, body=null) {
  const res = await fetch(path, body ? {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)} : {});
  return await res.json();
}

function parseBoard(fen) {
  const rows = fen.split(' ')[0].split('/');
  const grid = Array(64).fill('');
  for (let r = 0; r < 8; r++) {
    let f = 0;
    for (const ch of rows[r]) {
      if (ch >= '1' && ch <= '8') f += parseInt(ch);
      else { grid[(7 - r) * 8 + f] = ch; f++; }
    }
  }
  return grid;
}

function sqName(sq) { return 'abcdefgh'[sq % 8] + (Math.floor(sq / 8) + 1); }

function render() {
  const grid = parseBoard(state.fen);
  const el = document.getElementById('board');
  el.innerHTML = '';
  const legalTargets = new Set(selected ? state.legal.filter(m => m.startsWith(selected)).map(m => m.slice(2, 4)) : []);
  const lf = state.last ? state.last.slice(0, 2) : '';
  const lt = state.last ? state.last.slice(2, 4) : '';

  for (let vi = 0; vi < 64; vi++) {
    const r = flipped ? Math.floor(vi / 8) : 7 - Math.floor(vi / 8);
    const f = flipped ? 7 - (vi % 8) : (vi % 8);
    const sq = r * 8 + f;
    const name = sqName(sq);
    const isLight = (r + f) % 2 === 1;
    const div = document.createElement('div');
    div.className = 'sq ' + (isLight ? 'light' : 'dark');
    if (name === selected) div.classList.add('selected');
    if (name === lf || name === lt) div.classList.add('last');
    if (legalTargets.has(name)) {
      div.classList.add('legal');
      if (grid[sq]) div.classList.add('occ');
    }
    div.textContent = UNI[grid[sq]] || '';
    if ((flipped && f === 7) || (!flipped && f === 0)) {
      const c = document.createElement('span'); c.className = 'coord rk'; c.textContent = r + 1; div.appendChild(c);
    }
    if ((flipped && r === 7) || (!flipped && r === 0)) {
      const c = document.createElement('span'); c.className = 'coord fl'; c.textContent = 'abcdefgh'[f]; div.appendChild(c);
    }
    div.onclick = () => onSquareClick(name, grid[sq]);
    el.appendChild(div);
  }
  document.getElementById('moveLog').textContent = moveHistory.length ? moveHistory.join('  ') : 'Game started.';
  if (state.over) document.getElementById('status').textContent = 'Game Over: ' + state.result;
  else document.getElementById('status').textContent = (state.turn === 'w' ? 'White' : 'Black') + ' to move';
}

async function onSquareClick(name, piece) {
  if (state.over) return;
  if (selected) {
    const cand = state.legal.find(m => m.startsWith(selected + name));
    if (cand) {
      const uci = state.legal.includes(selected + name + 'q') ? (selected + name + 'q') : cand;
      selected = null;
      await playHumanMove(uci);
      return;
    }
  }
  const hasFrom = state.legal.some(m => m.startsWith(name));
  selected = hasFrom ? name : null;
  render();
}

async function playHumanMove(uci) {
  const mode = document.getElementById('modeSel').value;
  document.getElementById('status').textContent = 'Engine thinking...';
  const data = await api('/api/move', { fen: state.fen, move: uci, mode, history: moveHistory });
  moveHistory.push(uci);
  if (data.ai_move) moveHistory.push(data.ai_move);
  updateFromEngine(data);
}

async function aiMoveNow() {
  if (state.over) return;
  const mode = document.getElementById('modeSel').value;
  document.getElementById('status').textContent = 'Engine thinking...';
  const data = await api('/api/ai', { fen: state.fen, mode, history: moveHistory });
  if (data.ai_move) moveHistory.push(data.ai_move);
  updateFromEngine(data);
}

function updateFromEngine(data) {
  state.fen = data.fen; state.legal = data.legal; state.turn = data.turn;
  state.over = data.over; state.result = data.result; state.last = data.ai_move || data.last || '';
  if (data.mu !== undefined) {
    const wMu = data.white_mu;
    document.getElementById('valMu').textContent = (wMu >= 0 ? '+' : '') + wMu.toFixed(3);
    const pct = Math.max(4, Math.min(96, 50 + wMu * 46));
    document.getElementById('evalFill').style.height = pct + '%';
    document.getElementById('valVar').textContent = data.var.toFixed(6);
    document.getElementById('valSpeed').textContent = `${data.ms.toFixed(1)} ms (${data.nodes.toLocaleString()} nds)`;
    document.getElementById('wakeBadge').innerHTML = data.woke_s2
      ? '<span class="badge s2">SYSTEM 2 WOKE</span>'
      : '<span class="badge s1">SYSTEM 1 GUARD</span>';
  }
  render();
}

function flipBoard() { flipped = !flipped; render(); }

async function resetGame() {
  selected = null; moveHistory = [];
  const data = await api('/api/reset', {});
  state = { fen: data.fen, legal: data.legal, turn: data.turn, over: false, result: '', last: '' };
  document.getElementById('evalFill').style.height = '50%';
  document.getElementById('valMu').textContent = '0.000';
  document.getElementById('valVar').textContent = '—';
  document.getElementById('valSpeed').textContent = '—';
  document.getElementById('wakeBadge').innerHTML = '<span class="badge s1">READY</span>';
  render();
}

resetGame();
</script>
</body>
</html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(ROOT / "chess_v12_2_h27_model.pt"))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--depth", type=int, default=18)
    ap.add_argument("--nodes", type=int, default=1500000)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    lib = load_cpp_v13(ROOT / "experiments")
    nnue = HalfKPResidualNNUE().to(DEVICE)
    head = ExactBayesianHead846()
    ck = torch.load(args.ckpt, map_location=DEVICE, weights_only=True)
    nnue.load_state_dict(ck["nnue"])
    head.w = ck["w"].to(DEVICE)
    head.Sigma = ck["Sigma"].to(DEVICE)
    if "Lambda" in ck:
        head.Lambda = ck["Lambda"].to(DEVICE)
    has_hkp = bool(ck.get("has_hkp", True))
    sync_weights_v11(lib, nnue, head, has_hkp=has_hkp)
    p25 = float(ck.get("h12_p25", 0.000017))
    p75 = float(ck.get("h12_p75", 0.000018))
    lib.set_ulmr_config(1, ctypes.c_float(p25), ctypes.c_float(p75))
    lib.set_urfp_config(0, ctypes.c_float(p25), ctypes.c_float(p75))
    lib.set_v13_flags(0, 0, 1, 0, 0)
    print(f"Loaded V13 (Lazy int16 AVX2 + H27 Unlocked + H12 Epistemic LMR + H29b Frontier Search) Bayesian Chess: {args.ckpt}", flush=True)

    u64p = ctypes.POINTER(ctypes.c_uint64)

    def run_engine(board: chess.Board, mode: str, history_ucis=None):
        hashes = []
        hb = chess.Board()
        hashes.append(lib.fen_hash(hb.fen().encode()))
        if history_ucis:
            for u in history_ucis:
                try:
                    hb.push_uci(u)
                    hashes.append(lib.fen_hash(hb.fen().encode()))
                except Exception:
                    break
        cur_h = lib.fen_hash(board.fen().encode())
        if hashes[-1] != cur_h:
            hashes.append(cur_h)
        h_arr = np.asarray(hashes, dtype=np.uint64)

        uci_buf = ctypes.create_string_buffer(16)
        out_val, out_woke, out_nodes = ctypes.c_float(), ctypes.c_int(), ctypes.c_uint64()
        depth = 1 if mode == "s1" else args.depth
        qdepth = 0 if mode == "s1" else 6
        nlim = 1000 if mode == "s1" else args.nodes
        nth = 1 if mode == "s1" else args.threads
        use_meta = 1 if mode == "meta" else 0
        t0 = time.perf_counter()
        lib.search_best_move_smp(
            board.fen().encode(), depth, qdepth, ctypes.c_uint64(nlim), nth,
            ctypes.c_float(0.65), ctypes.c_float(0.0015), use_meta,
            h_arr.ctypes.data_as(u64p), len(hashes),
            uci_buf, ctypes.byref(out_val), ctypes.byref(out_woke), ctypes.byref(out_nodes),
        )
        ms = (time.perf_counter() - t0) * 1000.0
        mv_uci = uci_buf.value.decode()
        mover_is_white = (board.turn == chess.WHITE)
        board.push_uci(mv_uci)
        cmu, cvar = ctypes.c_float(), ctypes.c_float()
        lib.eval_fen_s1(board.fen().encode(), 0 if mover_is_white else 1, ctypes.byref(cmu), ctypes.byref(cvar))
        w_mu = out_val.value if mover_is_white else -out_val.value
        return mv_uci, float(out_val.value), float(w_mu), float(cvar.value), bool(out_woke.value), int(out_nodes.value), ms

    class Handler(BaseHTTPRequestHandler):
        def _json(self, obj):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln) or b"{}")
            if self.path == "/api/reset":
                lib.clear_eval_tt()
                b = chess.Board()
                self._json({"fen": b.fen(), "legal": [m.uci() for m in b.legal_moves], "turn": "w"})
                return
            b = chess.Board(body["fen"])
            mode = body.get("mode", "meta")
            hist = list(body.get("history", []))
            last = ""
            if self.path == "/api/move":
                b.push_uci(body["move"])
                hist.append(body["move"])
                last = body["move"]
            if b.is_game_over():
                self._json({"fen": b.fen(), "legal": [], "turn": "w" if b.turn else "b", "over": True, "result": b.result(), "last": last})
                return
            ai_mv, mu, w_mu, var, woke, nodes, ms = run_engine(b, mode, hist)
            self._json({
                "fen": b.fen(), "legal": [m.uci() for m in b.legal_moves],
                "turn": "w" if b.turn else "b", "over": b.is_game_over(),
                "result": b.result() if b.is_game_over() else "",
                "ai_move": ai_mv, "mu": mu, "white_mu": w_mu, "var": var,
                "woke_s2": woke, "nodes": nodes, "ms": ms,
            })

        def log_message(self, fmt, *args):
            pass

    srv = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Playable V12 Bayesian Chess UI live at http://127.0.0.1:{args.port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
