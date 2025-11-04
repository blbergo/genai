# improved_play_parallel.py
# Requirements: python-chess, transformers, torch
#   pip install chess transformers torch

import os, re, json, time, datetime, csv, threading, random
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import torch
import chess
import chess.engine
import chess.pgn
from transformers import AutoModelForCausalLM, AutoTokenizer

# ----------------------------
# Config
# ----------------------------
MODEL_PATH  = "notebooks/mini-project/out-chess-merged"
ENGINE_PATH = "/home/bryan/projects/cpp/genai/data/stockfish/stockfish-ubuntu-x86-64-avx2"

SAVE_PGN              = True
ENGINE_TIME_PER_MOVE  = 0.1     # seconds
ENGINE_THREADS        = 1       # Stockfish threads per game (keep low when parallel)  <-- important
MAX_GPU_WORKERS       = 1       # serialize GPU use; raise cautiously if VRAM allows
RNG                   = random.Random(42)

# ----------------------------
# Load model/tokenizer ONCE (shared by all threads)
# ----------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True)
model     = AutoModelForCausalLM.from_pretrained(MODEL_PATH, device_map="auto").eval()
DEVICE    = next(model.parameters()).device

# ----------------------------
# Prompting helpers
# ----------------------------
SYSTEM_PROMPT = (
    "You are a grandmaster chess player. The user gives a FEN and the exact legal move list.\n"
    'Choose ONE move from that legal list and reply ONLY as JSON: {"move":"fromsquaretosquare"}\n'
    "Use lowercase UCI. Promotions must be like e7e8q."
)

def render_chat(messages):
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

UCI_JSON_RE = re.compile(r'\"move\"\s*:\s*\"([a-h][1-8][a-h][1-8][qrbn]?)\"', re.I)
SAN_RE      = re.compile(r'\b([KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?)\b')

def extract_legal_move(text, board: chess.Board):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9]*\n|\n```$", "", text, flags=re.S)

    legals = {m.uci() for m in board.legal_moves}

    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "move" in obj:
            mv = str(obj["move"]).strip().lower()
            if mv in legals:
                return mv
    except Exception:
        pass

    m = UCI_JSON_RE.search(text)
    if m:
        mv = m.group(1).lower()
        if mv in legals:
            return mv

    low = text.lower()
    for lm in legals:
        if lm in low:
            return lm

    m = SAN_RE.search(text)
    if m:
        try:
            mv = board.parse_san(m.group(1)).uci()
            if mv in legals:
                return mv
        except Exception:
            pass
    return None

# ----------------------------
# GPU gate (serialize access by default)
# ----------------------------
_gpu_sem = threading.Semaphore(MAX_GPU_WORKERS)

@torch.no_grad()
def score_candidate(prompt_text: str, candidate_text: str) -> float:
    with _gpu_sem:
        prompt_ids = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
        cand_ids   = tokenizer(candidate_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)

        input_ids = torch.cat([prompt_ids.input_ids, cand_ids.input_ids], dim=1)
        attn_mask = torch.cat([prompt_ids.attention_mask, cand_ids.attention_mask], dim=1)

        labels = torch.full_like(input_ids, -100)
        labels[:, -cand_ids.input_ids.shape[1]:] = input_ids[:, -cand_ids.input_ids.shape[1]:]

        outputs = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
        num_labeled = (labels != -100).sum().item()
        return float(-outputs.loss.item() * num_labeled)

def select_move_via_rerank(board: chess.Board, history_messages):
    legal_ucis = [m.uci() for m in board.legal_moves]
    user_msg = {
        "role": "user",
        "content": (
            f"FEN: {board.fen()}\n"
            f"Legal moves: {legal_ucis}\n"
            'Reply ONLY as JSON {"move":"...."}'
        ),
    }
    convo = [{"role": "system", "content": SYSTEM_PROMPT}, *history_messages, user_msg]
    prompt = render_chat(convo)

    best_mv, best_score = None, -1e30
    for mv in legal_ucis:
        cand = f'{{"move":"{mv}"}}'
        s = score_candidate(prompt, cand)
        if s > best_score:
            best_score, best_mv = s, mv
    return best_mv, best_score

@torch.no_grad()
def greedy_fallback(board: chess.Board, history_messages, max_new_tokens=12):
    user_msg = {
        "role": "user",
        "content": (
            f"FEN: {board.fen()}\n"
            f"Legal moves: {[m.uci() for m in board.legal_moves]}\n"
            'Reply ONLY as JSON {"move":"...."}'
        ),
    }
    convo = [{"role": "system", "content": SYSTEM_PROMPT}, *history_messages, user_msg]
    prompt = render_chat(convo)
    with _gpu_sem:
        inputs  = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        out_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
        )[0][inputs.input_ids.shape[1]:]
    text = tokenizer.decode(out_ids, skip_special_tokens=True)
    mv = extract_legal_move(text, board)
    if not mv:
        mv = next(iter(board.legal_moves)).uci()
    return mv, text

# ----------------------------
# One game (headless)
# ----------------------------
def play_single_game(engine_path: str, engine_color_white: bool, game_index: int, seed: int = 0):
    rng = random.Random(seed)
    board = chess.Board()
    messages = []

    # Per-thread/ per-game engine instance
    with chess.engine.SimpleEngine.popen_uci(engine_path) as engine:
        # Keep Stockfish light when running many in parallel
        engine.configure({"Threads": ENGINE_THREADS})  # UCI option per Stockfish docs
        # Play
        while not board.is_game_over():
            if board.turn == engine_color_white:  # engine fixed color
                result = engine.play(board, chess.engine.Limit(time=ENGINE_TIME_PER_MOVE))
                board.push(result.move)
            else:
                try:
                    mv, score = select_move_via_rerank(board, messages)
                except Exception:
                    mv, _ = greedy_fallback(board, messages)
                board.push(chess.Move.from_uci(mv))

    outcome = board.outcome()
    result_str = outcome.result() if outcome else board.result()
    term = outcome.termination.name if outcome else "UNFINISHED"
    winner = "draw" if (outcome and outcome.winner is None) else ("white" if (outcome and outcome.winner) else "black")

    pgn_path = ""
    if SAVE_PGN:
        game = chess.pgn.Game.from_board(board)
        game.headers["Event"] = "Bot vs Stockfish"
        game.headers["Date"]  = datetime.date.today().strftime("%Y.%m.%d")
        game.headers["White"] = "Stockfish" if engine_color_white else "Bot"
        game.headers["Black"] = "Bot" if engine_color_white else "Stockfish"
        pgn_path = f"game_{game_index}_{int(time.time())}.pgn"
        with open(pgn_path, "w", encoding="utf-8") as f:
            print(game, file=f, end="\n\n")

    row = {
        "game_index": game_index,
        "engine_color": "white" if engine_color_white else "black",
        "result": result_str,
        "winner": winner,
        "termination": term,
        "plies": len(board.move_stack),
        "pgn_path": pgn_path,
        "timestamp": int(time.time()),
    }
    return row

# ----------------------------
# Many games in parallel (threads) + CSV
# ----------------------------
def play_many_parallel(engine_path: str, num_games: int = 20, num_workers: int = 4,
                       randomize_color: bool = True, csv_path: str | None = None):
    rows = []
    if csv_path is None:
        csv_path = f"results_{int(time.time())}.csv"

    tasks = []
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        for i in range(1, num_games + 1):
            engine_white = (RNG.randint(0, 1) == 1) if randomize_color else (i % 2 == 1)
            seed = RNG.randint(0, 2**31 - 1)
            tasks.append(ex.submit(play_single_game, engine_path, engine_white, i, seed))

        for fut in as_completed(tasks):
            rows.append(fut.result())

    # Write CSV
    if rows:
        rows.sort(key=lambda r: r["game_index"])
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return rows, csv_path

if __name__ == "__main__":
    # Example: 20 games, 4 threads, colors randomized, headless
    rows, path = play_many_parallel(ENGINE_PATH, num_games=20, num_workers=4, randomize_color=True)
    print(f"Saved CSV to {path} with {len(rows)} rows.")
