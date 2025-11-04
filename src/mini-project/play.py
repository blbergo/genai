# improved_play_no_oscillation.py

import os, re, json, time, datetime
import numpy as np
import torch
import cv2
import chess
import chess.engine
import chess.svg
import chess.pgn
import cairosvg
from chess.polyglot import zobrist_hash  # <- for fast repetition checks
from transformers import AutoModelForCausalLM, AutoTokenizer

# ----------------------------
# Config
# ----------------------------
MODEL_PATH  = "notebooks/mini-project/out-chess-merged"
ENGINE_PATH = "/home/bryan/projects/cpp/genai/data/stockfish/stockfish-ubuntu-x86-64-avx2"
DISPLAY     = True
SAVE_PGN    = True
ENGINE_TIME_PER_MOVE = 0.1  # seconds

# Heuristic weight (additive to log-likelihood)
ANTI_OSC_LAMBDA = 1.0

# ----------------------------
# Load model/tokenizer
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
    if m and m.group(1).lower() in legals:
        return m.group(1).lower()
    low = text.lower()
    for lm in legals:
        if lm in low:
            return lm
    m = SAN_RE.search(text)
    if m:
        try:
            san_move = board.parse_san(m.group(1))
            mv = san_move.uci()
            if mv in legals:
                return mv
        except Exception:
            pass
    return None

# ----------------------------
# Display helpers (unchanged)
# ----------------------------
_WINDOW_CREATED = False
TITLE = "Bot vs Stockfish"
def _ensure_window():
    global _WINDOW_CREATED
    if DISPLAY and not _WINDOW_CREATED:
        try:
            cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
            _WINDOW_CREATED = True
        except Exception:
            pass

def display_board(board: chess.Board):
    if not DISPLAY:
        return
    _ensure_window()
    try:
        last_move = board.move_stack[-1] if board.move_stack else None
        svg = chess.svg.board(board=board, size=520, lastmove=last_move)
        png = cairosvg.svg2png(bytestring=svg.encode("utf-8"))
        img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is not None:
            cv2.imshow(TITLE, img)
            cv2.waitKey(1)
    except Exception as e:
        print(f"[display] {e}")

# ----------------------------
# Candidate scoring (LM log-likelihood)
# ----------------------------
@torch.no_grad()
def score_candidate(prompt_text: str, candidate_text: str) -> float:
    prompt_ids = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
    cand_ids   = tokenizer(candidate_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
    input_ids  = torch.cat([prompt_ids.input_ids, cand_ids.input_ids], dim=1)
    attn_mask  = torch.cat([prompt_ids.attention_mask, cand_ids.attention_mask], dim=1)
    labels     = torch.full_like(input_ids, -100)
    labels[:, -cand_ids.input_ids.shape[1]:] = input_ids[:, -cand_ids.input_ids.shape[1]:]
    outputs    = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
    nlab       = (labels != -100).sum().item()
    return float(-outputs.loss.item() * nlab)

# ----------------------------
# Anti-oscillation heuristic (additive)
# ----------------------------
def heuristic_delta(board: chess.Board, move: chess.Move, pos_counts: dict[int,int]) -> float:
    """
    Penalize oscillation & repetition:
      - Immediate back-and-forth (undoing opponent's last move)
      - Returning to our own previous square (self-shuffle)
      - Producing a position seen before (via Zobrist), esp. a 3rd time
      - Drifting toward 50/75-move draws without progress
    """
    delta = 0.0
    stack = board.move_stack

    # (1) Immediate backtrack of opponent's last move
    if stack:
        last = stack[-1]
        if move.from_square == last.to_square and move.to_square == last.from_square:
            delta -= 1.0  # strong penalty for ping-pong

    # (2) Self-shuffle: same piece returns toward its previous square
    if len(stack) >= 2:
        my_last = stack[-2]
        if move.to_square == my_last.from_square:
            delta -= 0.4

    # Simulate the move
    b2 = board.copy(stack=False)
    b2.set_fen(board.fen())
    b2.push(move)

    # (3) Repetition / transposition penalty via Zobrist
    key = zobrist_hash(b2)
    seen = pos_counts.get(key, 0)
    if seen >= 2:
        delta -= 2.0  # would create a third occurrence → heavy penalty (threefold draw risk)
    elif seen == 1:
        delta -= 0.6  # second occurrence → moderate penalty

    # Also: explicit threefold claim check as a guard (slower, but precise)
    try:
        if b2.can_claim_threefold_repetition():
            delta -= 1.0
    except Exception:
        pass
    # (4) Fifty/Seventy-five move drift: discourage non-captures/pawn moves when clock is high
    # (halfmove clock tracks moves since last pawn move or capture)
    if b2.halfmove_clock >= 70:
        # very close to 75-move automatic draw
        delta -= 0.5

    return delta

# ----------------------------
# Rerank with anti-oscillation
# ----------------------------
def select_move_via_rerank(board: chess.Board, history_messages, pos_counts: dict[int,int]):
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
        lm_score = score_candidate(prompt, cand)
        delta    = heuristic_delta(board, chess.Move.from_uci(mv), pos_counts)
        total    = lm_score + ANTI_OSC_LAMBDA * delta
        if total > best_score:
            best_score, best_mv = total, mv
    return best_mv, best_score

# ----------------------------
# Greedy fallback (unchanged)
# ----------------------------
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
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    out_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
    )[0][inputs.input_ids.shape[1]:]
    text = tokenizer.decode(out_ids, skip_special_tokens=True)
    mv = extract_legal_move(text, board)
    if not mv:
        mv = next(iter(board.legal_moves)).uci()
    return mv, text

# ----------------------------
# Main loop with repetition tracking
# ----------------------------
def play_vs_engine(engine_path: str):
    board = chess.Board()
    messages = []
    pos_counts = {zobrist_hash(board): 1}  # count initial position

    # Randomize who is engine each run
    engine_color = chess.WHITE if int(np.random.randint(0, 2)) == 1 else chess.BLACK

    with chess.engine.SimpleEngine.popen_uci(engine_path) as engine:
        display_board(board)
        while not board.is_game_over():
            if board.turn == engine_color:
                result = engine.play(board, chess.engine.Limit(time=ENGINE_TIME_PER_MOVE))
                board.push(result.move)
                pos_counts[zobrist_hash(board)] = pos_counts.get(zobrist_hash(board), 0) + 1
                print(f"[Stockfish] {result.move.uci()}")
                display_board(board)
                continue

            # Bot's turn
            try:
                mv, score = select_move_via_rerank(board, messages, pos_counts)
                print(f"[Bot] {mv} (score={score:.2f})")
            except Exception as e:
                print("[Bot] Rerank error, using greedy fallback:", e)
                mv, _ = greedy_fallback(board, messages)

            board.push(chess.Move.from_uci(mv))
            pos_counts[zobrist_hash(board)] = pos_counts.get(zobrist_hash(board), 0) + 1
            display_board(board)

    # Final state & PGN
    print("Game over:", board.outcome())
    if SAVE_PGN:
        game = chess.pgn.Game.from_board(board)
        game.headers["Event"] = "Bot vs Stockfish"
        game.headers["Date"]  = datetime.date.today().strftime("%Y.%m.%d")
        game.headers["White"] = "Stockfish" if engine_color==chess.WHITE else "Bot"
        game.headers["Black"] = "Bot" if engine_color==chess.WHITE else "Stockfish"
        pgn_name = f"game_{int(time.time())}.pgn"
        with open(pgn_name, "w", encoding="utf-8") as f:
            print(game, file=f, end="\n\n")
        print(f"Saved PGN to {pgn_name}")

    if DISPLAY:
        print("Press any key in the board window to exit.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    play_vs_engine(ENGINE_PATH)
