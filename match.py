import chess
import chess.engine

def run_match():
    engine1_path = "./rista.exe"
    engine2_path = "./rista_STABLE_2026-09-13_HCE.exe"
    
    print(f"Starting match between {engine1_path} and {engine2_path}...")
    
    try:
        engine1 = chess.engine.SimpleEngine.popen_uci(engine1_path)
        engine2 = chess.engine.SimpleEngine.popen_uci(engine2_path)
    except Exception as e:
        print(f"Error starting engines: {e}")
        return

    # Set some options if needed (like Hash size)
    engine1.configure({"Hash": 32})
    engine2.configure({"Hash": 32})
    
    num_games = 4
    time_limit = 0.5 # 0.5 seconds per move
    
    results = {"engine1": 0, "engine2": 0, "draws": 0}
    
    for i in range(num_games):
        board = chess.Board()
        # Alternate colors
        if i % 2 == 0:
            white_engine, black_engine = engine1, engine2
            white_name, black_name = "Rista_New", "Rista_Stable"
        else:
            white_engine, black_engine = engine2, engine1
            white_name, black_name = "Rista_Stable", "Rista_New"
            
        print(f"\nGame {i+1}: {white_name} (White) vs {black_name} (Black)")
        
        while not board.is_game_over(claim_draw=True):
            if board.turn == chess.WHITE:
                result = white_engine.play(board, chess.engine.Limit(time=time_limit))
            else:
                result = black_engine.play(board, chess.engine.Limit(time=time_limit))
                
            board.push(result.move)
            
        outcome = board.outcome(claim_draw=True)
        winner = outcome.winner
        if winner == chess.WHITE:
            print(f"Result: {white_name} wins!")
            if white_name == "Rista_New": results["engine1"] += 1
            else: results["engine2"] += 1
        elif winner == chess.BLACK:
            print(f"Result: {black_name} wins!")
            if black_name == "Rista_New": results["engine1"] += 1
            else: results["engine2"] += 1
        else:
            print(f"Result: Draw")
            results["draws"] += 1
            
        print(f"Score so far: New {results['engine1']} - Stable {results['engine2']} - Draws {results['draws']}")
        
    print("\nMatch finished!")
    print(f"Final Score: Rista_New {results['engine1']} - Rista_Stable {results['engine2']} - Draws {results['draws']}")
    
    engine1.quit()
    engine2.quit()

if __name__ == "__main__":
    run_match()
