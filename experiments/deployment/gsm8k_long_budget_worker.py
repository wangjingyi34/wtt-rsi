"""Replay the matched GSM8K protocol with the longer generation allowance."""
import gsm8k_reasoned_worker as worker

if __name__ == "__main__":
    worker.GENERATION_CAP = 256
    worker.PANEL_SIZE = {"calibrate": 160, "confirm": 280}
    worker.main()
