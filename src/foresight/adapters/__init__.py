"""Forecaster adapters — each emits a length-4 simplex over {0, 1, 2, 3+} per match.

Free local core: ``base_rate``, ``gemma`` (local MLX), ``sfm`` (consume the
published model's ``goals_scored_probs``). Optional opt-in API models (Claude,
GPT, Gemini) live behind their own modules.
"""
